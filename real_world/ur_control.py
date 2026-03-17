import numpy as np
import multiprocessing as mp
import time
import queue
import cv2
import threading
import copy
from enum import Enum
from queue import Empty
from scipy.spatial.transform import Rotation

import URBasic

class Response(Enum):
    reach = 1

class URControlInterface:
    """
    This class is for setting up an individual thread for controlling the UR robot. Enabling the robot to reach
    a sequence of the targets non-blocking.
    """
    def __init__(self, max_queue_size = 50):
        """
        Initialize the robot
        """
        # robot parameters
        self.host = '192.168.1.100'   #E.g. a Universal Robot offline simulator, please adjust to match your IP
        self.acc = 1.2
        self.vel = 0.1

        self.current_TCP_pos = None
        self.current_FT_reading = None

        # robot control module
        self.robotModle = URBasic.robotModel.RobotModel()
        self.robot = URBasic.urScriptExt.UrScriptExt(host=self.host,robotModel=self.robotModle,hasForceTorque=True)

        self.input_queue = mp.Queue(maxsize=max_queue_size)
        self.output_queue = mp.Queue(maxsize=max_queue_size)
        self.stop_event = mp.Event() # For the camera process
        # shared array for mp.process to get current tcp pose
        self.current_TCP_pose = mp.Array('d', np.zeros(6))
        self.previous_target_pose = None
        self.ur_control_process = mp.Process(
            target=self.ur_control_process_func, 
            args=(self.current_TCP_pose, self.stop_event)
        )

        # robot data reading thread
        self.stop_data_acquire_event = threading.Event()
        self.ur_data_acquire_thread = threading.Thread(
            target=self.ur_data_acquire, 
            # args=(self.stop_data_acquire_event)
            )
    
    def start_tracking(self):
        """
        Robot start receiving and tracking the pose targets
        """
        # self.stop_data_acquire_event.clear()
        self.ur_data_acquire_thread.start()
        self.ur_control_process.start()

    def stop_tracking(self):
        """
        Stop receiving and tracking the pose targets
        """

        self.stop_event.set()
        self.stop_data_acquire_event.set()
        self.stop_moving()

        self.ur_control_process.join(timeout=5)
        self.ur_data_acquire_thread.join()

        if self.ur_control_process.is_alive():
            print("[Main Process] Robot control process did not join cleanly. Terminating.")
            self.ur_control_process.terminate()
        
        self.robot.close()
        
        while not self.input_queue.empty():
            try:
                self.input_queue.get_nowait()
            except queue.Empty:
                break
        
        print("[Main Process] Robot control system stopped.")

    def ur_data_acquire(self):
        print("data acquire start")
        while not self.stop_data_acquire_event.is_set():
            self.current_TCP_pose[:] = self.robot.get_actual_tcp_pose(wait=False)
            # print("In data acquire: ", self.current_TCP_pose[:])
            time.sleep(0.001)

    def servo_with_movel(self, robot, target_pose, trans_gain = 2.0, rot_gain = 2.0):
        """
        Use movel function to replicate the behavior of servol, by chasing an unreachable virtual target pose
        """
        current_pose = robot.get_actual_tcp_pose(wait=False)
        virtual_target_pos  = current_pose[:3] + trans_gain * (target_pose[:3] - current_pose[:3])
        cur_rot = Rotation.from_rotvec(current_pose[3:6])
        tar_rot = Rotation.from_rotvec(target_pose[3:6])
        delta_rot = cur_rot.inv() * tar_rot
        new_delta_rot = Rotation.from_rotvec(rot_gain * delta_rot.as_rotvec())
        virtual_target_rot = cur_rot * new_delta_rot
        virtual_target_pose = np.zeros(6)
        virtual_target_pose[:3] = virtual_target_pos
        virtual_target_pose[3:6] = virtual_target_rot.as_rotvec()
        robot.movel(virtual_target_pose, a = 3.0, v = 0.03, r = 0.008, wait=False)

        start_time = time.time()
        while np.linalg.norm(current_pose[:3] - target_pose[:3]) > 0.002 or np.linalg.norm(delta_rot.as_rotvec()) > 0.01:
            current_pose = robot.get_actual_tcp_pose(wait=False)
            cur_rot = Rotation.from_rotvec(current_pose[3:6])
            delta_rot = cur_rot.inv() * tar_rot
            if time.time() - start_time > 5.0:
                print("miss the actual target pose")
                return False
            
        return True
    
    def move_to_pos(self, target_pose):
        self.robot.movel(target_pose, a = 2.0, v = 0.1)
        print(f"Finish moving to pose: {target_pose}")
    
    def servo_with_speedl(self, target_pose, t = 0.05, max_a = 5.0):
        """
        Plan a trajectory between current pose and target pose using compound trajectory planning
        The command send to robot are velocities
        """
        tar_rot = Rotation.from_rotvec(target_pose[3:6])
        target_speed = np.zeros(6)

        # Initialize the previous target recording
        if self.previous_target_pose is None:
            self.previous_target_pose = target_pose

        control_interval = t / 5.0
        start_time = time.time()
        end_time = start_time + t
        rest_t = t

        # feedforward velocity
        pre_target_rot = Rotation.from_rotvec(self.previous_target_pose[3:6])
        target_delta_rot = pre_target_rot.inv() * tar_rot
        ff_ang_vel = target_delta_rot.as_rotvec() / t
        ff_ang_vel_base = pre_target_rot.apply(ff_ang_vel)

        ff_linear_vel = (target_pose[:3] - self.previous_target_pose[:3]) / t

        
        while rest_t > control_interval:
            current_pose = self.current_TCP_pose[:]
            # current_speed = self.robot.get_actual_tcp_speed(wait=False)

            # proportional correction
            Kp = 20.0
            cur_rot = Rotation.from_rotvec(current_pose[3:6])
            delta_rot = cur_rot.inv() * tar_rot
            p_ang_vel = delta_rot.as_rotvec() * Kp
            p_ang_vel_base = cur_rot.apply(p_ang_vel)
            p_linear_vel = (target_pose[:3] - current_pose[:3]) * Kp

            target_speed[:3] = ff_linear_vel + p_linear_vel
            target_speed[3:6] = ff_ang_vel_base + p_ang_vel_base


            # linear motion part
            # V1(t1 - t0) - (V1 - V0)(V1 - V0) / (2a) = X1 - X0
            # It seems we cannot access EEF speed using ur-interface
            # for i in range(3):
            #     if current_speed[i] * rest_t < target_pose[i] - current_pose[i]:
            #         a = max_a
            #     else:
            #         a = -max_a
            #     sol_part1 = current_speed[i] + a * rest_t
            #     sol_part2 = np.sqrt((current_speed[i] + a * rest_t) * (current_speed[i] + a * rest_t)
            #                         - current_speed[i] * current_speed[i] - 2 * a * (target_pose[i] - current_pose[i]))
            #     v_target1 = sol_part1 - sol_part2
            #     v_target2 = sol_part1 + sol_part2
            #     if (v_target1 - current_speed[i]) / a < rest_t:
            #         target_speed[i] = v_target1
            #     elif (v_target2 - current_speed[i]) / a < rest_t:
            #         target_speed[i] = v_target2
            #     else:
            #         raise NotImplementedError
            self.robot.speedl(target_speed.tolist(), a = max_a, wait=False)
            # print("ff_ang: ", ff_ang_vel * t , " p_ang: ", delta_rot.as_rotvec())
            time.sleep(control_interval)
            rest_t = end_time - time.time()
        
        # current_pose = self.current_TCP_pose[:]
        # Kp = 50.0
        # cur_rot = Rotation.from_rotvec(current_pose[3:6])
        # delta_rot = cur_rot.inv() * tar_rot
        # p_ang_vel = delta_rot.as_rotvec() * Kp
        # p_linear_vel = (target_pose[:3] - current_pose[:3]) * Kp

        # target_speed[:3] = ff_linear_vel + p_linear_vel
        # target_speed[3:6] = ff_ang_vel + p_ang_vel
        # self.robot.speedl(target_speed.tolist(), a = max_a, wait=False)
        # time.sleep(t)
        # rest_t = end_time - time.time()
        
        self.previous_target_pose = target_pose
        
        # It seems speedl can at most operate at 10 Hz, it would be meaningless to use the above more precise control
        # While used in a seperated process, self.robot.get_actual_tcp_pose cannot return actual pose
        # current_pose = self.robot.get_actual_tcp_pose(wait=False)
        # target_speed[:3] = (target_pose[:3] - current_pose[:3]) / t
        # cur_rot = Rotation.from_rotvec(current_pose[3:6])
        # delta_rot = cur_rot.inv() * tar_rot
        # target_speed[3:6] = delta_rot.as_rotvec() / t
        # print("In servo function")
        # print("target: " ,target_pose)
        # print("current", current_pose)
        # print("vel: ", target_speed)
        
        # NOTE: Have to convert numpy arry to list as target speed command!!!
        # For function like movej and movel, the numpy array is converted to list in the _move function called by movej and movel
        # self.robot.speedl(target_speed.tolist(), wait=False)

    def stop_moving(self):
        for i in range(5):
            self.robot.speedj([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], a = 5.0, t = 0.01)
            time.sleep(0.01)
        # self.robot.stopj()
        



        
        
    
    def ur_control_process_func(self, current_TCP_pose, stop_event):
        try:
            while not stop_event.is_set():
                # target_pose = self.data_queue.get_nowait()
                try:
                    command = self.input_queue.get_nowait()
                except Empty:
                    command = None
                    # print("empty target pose, keep waiting")
                if command is not None:
                    # self.servo_with_movel(robot, target_pose)
                    target_pose = command
                    self.servo_with_speedl(target_pose)
                    # self.output_queue.put(Response.reach)
                time.sleep(0.001)

        except Exception as e:
            print(f"[Robot Control Process] An error occurred: {e}")
        finally:
            print("[Robot Control Process] Stopped.")


if __name__ == "__main__":
    # It seems this line will cause error, but without this line, the robotModel.dataDir is constant in the mp.Process thread.
    # The robotModle.dataDir is not updated. Also we do not know if this is caused by the absence of the mp.set_start_method line.
    # mp.set_start_method('spawn', force=True)
    robot_controller = URControlInterface()
    robot_controller.start_tracking()
    print("Robot start receiving commands")
    target_pose = copy.deepcopy(robot_controller.robot.get_actual_tcp_pose(wait=False))
    actual_pose_list = []
    target_pose_list = []
    for i in range(50):
        # print(robot_controller.robotModle.dataDir['actual_TCP_pose'])
        # target_pose = robot_controller.robot.get_actual_tcp_pose()
        # print("target pose: ", target_pose)
        target_pose[1] -= 0.002
        target_pose[3] -= 0.005
        target_pose[5] -= 0.003
        # current_pose = robot_controller.robot.get_actual_tcp_pose(wait=False)
        robot_controller.input_queue.put((target_pose))
        actual_pose_list.append(robot_controller.robot.get_actual_tcp_pose(wait=False))
        target_pose_list.append(copy.deepcopy(target_pose))
        time.sleep(0.04)
        # while True:
        #     try:
        #         signal = robot_controller.output_queue.get_nowait()
        #         break
        #     except Empty:
        #         time.sleep(0.002)
    robot_controller.stop_tracking()

    import matplotlib.pyplot as plt
    actual_pose_list = np.array(actual_pose_list)
    target_pose_list = np.array(target_pose_list)
    for i in range(6):
        plt.plot(target_pose_list[:, i])
        plt.plot(actual_pose_list[:, i])
        plt.legend("target", "actual")
        plt.savefig(f"./media/ff_control{i}.png")
        plt.show()
    
    print(np.max(np.absolute(target_pose_list - actual_pose_list), axis = 0))

