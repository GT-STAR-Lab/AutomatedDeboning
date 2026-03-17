from mpm3d.mpm3d_gym_wrapped import MPM3D
from stable_baselines3 import SAC, PPO, DDPG, TD3
import pickle
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Slerp
import matplotlib.pyplot as plt

import numpy as np
import taichi as ti
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3.common.logger import configure
from stable_baselines3.common.callbacks import BaseCallback
import time
import threading
import argparse
import copy
import multiprocessing as mp

import URBasic
from real_world.chicken_model import RealChicken
from real_world.ur_control import URControlInterface
from utils.realsense import RealSenseSystem

class RealDeformable(gym.Env):
    def __init__(self, log_data = False, without_force = False):
        self.without_force_obs = without_force
        # action and observation space
        if self.without_force_obs:
            self.observation_space = spaces.Box(low = -1.0, high = 1.0, shape = (6 + 7 + 7,), dtype = float)
            self.obs_buf = np.zeros(7 + 6 + 7)
        else:
            self.observation_space = spaces.Box(low = -1.0, high = 1.0, shape = (6 + 7 + 7 + 6,), dtype = float)
            self.obs_buf = np.zeros(7 + 6 + 7 + 6)
        self.action_space = spaces.Box(low = -1.0, high = 1.0, shape = (6,), dtype = float)
        dim = 3
        self.dim = dim
        self.dt = 2e-4
        self.steps = 25

        self.outer_progress = 0
        self.trajectory_length1 = 45
        self.trajectory_length2 = 75
        self.trajectory_length = self.trajectory_length1 + self.trajectory_length2
        self.global_pos = None
        self.global_rot = None

        # robot parameters
        self.host = '192.168.1.100'   #E.g. a Universal Robot offline simulator, please adjust to match your IP
        self.acc = 1.2
        self.vel = 0.1

        self.current_TCP_pos = None
        self.current_FT_reading = None

        self.log_data = log_data

        self.stop_recording_event = threading.Event()

        # robot control module
        # self.robotModle = URBasic.robotModel.RobotModel()
        # self.robot = URBasic.urScriptExt.UrScriptExt(host=self.host,robotModel=self.robotModle,hasForceTorque=True)
        self.robot_controller = URControlInterface()

        # robot data reading thread
        self.read_data_thread = threading.Thread(target=self.log_robot_data, args=(self.stop_recording_event,self.robot_controller.robotModle))
        
        # video recorder
        self.video_recorder = RealSenseSystem(resolution=(1280, 720))
        

        # program start time
        self.start_time = time.time()
        self.temp_time = time.time()

        # load K matrix
        # predict_dir = './data/predicted_trajectory'
        # k_matrix = pickle.load(open(os.path.join(predict_dir, f"koopman_matrix.p"), "rb"))
        # self.koopman_operator = Koopman(k_matrix)
    
    def step(self, action):
        """
        action include two parts, delta position and angular velocity
        """

        # take the average of the force from 25 steps force
        # TODO: We can also average real force by reading force signal at a higher freq than control freq

        # TODO: discretize the force

        # record the smoothed force
        # self.smoothed_force_recording[0].append(self.smoothed_force[0])
        # self.smoothed_force_recording[1].append(self.smoothed_force[1])
        # self.smoothed_force_recording[2].append(self.smoothed_force[2])
        # self.smoothed_force_recording.append(self.smoothed_force)
        # self.smoothed_torque_recording.append(self.smoothed_torque)
        # self.force_recording.append(average_force)
        # self.torque_recording.append(average_torque)

        action_scale = 0.005
        delta_pos = action[:3] * action_scale
        self.residual_pos += delta_pos
        self.residual_pos = np.clip(self.residual_pos, -0.03, 0.03)

        self.global_pos[self.outer_progress, :] += self.residual_pos
        # self.global_pos[self.outer_progress:, :] += delta_pos

        current_rot = self.global_rot[self.outer_progress, :]
        # TODO: might need to change the range of ang_vel according to the simulation
        ang_vel = action[3:6] * action_scale * 2.0
        self.residual_rot += ang_vel
        self.residual_rot = np.clip(self.residual_rot, -0.2, 0.2)
        
        ang_vel_in_quat = np.concatenate([self.residual_rot, [0]], axis = 0)
        # quaternion multiplication
        quat_mul_scalar = current_rot[3] * ang_vel_in_quat[3] - np.dot(current_rot[:3], ang_vel_in_quat[:3])
        quat_mul_vec = ang_vel_in_quat[3] * current_rot[:3] + current_rot[3] * ang_vel_in_quat[:3] + np.cross(ang_vel_in_quat[:3], current_rot[:3])
        self.global_rot[self.outer_progress, :3] += quat_mul_vec
        self.global_rot[self.outer_progress, 3] += quat_mul_scalar
        # self.global_rot[self.outer_progress:, :3] += quat_mul_vec
        # self.global_rot[self.outer_progress:, 3] += quat_mul_scalar

        

        
        # TODO: read current and previous knife state, and send action command to the robot
        current_target_pose = np.concatenate([self.simpos2urpos(self.global_pos[self.outer_progress, :]), 
                                              self.simrot2urrot(self.global_rot[self.outer_progress, :])], axis = 0)
        self.robot_controller.input_queue.put((current_target_pose))
        self.target_pose_list.append(current_target_pose)
        self.actual_pose_list.append(self.current_TCP_pos)
        time.sleep(0.0497)
        current_time = time.time()
        print(f"spend time: ", current_time - self.temp_time)
        self.temp_time = current_time
        
        
        # TODO: update observation buffer, which is read from the robot, instead of global_pos and global_rot
        current_simpose = self.urpose2simpose(self.current_TCP_pos)
        self.obs_buf[:3] = current_simpose[:3]
        self.obs_buf[3:7] = current_simpose[3:7]

        # future plan:
        self.obs_buf[7:10] = self.global_pos[self.outer_progress + 1, :]
        self.obs_buf[10:14] = self.global_rot[self.outer_progress + 1, :]
        # TODO: Normalize force and torque
        # self.obs_buf[14:17] = self.smoothed_force * 0.1
        # self.obs_buf[17:20] = self.smoothed_torque * 10.0 # might need to multiply 100.0
        start_idx = len(self.force_recording) - 6 # because every step we collect 6 force data points approximately
        if start_idx < 0:
            start_idx = 0
        # print(self.force_recording[start_idx:])
        averaged_force = np.mean(np.array(self.force_recording[start_idx:])[:, :3], axis=0)
        if self.without_force_obs:
            self.obs_buf[14:17] = self.residual_pos * 30.0
            self.obs_buf[17:20] = self.residual_rot * 3.0
        else:
            # self.obs_buf[14:17] = self.current_FT_reading[:3] # (self.smoothed_force // 1.0) * 0.1
            # normalize force
            self.obs_buf[14] = np.clip((averaged_force[0] * 0.5 // 1.0) * 0.1, a_min=-1.0, a_max=1.0)
            self.obs_buf[15] = np.clip((averaged_force[1] * 2 // 1.0) * 0.1, a_min=-1.0, a_max=1.0)
            self.obs_buf[16] = np.clip((averaged_force[2] * 0.5 // 1.0) * 0.1, a_min=-1.0, a_max=1.0)

            self.obs_buf[17:20] = 0.0 # self.current_FT_reading[3:6] # (self.smoothed_torque * 1000.0 // 1.0) * 0.1

            # self.obs_buf[14:17] = self.bone1_pos
            # self.obs_buf[17:20] = self.bone2_pos
            self.obs_buf[20:23] = self.residual_pos * 30.0
            self.obs_buf[23:26] = self.residual_rot * 3.0
            print(self.obs_buf[14:17])
        # self.obs_buf[14:17] = self.obs_buf[17:20]
        # self.obs_buf[17:20] = self.obs_buf[20:23]
        # self.obs_buf[20:23] = self.obs_buf[23:26]
        # self.obs_buf[23:26] = self.obs_buf[26:29]
        # self.obs_buf[26:29] = self.smoothed_force * 0.1

        
        # print(self.outer_progress, "reward: ", reward, " action penalty: ", action_penalty, " bone cut: ", bone_cut, " force penalty: ", force_penalty)
        self.outer_progress += 1
        reward = None

        # early stop 1 step, because observation need 1 step's future global pose
        # if self.outer_progress >= self.trajectory_length - 1 or bone_cut:
        if self.outer_progress >= self.trajectory_length - 20:
            self.terminated = True
        # elif success:
        #     self.terminated = True
        else:
            self.terminated = False

        if self.terminated:
            self.robot_controller.stop_tracking()
            self.stop_recording_event.set()
            self.recorded_images = self.video_recorder.stop_recording()
            self.video_recorder.stop_capture()
            self.save_recorded_images()
            self.read_data_thread.join()
            self.actual_pose_list = np.array(self.actual_pose_list)
            self.target_pose_list = np.array(self.target_pose_list)

            # title_list = ['x', 'y', 'z', 'rx', 'ry', 'rz']
            # for i in range(self.actual_pose_list.shape[1]):
            #     plt.plot(self.target_pose_list[:, i])
            #     plt.plot(self.actual_pose_list[:, i])
            #     plt.title(title_list[i])
            #     plt.savefig(f'./media/ff_control{i}.png')
            #     # plt.show()
            #     plt.close()
            # self.robot_controller.stop_tracking()

        # if self.terminated:
        #     self.smoothed_torque_recording = np.array(self.smoothed_torque_recording)
        #     self.torque_recording = np.array(self.torque_recording)
        #     self.smoothed_force_recording = np.array(self.smoothed_force_recording)
        #     self.force_recording = np.array(self.force_recording)
        #     plt.figure(figsize=(8, 3))
        #     plt.rcParams.update({'font.size': 12})
        #     # plt.plot(self.force_recording[:, 2])
        #     plt.plot(self.smoothed_force_recording[:, 1])
        #     plt.ylabel("force/N")
        #     plt.title("z")
        #     plt.savefig("./media/force_z.png")
        #     plt.show()
        #     plt.close()

        truncated = False
        # info = {"is_success":success}
        info = {"bone_cut_count":None,
                "is_success":None}
        


        # print(f"\033[93m{self.outer_progress}\033[0m")
        return self.obs_buf, reward, self.terminated, truncated, info
    
    def reset(self, seed = None, option = None):

        # residual position and orientation
        self.residual_pos = np.zeros(3)
        self.residual_rot = np.zeros(3)

        # TODO: convert waypoints and trajectory into real world coordinate
        # In real world, the knife coordinate can directly be defined at the knife tip, no need for manual conversion
        self.rand_shift = (np.random.rand() - 0.5) * 0.1
        # self.rand_shift = -0.045
        waypoints = np.zeros((3, 6))
        waypoints[0, :3] = [0.5, 0.35, 0.5]
        waypoints[1, :] = [0.25, 0.28, 0.35, 0, -np.pi / 2, np.pi / 8]
        waypoints[2, :] = [0.22, 0.35, 0.06, 0, -np.pi / 2, 0]

        # TODO: The scale need to match the real to sim! In sim the distance between bone pos is 0.25 m.
        # Check the distance between bone pos in real
        self.scale = 0.2
        # TODO: the offset also need to match real to sim! Measure the height of the deformable model and position of the
        # sphere using the robot to determine the offset
        self.offset = [-0.0363, 0.335, -0.0176] # previously [-0.0363, 0.3296, -0.0176]

        # waypoints[:, :3] = waypoints[:, :3] * self.scale + self.offset
        trajectory_pos, trajectory_rot = self._waypoints2trajectory(waypoints, [self.trajectory_length1, self.trajectory_length2])

        rot = Rotation.from_matrix(trajectory_rot)
        trajectory_quat = rot.as_quat()

        # trajectory_pos = (trajectory_pos + offset) * scale

        self.load_global_trajectory(trajectory_pos, trajectory_quat)
        self.outer_progress = 0

        # TODO: real current knife pose from robot, then store the previous knife pose as well
        # Also send action command to the robot
        first_waypoint = np.zeros(6)
        first_waypoint[:3] = self.simpos2urpos(trajectory_pos[0, :])
        first_waypoint[3:6] = self.simrot2urrot(trajectory_quat[0, :]) # Rotation.from_euler('ZYX', waypoints[0, 3:6])
        # self.robot_controller.move_to_pos(first_waypoint)
        self.robot_controller.start_tracking()
        self.outer_progress += 1

        self.target_pose_list = []
        self.actual_pose_list = []

        # TODO: read current force/torque value
        self.smoothed_force = np.array([0., 0., 0.])
        self.accumulated_diff = np.array([0., 0., 0.])
        self.force_smoother_memory = []
        self.smoothed_force_recording = []
        self.force_recording = []
        
        self.smoothed_torque = np.array([0., 0., 0.])
        self.accumulated_torque_diff = np.array([0., 0., 0.])
        self.torque_smoother_memory = []
        self.smoothed_torque_recording = []
        self.torque_recording = []

        # start reading sensor data
        self.read_data_thread.start()
        self.video_recorder.start_capture()
        self.video_recorder.start_recording()

        # self.avoid_bone = True
        # self.consecutive_bone_cut_count = 0
        # self.bone_cut_count = 0

        # TODO: put current pos, rot, force, torque, and residual action into observation, which
        # are not trajectory_pos and trajectory_quat
        current_simpose = self.urpose2simpose(self.current_TCP_pos)
        self.obs_buf[:3] = current_simpose[:3]
        self.obs_buf[3:7] = current_simpose[3:7]
        self.obs_buf[7:10] = trajectory_pos[1, :]
        self.obs_buf[10:14] = trajectory_quat[1, 3:7]
        # TODO: might need to discretize force
        self.obs_buf[14:17] = 0.0
        self.obs_buf[17:20] = 0.0
        # residual action
        if not self.without_force_obs:
            self.obs_buf[20:26] = 0

        self.terminated = False
        info = {"info":None}
        
        return self.obs_buf, info
    
    def _waypoints2trajectory(self, waypoints, length):
        """
        note length would be a list
        """
        trajectory_pos = []
        x_axis_spacing = np.concatenate([np.linspace(i, i+1, length[i] + 1)[:-1] for i in range(len(length))])

        for i in range(3):
            cs = CubicSpline(np.arange(waypoints.shape[0]), waypoints[:, i])
            interpolated = cs(x_axis_spacing)
            trajectory_pos.append(interpolated)
            # plt.scatter(np.arange(waypoints.shape[0]), waypoints[:, i])
            # plt.plot(np.linspace(0, waypoints.shape[0] - 1, length), interpolated)
            # plt.show()
        
        # Can not directly interpolate Euler angle
        waypoints_rot = Rotation.from_euler('ZYX', waypoints[:, 3:6])
        slerp = Slerp(np.arange(waypoints.shape[0]), waypoints_rot)
        interpolated_rots = slerp(x_axis_spacing)
        
        return np.array(trajectory_pos).T, interpolated_rots.as_matrix()
    
    def load_global_trajectory(self, global_pos, global_rot):
        self.global_pos = global_pos
        self.global_rot = global_rot

    def log_robot_data(self, event, robotModle):
        if self.log_data:
            data_list = []
            # For realtime showing force profile
            force_data = []
            # plt.ion()
            # fig = plt.figure()
            # plt.rcParams.update({'font.size': 12})
            # ax = fig.add_subplot(111)

        while not event.is_set():
            # print("log data thread: ", np.concatenate([robotModle.dataDir['actual_TCP_pose'], robotModle.dataDir['urPlus_force_torque_sensor']], axis = 0))
            if self.log_data:
                # data_list.append(np.concatenate([robotModle.dataDir['actual_TCP_pose'], 
                #                                  robotModle.dataDir['actual_TCP_speed'],
                #                                  robotModle.dataDir['actual_q'],
                #                                  robotModle.dataDir['urPlus_force_torque_sensor']], axis = 0))
                data_list.append(copy.deepcopy(robotModle.dataDir))
                # For realtime showing force profile
                # line1, = ax.plot(np.array(force_data)[:, 0])
                # fig.canvas.draw()
                # fig.canvas.flush_events()
                # plt.cla()

            self.current_TCP_pos = robotModle.dataDir['actual_TCP_pose']
            self.current_FT_reading = robotModle.dataDir['urPlus_force_torque_sensor']
            self.force_recording.append(robotModle.dataDir['urPlus_force_torque_sensor'])
            time.sleep(0.05)
        
        
        # data_list = np.array(data_list)
        with open(f'data/robot_trajectory/cutting_data_{self.trajectory_length1}_{self.trajectory_length2}_{self.rand_shift:.5f}_{self.start_time:.0f}.pickle',
                   'wb') as f:
            pickle.dump(data_list, f)
    
    def save_recorded_images(self):
        # data_list = np.array(data_list)
        with open(f'data/robot_trajectory/cutting_images_{self.trajectory_length1}_{self.trajectory_length2}_{self.rand_shift:.5f}_{self.start_time:.0f}.pickle',
                   'wb') as f:
            pickle.dump(self.recorded_images, f)

    def urpose2simpose(self, urpose):
        rot = Rotation.from_rotvec(urpose[3:6])
        simpose = np.zeros(7)
        # Convert urpose to simulation coordinate, also subtract rand_shift to create knife centric coordinate,
        # because in simulation, the nominal trajectory is constant (so that the agent is unaware of bone position)
        simpose[:3] = (urpose[:3] - self.offset) / self.scale
        simpose[1] -= self.rand_shift
        simpose[3:7] = rot.as_quat()

        return simpose
    
    def simrot2urrot(self, simrot):
        rot = Rotation.from_quat(simrot)

        return rot.as_rotvec()
    
    def simpos2urpos(self, simpos):
        simpos[1] += self.rand_shift
        return simpos  * self.scale + self.offset


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_dir', action='store', type=str)
    parser.add_argument('--without_force_obs', action='store_true', default=False)
    parser.add_argument('--chicken_env', action='store_true', default=False)
    parser.add_argument('--conetip_pos', nargs=3, type = float)
    parser.add_argument('--wingpoint', nargs=3, type = float)
    args = parser.parse_args()
    # This set_start_method line is raising error
    # mp.set_start_method('spawn', force=True)

    if args.chicken_env:
        if args.model_dir:
            with_residual = True
        else:
            with_residual = False
        hardware_env = RealChicken(conetip_pos_in_robot = args.conetip_pos,
            log_data=True, with_residual=with_residual, without_force=args.without_force_obs)
        if args.model_dir:
            model = PPO.load(args.model_dir)
        hardware_env.pre_reset(wingpoint=args.wingpoint)
        obs, _ = hardware_env.reset()
        
        for i in range(100):
            if args.model_dir:
                action, _states = model.predict(obs, deterministic=True)
            else:
                print(f"\033[93m {i}: running purely nominal trajectory, without residual action")
                action = np.zeros(6)
            if hardware_env.terminated:
                break
            obs, reward, terminated, truncated, info = hardware_env.step(action)
            
    else:
        hardware_env = RealDeformable(log_data=True, without_force=args.without_force_obs)
        if args.model_dir:
            model = PPO.load(args.model_dir)
        obs, _ = hardware_env.reset()
        
        for i in range(100):
            if args.model_dir:
                action, _states = model.predict(obs, deterministic=True)
            else:
                print("\033[93m running purely nominal trajectory, without residual action")
                action = np.zeros(6)
            if hardware_env.terminated:
                break
            obs, reward, terminated, truncated, info = hardware_env.step(action)
            # print(i)