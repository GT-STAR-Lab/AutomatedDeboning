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
import pyrealsense2 as rs
import queue

import URBasic
from utils.nominal_trajectory import *
from utils.realsense import RealSenseSystem

class RealChicken(gym.Env):
    def __init__(self, conetip_pos_in_robot = None, log_data = False, with_residual=True, without_force = False):
        self.without_force_obs = without_force
        self.with_residual = with_residual
        if conetip_pos_in_robot is None:
            raise ValueError("cone tip pos in robot can not be None")
        self.conetip_pos_in_robot = np.array(conetip_pos_in_robot)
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
        self.pre_length = 10
        self.after_length = 20
        self.trajectory_length1 = 50
        self.trajectory_length2 = 50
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
        self.robotModle = URBasic.robotModel.RobotModel()
        self.robot = URBasic.urScriptExt.UrScriptExt(host=self.host,robotModel=self.robotModle,hasForceTorque=True)

        # robot data reading thread
        self.read_data_thread = threading.Thread(target=self.log_robot_data, args=(self.stop_recording_event,self.robotModle))

        # video recorder
        self.video_recorder = RealSenseSystem()
        

        # program start time
        self.start_time = time.time()
        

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
        # try limit residual pos more to avoid robot entering protective stop status
        self.residual_pos[1] = np.clip(self.residual_pos[1], -0.02, 0.03)
        self.residual_pos[2] = np.clip(self.residual_pos[2], -0.00, 0.01)

        self.global_pos[self.outer_progress, :] += self.residual_pos
        # self.global_pos[self.outer_progress:, :] += delta_pos

        current_rot = self.global_rot[self.outer_progress, :]
        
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

        

        
        # read current knife state, and send action command to the robot
        current_target_pose = self.simpose2urpose(self.global_pos[self.outer_progress, :], self.global_rot[self.outer_progress, :])
        self.robot.movel(pose=current_target_pose, a=self.acc, v=self.vel)
        # time.sleep(0.1)
        
        
        # knife pose observation is read from the robot, instead of global_pos and global_rot
        current_simpose = self.urpose2simpose(self.current_TCP_pos)
        self.obs_buf[:3] = current_simpose[:3]
        self.obs_buf[3:7] = current_simpose[3:7]

        # future plan:
        self.obs_buf[7:10] = self.global_pos[self.outer_progress + 1, :]
        self.obs_buf[10:14] = self.global_rot[self.outer_progress + 1, :]
        # Smooth force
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
            # TODO: (Need to test cutting force then redesign normalizing scale)normalize force
            self.obs_buf[14] = np.clip((averaged_force[0] * 0.08 // 1.0) * 0.1, a_min=-1.0, a_max=1.0)
            self.obs_buf[15] = np.clip((averaged_force[1] * 0.5 // 1.0) * 0.1, a_min=-1.0, a_max=1.0)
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
        if self.with_residual:
            print("res: ", self.residual_pos, self.residual_rot)
            self.data_buffer.append({'action' : action, 'obs': self.obs_buf})

        
        # print(self.outer_progress, "reward: ", reward, " action penalty: ", action_penalty, " bone cut: ", bone_cut, " force penalty: ", force_penalty)
        self.outer_progress += 1
        reward = None

        # early stop 1 step, because observation need 1 step's future global pose
        # if self.outer_progress >= self.trajectory_length - 1 or bone_cut:
        if self.outer_progress >= self.trajectory_length - 15:
            self.terminated = True
        # elif success:
        #     self.terminated = True
        else:
            self.terminated = False

        if self.terminated:
            self.stop_recording_event.set()
            self.recorded_images = self.video_recorder.stop_recording()
            self.video_recorder.stop_capture()
            self.save_recorded_images()
            self.read_data_thread.join()
            self.robot.close()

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

        self.data_buffer = []

        # TODO: convert waypoints and trajectory into real world coordinate
        # In real world, the knife coordinate can directly be defined at the knife tip, no need for manual conversion
        # self.rand_shift = 0.05
        # TODO: The actual nominal trajectory need to complete all 6 points,
        # and our residual policy will only be applied between the 2nd and 4th points
        waypoints = self.waypoints_full[1:4, :]

        # Because the cone we are using is a little bit bigger than the cone previously used in GTRI, have to move 
        # the hardcoded 4th waypoints a little bit further from the cone
        waypoints[2, 1] = waypoints[2, 1] + 0.01

        # scale used in sim
        self.way2sim_scale = 5.0
        # the offset used in sim
        self.way2sim_offset = np.array([0.2, 0.09, 0.1]) # [0.15, 0.4, 0.02]

        waypoints[:, :3] = waypoints[:, :3] * self.way2sim_scale + self.way2sim_offset
        trajectory_pos, trajectory_rot = self._waypoints2trajectory(waypoints, [self.trajectory_length1, self.trajectory_length2])

        rot = Rotation.from_matrix(trajectory_rot)
        trajectory_quat = rot.as_quat()

        # trajectory_pos = (trajectory_pos + offset) * scale

        # compute knife center pos from knife tip pos
        z_dir_vec = np.array([[0.], [0.], [0.2]])
        z_dir_vec_in_world = trajectory_rot @ z_dir_vec

        trajectory_pos = trajectory_pos + z_dir_vec_in_world.squeeze()

        self.load_global_trajectory(trajectory_pos, trajectory_quat)
        self.outer_progress = 0

        # read current knife pose from robot, then store the previous knife pose as well
        # Also send action command to the robot

        first_waypoint = self.simpose2urpose(trajectory_pos[0, :], trajectory_quat[0, :])
        self.robot.movel(pose=first_waypoint, a=self.acc, v=self.vel)
        self.outer_progress += 1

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

        # self.avoid_bone = True
        # self.consecutive_bone_cut_count = 0
        # self.bone_cut_count = 0

        # put current pos, rot, force, torque, and residual action into observation, which
        # are not trajectory_pos and trajectory_quat
        current_simpose = self.urpose2simpose(self.current_TCP_pos)
        self.obs_buf[:3] = current_simpose[:3]
        self.obs_buf[3:7] = current_simpose[3:7]
        self.obs_buf[7:10] = trajectory_pos[1, :]
        self.obs_buf[10:14] = trajectory_quat[1, 3:7]
        # force is zero at the beginning
        self.obs_buf[14:17] = 0.0
        self.obs_buf[17:20] = 0.0
        # residual action
        if not self.without_force_obs:
            self.obs_buf[20:26] = 0

        self.terminated = False
        info = {"info":None}
        
        return self.obs_buf, info
    
    def pre_reset(self, wingpoint = None):
        if wingpoint is None:
            raise ValueError("Wingpoint data cannot be None")
        self.wingpoint = wingpoint[:]
        # wing point reading from robot is in robot frame, convert it to cone tip frame
        wingpoint = np.array(wingpoint) - self.conetip_pos_in_robot
        left_key_points = cal_left_keypoint(wingpoint)
        self.waypoints_full = cal_waypoint(left_key_points)

        # Because the cone we are using is bigger than the one they calibrate nominal trajectory, we have to refine it
        self.waypoints_full[:, 1] = self.waypoints_full[:, 1] + 0.01
        # self.waypoints_full[2:, 1] = self.waypoints_full[2:, 1] + 0.01
        self.waypoints_full[2:, 1] = self.waypoints_full[2:, 1] + 0.005
        self.waypoints_full[3:, 1] = self.waypoints_full[3:, 1] + 0.005

        pre_waypoints = self.waypoints_full[0:2, :]
        print("1st and 2nd waypoints:")
        print(pre_waypoints)

        pre_trajectory_pos, pre_trajectory_rot = self._waypoints2trajectory(pre_waypoints, [self.pre_length])

        rot = Rotation.from_matrix(pre_trajectory_rot)
        pre_trajectory_pos = pre_trajectory_pos + self.conetip_pos_in_robot
        pre_trajectory_rotvec = rot.as_rotvec()

        self.video_recorder.start_capture()
        self.video_recorder.start_recording()
        print("camera recording started")

        for i in range(len(pre_trajectory_pos)):
            if i < 3:
                continue
            target_pose = np.concatenate([pre_trajectory_pos[i, :], pre_trajectory_rotvec[i, :]], axis = 0)
            self.robot.movel(pose=target_pose, a=self.acc, v=self.vel)
            # if not camera_start:
            #     self.video_recorder.start_capture()
            #     self.video_recorder.start_recording()
            #     print("camera recording started")
            #     camera_start = True


        
    def after_terminate(self):
        after_waypoints = self.waypoints_full[3:6]
        after_trajectory_pos, after_trajectory_rot = self._waypoints2trajectory(after_waypoints, [self.after_length // 2, self.after_length //2])

        rot = Rotation.from_matrix(after_trajectory_rot)
        after_trajectory_pos = after_trajectory_pos + self.conetip_pos_in_robot
        after_trajectory_rotvec = rot.as_rotvec()

        for i in range(len(after_trajectory_pos)):
            target_pose = np.concatenate([after_trajectory_pos[i, :], after_trajectory_rotvec[i, :]], axis = 0)
            self.robot.movel(pose=target_pose, a=self.acc, v=self.vel)
    
    def _waypoints2trajectory(self, waypoints, length):
        """
        note length would be a list
        """
        trajectory_pos = []
        x_axis_spacing = np.concatenate([np.linspace(i, i+1, length[i]) for i in range(len(length))])

        for i in range(3):
            cs = CubicSpline(np.arange(waypoints.shape[0]), waypoints[:, i])
            interpolated = cs(x_axis_spacing)
            trajectory_pos.append(interpolated)
            # plt.scatter(np.arange(waypoints.shape[0]), waypoints[:, i])
            # plt.plot(np.linspace(0, waypoints.shape[0] - 1, length), interpolated)
            # plt.show()
        
        # Can not directly interpolate Euler angle
        waypoints_rot = Rotation.from_euler('XYZ', waypoints[:, 3:6])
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
        with open(f'data/robot_trajectory/cutting_chicken_data_with_{self.with_residual}_residual_{self.start_time:.0f}.pickle',
                   'wb') as f:
            if self.with_residual:
                pickle.dump({"data":data_list, "buffer": self.data_buffer,
                             "wingpoint_in_robot_base": self.wingpoint, "cone_tip_pos" : self.conetip_pos_in_robot}, f)
            else:
                pickle.dump({"data":data_list, "wingpoint_in_robot_base": self.wingpoint, "cone_tip_pos" : self.conetip_pos_in_robot}, f)

    def save_recorded_images(self):
        # data_list = np.array(data_list)
        with open(f'data/robot_trajectory/cutting_chicken_images_with_{self.with_residual}_residual_{self.start_time:.0f}.pickle',
                   'wb') as f:
            pickle.dump(self.recorded_images, f)

    def urpose2simpose(self, urpose):
        rot = Rotation.from_rotvec(urpose[3:6])
        simpose = np.zeros(7)
        # convert knife tip pos in UR base frame to conetip frame
        knife_tip_pos_in_cone = urpose[:3] - self.conetip_pos_in_robot
        # convert knife tip pos in conetip frame to sim
        knife_tip_pos_in_sim = knife_tip_pos_in_cone * self.way2sim_scale + self.way2sim_offset
        # compute knife center pos in sim
        z_dir_vec = np.array([[0.], [0.], [0.2]])
        z_dir_vec_in_sim = rot.as_matrix() @ z_dir_vec
        simpose[:3] = knife_tip_pos_in_sim + z_dir_vec_in_sim.squeeze()
        simpose[3:7] = rot.as_quat()

        return simpose
    
    def simpose2urpose(self, simpos, simrot):
        rot = Rotation.from_quat(simrot)
        # compute the knife tip pos in sim from knife center pos in sim
        z_dir_vec = np.array([[0.], [0.], [-0.2]])
        z_dir_vec_in_sim = rot.as_matrix() @ z_dir_vec
        knife_tip_pos_in_sim = simpos + z_dir_vec_in_sim.squeeze()
        # convert knife tip pos in sim to knife tip pos in conetip frame
        knife_tip_pos_in_cone = (knife_tip_pos_in_sim - self.way2sim_offset) / self.way2sim_scale
        # convert knife tip pos in conetip frame to UR base frame
        knife_tip_pos_in_ur = knife_tip_pos_in_cone + self.conetip_pos_in_robot

        return np.concatenate([knife_tip_pos_in_ur, rot.as_rotvec()], axis=0)
    


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_dir', action='store', type=str)
    parser.add_argument('--without_force_obs', action='store_true', default=False)
    args = parser.parse_args()

    hardware_env = RealChicken(log_data=True, without_force=args.without_force_obs)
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