"""
The knife contact model adds the blade contact, which will push the particles aside and forward (45 degrees).
And the knife model is thicker, we also increase the density of the bone sphere by assigning more particles inside
the sphere. And the global planned trajectory is a customized nominal trajectory
"""
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import SAC, PPO, DDPG, TD3
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.logger import configure
import pickle
import os
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Slerp
from scipy.linalg import expm

import taichi as ti

from koopman.koopman import Koopman
from utils.nominal_trajectory import *

@ti.data_oriented
class ChickenModel(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 30}
    def __init__(self, render_mode = None, without_force = False):
        self.without_force_obs = without_force
        # action and observation space
        if self.without_force_obs:
            self.observation_space = spaces.Box(low = -1.0, high = 1.0, shape = (6 + 7 + 7,), dtype = float)
            self.obs_buf = np.zeros(7 + 6 + 7)
        else:
            self.observation_space = spaces.Box(low = -1.0, high = 1.0, shape = (6 + 7 + 7 + 6,), dtype = float)
            self.obs_buf = np.zeros(7 + 6 + 7 + 6)
        self.action_space = spaces.Box(low = -1.0, high = 1.0, shape = (6,), dtype = float)
        print("obs dim: ", self.observation_space.shape)
        print("action dim: ", self.action_space.shape)
        dim = 3
        self.dim = dim
        self.dt = 2e-4
        self.steps = 80 # 25
        self.n_grid = 64
        self.n_particles = self.n_grid**dim // 2 ** (dim - 1) * 2
        print("particle numbers:")
        print(self.n_particles)

        self.dx = 1 / self.n_grid

        self.p_rho = 1
        self.p_vol = (self.dx * 0.5) ** 2
        self.p_mass = self.p_vol * self.p_rho
        self.GRAVITY = [0, 0, -9.8]
        self.bound = 3
        E = 1000  # Young's modulus
        nu = 0.2  #  Poisson's ratio
        self.mu_0 = E / (2 * (1 + nu))
        self.lambda_0 = E * nu / ((1 + nu) * (1 - 2 * nu))  # Lame parameters

        self.F_x = ti.Vector.field(dim, float, self.n_particles)
        self.F_v = ti.Vector.field(dim, float, self.n_particles)
        self.F_C = ti.Matrix.field(dim, dim, float, self.n_particles)
        self.F_dg = ti.Matrix.field(3, 3, dtype=float, shape=self.n_particles)  # deformation gradient
        self.F_Jp = ti.field(float, self.n_particles)

        self.F_colors = ti.Vector.field(4, float, self.n_particles)
        self.F_materials = ti.field(int, self.n_particles)
        self.F_grid_v = ti.Vector.field(dim, float, (self.n_grid,) * dim)
        self.F_grid_m = ti.field(float, (self.n_grid,) * dim)
        self.F_used = ti.field(int, self.n_particles)

        self.neighbour = (3,) * dim

        self.outer_progress = 0
        self.trajectory_length1 = 50
        self.trajectory_length2 = 50
        self.trajectory_length = self.trajectory_length1 + self.trajectory_length2
        self.cutter_trajectory_pos = ti.Vector.field(dim, float, 2)
        self.cutter_trajectory_rot = ti.Matrix.field(dim, dim, float, 2)
        self.cutter_substep_trajectory_pos = ti.Vector.field(dim, float, self.steps)
        self.cutter_substep_trajectory_rot = ti.Matrix.field(dim, dim, float, self.steps)
        self.sub_progress_buf = ti.field(int, ())
        self.force_line = ti.Vector.field(dim, float, 2)
        self.global_pos = None
        self.global_rot = None
        self.progress_buf = ti.field(int, ())

        # determine whether the knife cuts into bones
        self.two_side_close_to_bone = ti.field(int, 4)
        self.bone1_pos = np.array([0.2, 0.2, 0.4])
        self.bone2_pos = np.array([0.4, 0.4, 0.4])
        self.bone1_pos_taichi = ti.Vector.field(dim, float, ())
        self.bone2_pos_taichi = ti.Vector.field(dim, float, ())
        self.bone_size = 0.1
        self.pointABC = ti.Vector.field(dim, float, 3)
        self.ABC_colors = ti.Vector.field(3, float, 3)
        self.if_bone_cut = False

        self.cutter_pos = ti.Vector.field(dim, float, ())
        self.cutter_rot = ti.Matrix.field(dim, dim, float, ())
        self.cutter_vel = ti.Vector.field(dim, float, ())
        self.cutter_ang_vel = ti.Vector.field(dim, float, ())
        self.cutter_force = ti.Vector.field(dim, float, ()) # force applying to the cutter from particles, position on cutter COM, orientation is world frame
        self.cutter_torque = ti.Vector.field(dim, float, ())
        self.cutter_size = ti.Vector.field(dim, float, ())
        self.cutter_vertices = ti.Vector.field(3, float, 8)
        self.cutter_vertices_in_cutter_frame = ti.Vector.field(3, float, 8)
        self.cutter_v_indices = ti.field(int, 12 * 3)
        self.cutter_colors = ti.Vector.field(3, dtype=float, shape=8)
        self.cutter_v_indices.from_numpy(np.array([0, 1, 2, 1, 2, 3, 0, 2, 6, 0, 4, 6,
                                                   1, 5, 7, 1, 3, 7, 5, 4, 6, 5, 7, 6,
                                                   0, 4, 5, 0, 1, 5, 2, 6, 7, 2, 3, 7]))
        
        self.BONE1 = 0
        self.JELLY = 1
        self.BONE2 = 2

        self.window = None
        self.render_mode = render_mode

        # load K matrix
        predict_dir = './data/predicted_trajectory'
        k_matrix = pickle.load(open(os.path.join(predict_dir, f"koopman_matrix.p"), "rb"))
        self.koopman_operator = Koopman(k_matrix)
    
    def step(self, action):
        """
        action include two parts, delta position and angular velocity
        """

        # bone cut detection and force pre-processing
        bone_cut = False
        # take the average of the force from 25 steps force
        average_force = [[], [], []]
        average_torque = [[], [], []]
        for _ in range(self.steps):
            self.substep(*self.GRAVITY)
            average_force[0].append(self.cutter_force[None][0])
            average_force[1].append(self.cutter_force[None][1])
            average_force[2].append(self.cutter_force[None][2])
            average_torque[0].append(self.cutter_torque[None][0])
            average_torque[1].append(self.cutter_torque[None][1])
            average_torque[2].append(self.cutter_torque[None][2])
            if self.two_side_close_to_bone[0] * self.two_side_close_to_bone[1] or self.two_side_close_to_bone[2] * self.two_side_close_to_bone[3]:
                bone_cut = True
        self.if_bone_cut = bone_cut

        average_force = np.mean(np.array(average_force), axis = 1)
        average_torque = np.mean(np.array(average_torque), axis = 1)

        # smooth the force
        self.smoothed_force = (average_force - self.smoothed_force) * 0.05 + self.smoothed_force + self.accumulated_diff * 0.05
        self.force_smoother_memory.append(average_force - self.smoothed_force)
        self.accumulated_diff = np.sum(np.array(self.force_smoother_memory[-5:]), axis=0)
        # self.accumulated_diff += average_force - self.smoothed_force
        self.smoothed_torque = (average_torque - self.smoothed_torque) * 0.05 + self.smoothed_torque + self.accumulated_torque_diff * 0.05
        self.torque_smoother_memory.append(average_torque - self.smoothed_torque)
        self.accumulated_torque_diff = np.sum(np.array(self.torque_smoother_memory[-3:]), axis=0)

        force_vec = np.zeros((2, 3))
        force_vec[0, :] = [0.5, 0.5, 0.5]
        force_vec[1, :] = force_vec[0, :] + self.smoothed_force * 0.1
        self.force_line.from_numpy(force_vec)

        # Convert the force and torque into FT sensor frame according to the real-world FT sensor
        current_quat = self.global_rot[self.outer_progress - 1, :]
        current_cutter_rot = Rotation.from_quat(current_quat)
        rot_FT2world = self.rot_FT2cutter * current_cutter_rot.inv()
        rot_mat_FT2world = rot_FT2world.as_matrix()

        self.smoothed_force = np.squeeze(rot_mat_FT2world @ np.expand_dims(self.smoothed_force, axis = 1))
        self.smoothed_torque = np.squeeze(rot_mat_FT2world @ np.expand_dims(self.smoothed_torque, axis = 1))

        # record the smoothed force
        # self.smoothed_force_recording[0].append(self.smoothed_force[0])
        # self.smoothed_force_recording[1].append(self.smoothed_force[1])
        # self.smoothed_force_recording[2].append(self.smoothed_force[2])
        self.smoothed_force_recording.append(self.smoothed_force)
        self.smoothed_torque_recording.append(self.smoothed_torque)
        self.force_recording.append(average_force)
        self.torque_recording.append(average_torque)

        action_scale = 0.005
        delta_pos = action[:3] * action_scale
        self.residual_pos += delta_pos
        self.residual_pos = np.clip(self.residual_pos, -0.03, 0.03)

        self.global_pos[self.outer_progress, :] += self.residual_pos
        # self.global_pos[self.outer_progress:, :] += delta_pos

        # current_rot should be renamed to target_rot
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

        

        
        # load current and previous knife state to taichi field array
        two_pos = self.global_pos[self.outer_progress - 1:self.outer_progress + 1, :]
        two_rot = self.global_rot[self.outer_progress - 1:self.outer_progress + 1, :]
        rot = Rotation.from_quat(two_rot)
        two_rot = rot.as_matrix()
        self.load_cutter_trajectory(two_pos, two_rot)
        self.move_cutter(two_pos, two_rot)
        
        
        # random noise on current eef pose
        eef_pos_noise = np.random.normal(0.0, 0.01, size = (3))
        eef_rot_noise = np.random.normal(0.0, 0.1, size = (4))
        self.obs_buf[:3] = self.global_pos[self.outer_progress, :] + eef_pos_noise
        self.obs_buf[3:7] = self.global_rot[self.outer_progress, :] + eef_rot_noise

        # future plan (self.outer_progress is the current target):
        self.obs_buf[7:10] = self.global_pos[self.outer_progress + 1, :]
        self.obs_buf[10:14] = self.global_rot[self.outer_progress + 1, :]
        # TODO: Normalize force and torque
        # self.obs_buf[14:17] = self.smoothed_force * 0.1
        # self.obs_buf[17:20] = self.smoothed_torque * 10.0 # might need to multiply 100.0
        # discretize
        if self.without_force_obs:
            self.obs_buf[14:17] = self.residual_pos * 30.0
            self.obs_buf[17:20] = self.residual_rot * 3.0
        else:
            self.obs_buf[14:16] = np.clip((self.smoothed_force[:2] * 4 // 1.0) * 0.1, a_min=-1.0, a_max=1.0)
            self.obs_buf[16] = np.clip((self.smoothed_force[2] * 10 // 1.0) * 0.1, a_min=-1.0, a_max=1.0)
            self.obs_buf[17:20] = 0.0 # (self.smoothed_torque * 1000.0 // 1.0) * 0.1 # might need to multiply 100.0

            # self.obs_buf[14:17] = self.bone1_pos
            # self.obs_buf[17:20] = self.bone2_pos
            self.obs_buf[20:23] = self.residual_pos * 30.0
            self.obs_buf[23:26] = self.residual_rot * 3.0
        # self.obs_buf[14:17] = self.obs_buf[17:20]
        # self.obs_buf[17:20] = self.obs_buf[20:23]
        # self.obs_buf[20:23] = self.obs_buf[23:26]
        # self.obs_buf[23:26] = self.obs_buf[26:29]
        # self.obs_buf[26:29] = self.smoothed_force * 0.1

        # action_penalty = np.sum((action ** 2) * 0.02)
        action_penalty = np.sum((self.residual_pos * 10.0) ** 2) + np.sum((self.residual_rot * 1.0) ** 2)
        if bone_cut:
            self.consecutive_bone_cut_count += 1
            self.bone_cut_count += 1
        else:
            self.consecutive_bone_cut_count = 0
        if self.consecutive_bone_cut_count >= 2:
            self.avoid_bone = False
        success = self.outer_progress >= self.trajectory_length - 5.0 and self.avoid_bone
        # print("ap: ", action_penalty, " pr: ", progress_reward, " bone_cut: ", bone_cut)
        # reward = progress_reward - action_penalty + success * 500 - bone_cut * 100
        # difference between perfect and current trajectory
        # pos_diff = np.absolute(self.global_pos[self.outer_progress, :] - self.best_trajectory_pos[self.outer_progress, :])
        # rot_diff = Rotation.from_quat(self.global_rot[self.outer_progress, :]) * Rotation.from_quat(self.best_trajectory_rot[self.outer_progress, :]).inv()
        # rot_diff = rot_diff.as_rotvec()
        # pos_diff_penalty = np.linalg.norm(pos_diff)
        # rot_diff_penalty = np.linalg.norm(rot_diff)
        force_penalty = np.clip(np.sum(np.absolute(self.smoothed_force)) * 0.03, 0, 0.5)
        reward = 0.4 - action_penalty - bone_cut * 0.6 # - (pos_diff_penalty + rot_diff_penalty)  + success * 500 - force_penalty
        # print(self.outer_progress, "reward: ", reward, " action penalty: ", action_penalty, " bone cut: ", bone_cut, " force penalty: ", force_penalty)
        self.outer_progress += 1

        # early stop 1 step, because observation need 1 step's future global pose
        # if self.outer_progress >= self.trajectory_length - 1 or bone_cut:
        if self.outer_progress >= self.trajectory_length - 2:
            self.terminated = True
        elif success:
            self.terminated = True
        elif self.bone_cut_count >= 35: # early stop to prevent unstable simulation
            self.terminated = True
        # elif self.consecutive_bone_cut_count >= 5:
        #     self.terminated = True
        else:
            self.terminated = False

        # Draw force plot before resetting
        # print(self.obs_buf[14:17])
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
        #     plt.title("FT sensor y axis")
        #     plt.savefig("./media/ft_sensor_force_y.png")
        #     plt.show()
        #     plt.close()

        truncated = False
        # info = {"is_success":success}
        info = {"bone_cut_count":self.bone_cut_count,
                "is_success":success}

        if self.render_mode == "human": 
            self.render()
        


        # print(f"\033[93m{self.outer_progress}\033[0m")
        return self.obs_buf, reward, self.terminated, truncated, info
    
    def reset(self, seed = None, option = None):

        
        # predict_dir = './data/predicted_trajectory'
        # k_matrix = pickle.load(open(os.path.join(predict_dir, f"koopman_matrix.p"), "rb"))
        # koopman_operator = Koopman(k_matrix)
        # self.init()

        # residual position and orientation
        self.residual_pos = np.zeros(3)
        self.residual_rot = np.zeros(3)

        # Generate env config (initial position, bone position, key point)
        # trajectory_pos, trajectory_rot, pos1, pos2, key_points = generate_env_config(300)
        # TODO: might need to change the height of the cores to be lower to match real world
        # also need to change the height of the deformable cubes
        # previous np.array([0.27, 0.2, 0.25]), np.array([0.12, 0.4, 0.25])
        # pos1, pos2 = np.array([0.27, 0.2, 0.2]), np.array([0.12, 0.4, 0.2])
        # rand_shift = (np.random.rand() - 0.5) * 0.08 # previously 0.1
        # pos1[1] += rand_shift
        # pos2[1] += rand_shift
        waypoints_full, pos1, pos2, left_key_point = self.randomize_env_config()
        # Modify the nominal trajectory according to the real world adjustment
        # Match with real_world.chicken_model
        waypoints_full[:, 1] = waypoints_full[:, 1] + 0.01
        waypoints_full[2:, 1] = waypoints_full[2:, 1] + 0.005
        waypoints_full[3:, 1] = waypoints_full[3:, 1] + 0.005
        self.set_ABC_point_pos(left_key_point)
        rand_shift = (np.random.rand(3) - 0.5)
        rand_shift[1:3] = rand_shift[1:3] * 0.06
        rand_shift[0] = (rand_shift[0] + 0.5) * 0.03
        # to correct nominal trajectory (because nominal trajectory is not cutting exactly through BC points):
        # previously -0.06, if not modifying the nominal trajectory according to the real world adjustment
        pos1[1] += -0.0
        pos2[1] += -0.0
        pos1 = pos1 + rand_shift
        pos2 = pos2 + rand_shift
        # waypoints = np.zeros((3, 6))
        # waypoints[0, :3] = [0.5, 0.35, 0.5]
        # # When bone pos doesn't have randomization, when waypoints[1, 1] is 0.27, 0.28 the task can success
        # waypoints[1, :] = [0.25, 0.28, 0.35, 0, -np.pi / 2, np.pi / 8]
        # waypoints[2, :] = [0.22, 0.35, 0.04, 0, -np.pi / 2, 0]
        waypoints = waypoints_full[1:4, :]
        # waypoints[0, :] = waypoints[1, :]
        # waypoints[0, 0] += 0.05
        # print(waypoints)
        waypoints[:, :3] = waypoints[:, :3] * self.scale + self.offset
        trajectory_pos, trajectory_rot = self._waypoints2trajectory(waypoints, [self.trajectory_length1, self.trajectory_length2])

        # perfect nominal trajectory
        # best_waypoints = np.zeros((3, 6))
        # best_waypoints[:, :] = waypoints[:, :]
        # best_waypoints[1, 1] += rand_shift
        # self.best_trajectory_pos, self.best_trajectory_rot_matrix = self._waypoints2trajectory(best_waypoints, [50, 300])
        # best_rot = Rotation.from_matrix(self.best_trajectory_rot_matrix)
        # self.best_trajectory_rot = best_rot.as_quat()


        rot = Rotation.from_matrix(trajectory_rot)
        trajectory_quat = rot.as_quat()
        

        # calculate knife center trajectory
        z_dir_vec = np.array([[0.], [0.], [0.2]])
        z_dir_vec_in_world = trajectory_rot @ z_dir_vec

        trajectory_pos = trajectory_pos + z_dir_vec_in_world.squeeze()

        self.reset_bone_pos(pos1, pos2, 0.1)
        self.load_global_trajectory(trajectory_pos, trajectory_quat)

        self.init()

        # load current and previous knife state to taichi field array

        two_pos = np.concatenate([self.global_pos[0:1, :],
            self.global_pos[0:1, :]], axis = 0)
        two_rot = np.concatenate([trajectory_rot[0:1, :, :],
            trajectory_rot[0:1, :, :]], axis = 0)
        self.load_cutter_trajectory(two_pos, two_rot)
        self.outer_progress += 1
        self.move_cutter(two_pos, two_rot)

        # record the calculated global position and rotation
        # self.global_pos = trajectory_pos[:, :3]
        # self.global_rot = predicted_obs[:, 3:7]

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

        self.avoid_bone = True
        self.consecutive_bone_cut_count = 0
        self.bone_cut_count = 0

        # Convert force to knife frame (according to the real-world FT sensor frame)
        self.rot_FT2cutter = Rotation.from_euler('ZYX', [np.pi, 0, -np.pi / 2])

        # pos, rot, force, torque, 
        eef_pos_noise = np.random.normal(0.0, 0.01, size = (3))
        eef_rot_noise = np.random.normal(0.0, 0.1, size = (4))
        self.obs_buf[:3] = trajectory_pos[0, :] + eef_pos_noise
        self.obs_buf[3:7] = trajectory_quat[0, 3:7] + eef_rot_noise
        self.obs_buf[7:10] = trajectory_pos[1, :]
        self.obs_buf[10:14] = trajectory_quat[1, 3:7]
        # self.obs_buf[14:20] = 0
        # self.obs_buf[14:17] = self.bone1_pos
        # self.obs_buf[17:20] = self.bone2_pos
        self.obs_buf[14:20] = 0
        # residual action
        if not self.without_force_obs:
            self.obs_buf[20:26] = 0

        self.terminated = False
        info = {"info":None}

        if self.render_mode == "human":
            self.render()
        
        return self.obs_buf, info
    
    def randomize_env_config(self):
        wingpoint = generate_wing_point()
        print("wingpoint: ", wingpoint)
        left_key_points = cal_left_keypoint(wingpoint)
        waypoints = cal_waypoint(left_key_points)

        # TODO: Draw ABC points
        pointA = left_key_points[:3]
        pointB = left_key_points[3:6]
        pointC = left_key_points[6:9]

        self.scale = 5.0
        pointA = pointA * self.scale
        pointB = pointB * self.scale
        pointC = pointC * self.scale

        # key_points = left_key_points.copy()
        # key_points = np.concatenate((key_points, wingpoint), axis=0)

        midpoint = (pointB + pointC) / 2
        vec_BC = pointC - pointB
        vec_BA = pointA - pointB
        ABC_norm_vec = np.cross(vec_BA, vec_BC)
        bone_line_vec = np.cross(vec_BC, ABC_norm_vec)
        bone_line_vec = bone_line_vec / np.linalg.norm(bone_line_vec)

        pos1 = midpoint + bone_line_vec * 0.125
        pos2 = midpoint - bone_line_vec * 0.125

        self.offset = np.array([0.2, 0.09, 0.1])

        pos1 = pos1 + self.offset
        pos2 = pos2 + self.offset

        pointA = pointA + self.offset
        pointB = pointB + self.offset
        pointC = pointC + self.offset

        return waypoints, pos1, pos2, np.concatenate([pointA, pointB, pointC], axis=0)
    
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
    
    def rotate_matrix(self, R, ang_d):
        """
        Rotate R by ang_v*dt
        """
        # Decompose the angular velocity vector for clarity
        wx, wy, wz = ang_d

        # Form the skew-symmetric matrix 
        skew_v = np.array([
            [0, -wz, wy],
            [wz, 0, -wx],
            [-wy, wx, 0]
        ])

        # Calculate the rotation delta using the matrix exponential (Rodrigues' formula).
        R_delta = expm(skew_v)
        R_new = R @ R_delta

        return R_new
    
    def interpolate_pose_for_substeps(self, two_pos, two_rot):
        initial_pos = two_pos[0, :]
        initial_rot = two_rot[0, :, :]
        end_pos = two_pos[1, :]
        end_rot = two_rot[1, :, :]

        pos_list = []
        rot_list = []

        rot_new = self.cutter_trajectory_rot[1]
        rot_diff = initial_rot.transpose() @ end_rot
        angle = np.arccos((rot_diff[0, 0] + rot_diff[1, 1] + rot_diff[2, 2] - 1) / 2)

        # Calculate angular displacement
        if angle == 0:
            ang_d = np.array([0., 0., 0.])
        else:
            r = np.sqrt((rot_diff[2, 1] - rot_diff[1, 2])**2 + (rot_diff[0, 2] - rot_diff[2, 0])**2 + (rot_diff[1, 0] - rot_diff[0, 1])**2)
            x = (rot_diff[2, 1] - rot_diff[1, 2]) / r
            y = (rot_diff[0, 2] - rot_diff[2, 0]) / r
            z = (rot_diff[1, 0] - rot_diff[0, 1]) / r
            ang_d = np.array([x, y, z]) * angle

        for i in range(self.steps):
            pos_list.append(initial_pos + i / self.steps * (end_pos - initial_pos))
            rot_list.append(self.rotate_matrix(initial_rot, ang_d * i / self.steps))

        
        self.cutter_substep_trajectory_pos.from_numpy(np.array(pos_list))
        self.cutter_substep_trajectory_rot.from_numpy(np.array(rot_list))

    def move_cutter(self, two_pos, two_rot):
        self.interpolate_pose_for_substeps(two_pos, two_rot)
        self.update_cutter()


    
    
    
    @ti.kernel
    def substep(self, g_x: float, g_y: float, g_z: float):
        self.cutter_pos[None] = self.cutter_substep_trajectory_pos[self.sub_progress_buf[None]]
        self.cutter_rot[None] = self.cutter_substep_trajectory_rot[self.sub_progress_buf[None]]
        for i in range(8):
            self.cutter_vertices[i] = self.cutter_rot[None] @ self.cutter_vertices_in_cutter_frame[i] + self.cutter_pos[None]
        self.sub_progress_buf[None] += 1

        for I in ti.grouped(self.F_grid_m):
            self.F_grid_v[I] = ti.zero(self.F_grid_v[I])
            self.F_grid_m[I] = 0
        ti.loop_config(block_dim=self.n_grid)
        for p in self.F_x:
            if self.F_used[p] == 0:
                continue
            Xp = self.F_x[p] / self.dx
            base = int(Xp - 0.5)
            fx = Xp - base
            w = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1) ** 2, 0.5 * (fx - 0.5) ** 2]

            self.F_dg[p] = (ti.Matrix.identity(float, 3) + self.dt * self.F_C[p]) @ self.F_dg[p]  # deformation gradient update
            # Hardening coefficient: snow gets harder when compressed
            h = ti.exp(10 * (1.0 - self.F_Jp[p]))
            if self.F_materials[p] == self.JELLY:  # jelly, make it softer
                h = 0.1
            if self.F_materials[p] == self.BONE1 or self.F_materials[p] == self.BONE2:
                h = 0.8
            mu, la = self.mu_0 * h, self.lambda_0 * h
            # if self.F_materials[p] == self.BONE1:  # liquid
            #     mu = 0.0

            U, sig, V = ti.svd(self.F_dg[p])
            J = 1.0
            for d in ti.static(range(3)):
                new_sig = sig[d, d]
                # if self.F_materials[p] == self.BONE2:  # Snow
                #     new_sig = ti.min(ti.max(sig[d, d], 1 - 2.5e-2), 1 + 4.5e-3)  # Plasticity
                self.F_Jp[p] *= sig[d, d] / new_sig
                sig[d, d] = new_sig
                J *= new_sig
            # if self.F_materials[p] == self.BONE1:
            #     # Reset deformation gradient to avoid numerical instability
            #     new_F = ti.Matrix.identity(float, 3)
            #     new_F[0, 0] = J
            #     self.F_dg[p] = new_F
            # elif self.F_materials[p] == self.BONE2:
            #     # Reconstruct elastic deformation gradient after plasticity
            #     self.F_dg[p] = U @ sig @ V.transpose()
            stress = 2 * mu * (self.F_dg[p] - U @ V.transpose()) @ self.F_dg[p].transpose() + ti.Matrix.identity(
                float, 3
            ) * la * J * (J - 1)
            stress = (-self.dt * self.p_vol * 4) * stress / self.dx**2
            affine = stress + self.p_mass * self.F_C[p]

            particle_in_box, x_dist, y_dist, z_dist = self.is_particle_near_cutter(self.F_x[p])
            for offset in ti.static(ti.grouped(ti.ndrange(*self.neighbour))):
                dpos = (offset - fx) * self.dx
                weight = 1.0
                for i in ti.static(range(self.dim)):
                    weight *= w[offset[i]][i]
                grid_in_box, grid_x_dist, grid_y_dist, grid_z_dist = self.is_particle_near_cutter((base + offset) * self.dx)
                if (particle_in_box or grid_in_box) and (y_dist * grid_y_dist < 0):
                    pass
                else:
                    self.F_grid_v[base + offset] += weight * (self.p_mass * self.F_v[p] + affine @ dpos)
                    self.F_grid_m[base + offset] += weight * self.p_mass
        self.cutter_force[None] = [0., 0., 0.]
        self.cutter_torque[None] = [0., 0., 0.]
        for I in ti.grouped(self.F_grid_m):
            if self.F_grid_m[I] > 0:
                self.F_grid_v[I] /= self.F_grid_m[I]
            self.F_grid_v[I] += self.dt * ti.Vector([g_x, g_y, g_z])
            # is grid close to cutter
            grid_in_box, grid_x_dist, grid_y_dist, grid_z_dist = self.is_particle_near_cutter(I * self.dx)
            # cutter push grid
            if grid_in_box:
                x_norm = self.cutter_rot[None][:, 0]
                y_norm = self.cutter_rot[None][:, 0]
                z_norm = self.cutter_rot[None][:, 0]
                directed_dist = grid_y_dist * ti.math.normalize(y_norm)
                displace = x_norm * grid_x_dist + z_norm * grid_z_dist
                cutter_point_vel = self.cutter_vel[None] + ti.math.cross(self.cutter_ang_vel[None], displace)
                
                grid_rel_vel = self.F_grid_v[I] - cutter_point_vel
                pre_grid_v = ti.Vector([self.F_grid_v[I][0], self.F_grid_v[I][1], self.F_grid_v[I][2]])
                if self.cutter_size[None][0] / 2 - grid_x_dist < self.cutter_size[None][1] / 2:
                    blade_directed_unit_norm = ti.math.normalize(x_norm) + ti.math.normalize(grid_y_dist * y_norm)
                    if blade_directed_unit_norm.dot(grid_rel_vel) < 0:
                        collision_coe = 0.1 # 2.0
                        grid_rel_vel -=  collision_coe * grid_rel_vel.dot(ti.math.normalize(blade_directed_unit_norm)) * ti.math.normalize(blade_directed_unit_norm)
                #         # velocity change due to friction
                #         grid_rel_vel = 0.9 * grid_rel_vel
                        self.F_grid_v[I] = grid_rel_vel + cutter_point_vel
                elif directed_dist.dot(grid_rel_vel) < 0:
                    collision_coe = 1.7
                    grid_rel_vel -=  collision_coe * grid_rel_vel.dot(ti.math.normalize(directed_dist)) * ti.math.normalize(directed_dist)
                    # grid_rel_vel -= ti.math.normalize(grid_rel_vel) * (self.cutter_size[None][0] - abs(grid_x_dist)) * self.dt / self.F_grid_m[I]
                    # (self.cutter_size[None][0] - abs(grid_x_dist)) / self.cutter_size[None][0] is from 0.5 to 1, when grid get closer to cutter
                    # velocity change due to friction, TODO: friction doesn't seems very reasonable
                    grid_rel_vel = (1.0 - (self.cutter_size[None][1] / 2 - abs(grid_y_dist)) / self.cutter_size[None][1] / 2) * grid_rel_vel
                    self.F_grid_v[I] = grid_rel_vel + cutter_point_vel
                # self.F_grid_v[I] += ti.math.normalize(directed_dist) * 50.0 * (self.cutter_size[None][1] - abs(grid_y_dist))
                # self.F_grid_v[I] -= grid_vel_rel_norm_part
                # if ti.math.length(grid_rel_vel) > 10:
                #     print("How can rel vel become so big???????!!!!!", ti.math.length(cutter_point_vel))
                if ti.math.length(self.F_grid_v[I]) > 10:
                    # print("Danger!!!!!!!!!!!!! Large velocity: ", ti.math.length(self.F_grid_v[I]))
                    self.F_grid_v[I] = 5.0 * ti.math.normalize(self.F_grid_v[I]) # previously 10
                delta_grid_v = self.F_grid_v[I] - pre_grid_v
                self.cutter_force[None] += -delta_grid_v * self.F_grid_m[I] / self.dt / self.steps
                self.cutter_torque[None] += ti.math.cross(displace, -delta_grid_v * self.F_grid_m[I] / self.dt / self.steps)
                if ti.math.length(self.cutter_force[None]) > 100:
                    # print("Danger!!!!!!!!!!!!!!! Large force: ", ti.math.length(self.cutter_force[None]))
                    self.cutter_force[None] = 100 * ti.math.normalize(self.cutter_force[None])
                    self.cutter_torque[None] = 10 * ti.math.normalize(self.cutter_torque[None])
            
            cond = (I < self.bound) & (self.F_grid_v[I] < 0) | (I > self.n_grid - self.bound) & (self.F_grid_v[I] > 0)
            self.F_grid_v[I] = ti.select(cond, 0, self.F_grid_v[I])
            grid_pos = I * self.dx
            if grid_pos[1] < 0.03:
                self.F_grid_v[I] = 0
            if grid_pos[1] > 0.53:
                self.F_grid_v[I] = 0
        ti.loop_config(block_dim=self.n_grid)
        self.two_side_close_to_bone[0] = 0
        self.two_side_close_to_bone[1] = 0
        self.two_side_close_to_bone[2] = 0
        self.two_side_close_to_bone[3] = 0
        for p in self.F_x:
            if self.F_used[p] == 0:
                continue
            Xp = self.F_x[p] / self.dx
            base = int(Xp - 0.5)
            fx = Xp - base
            w = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1) ** 2, 0.5 * (fx - 0.5) ** 2]
            new_v = ti.zero(self.F_v[p])
            new_C = ti.zero(self.F_C[p])
            particle_in_box, _, y_dist, _ = self.is_particle_near_cutter(self.F_x[p])
            # determine whether the knife cuts into the bone
            particle_in_bigger_box, _, _, _ = self.is_particle_near_cutter(self.F_x[p])
            if self.F_materials[p] == self.BONE1:
                if y_dist < 0:
                    self.two_side_close_to_bone[0] = self.two_side_close_to_bone[0] + particle_in_bigger_box - self.two_side_close_to_bone[0] * particle_in_bigger_box
                else:
                    self.two_side_close_to_bone[1] = self.two_side_close_to_bone[1] + particle_in_bigger_box - self.two_side_close_to_bone[1] * particle_in_bigger_box
            if self.F_materials[p] == self.BONE2:
                if y_dist < 0:
                    self.two_side_close_to_bone[2] = self.two_side_close_to_bone[2] + particle_in_bigger_box - self.two_side_close_to_bone[2] * particle_in_bigger_box
                else:
                    self.two_side_close_to_bone[3] = self.two_side_close_to_bone[3] + particle_in_bigger_box - self.two_side_close_to_bone[3] * particle_in_bigger_box
            for offset in ti.static(ti.grouped(ti.ndrange(*self.neighbour))):
                dpos = (offset - fx) * self.dx
                weight = 1.0
                for i in ti.static(range(self.dim)):
                    weight *= w[offset[i]][i]
                grid_in_box, _, grid_y_dist, _ = self.is_particle_near_cutter((base + offset) * self.dx)
                if (particle_in_box or grid_in_box) and (y_dist * grid_y_dist < 0):
                    pass
                else:
                    g_v = self.F_grid_v[base + offset]
                    new_v += weight * g_v
                    new_C += 4 * weight * g_v.outer_product(dpos) / self.dx**2
            self.F_v[p] = new_v
            self.F_x[p] += self.dt * self.F_v[p]
            # Xp = self.F_x[p] / self.dx
            # base = int(Xp - 0.5)
            # if base[0] >= self.n_grid - 2:
            #     self.F_used[p] = 0
            # if base[1] >= self.n_grid - 2:
            #     self.F_used[p] = 0
            # if base[2] >= self.n_grid - 2:
            #     self.F_used[p] = 0
            self.F_C[p] = new_C


    @ti.func
    def is_particle_near_cutter(self, pt):
        center_to_pt = pt - self.cutter_pos[None]
        x_norm = self.cutter_rot[None][:, 0]
        y_norm = self.cutter_rot[None][:, 1]
        z_norm = self.cutter_rot[None][:, 2]

        x_dist = center_to_pt.dot(ti.math.normalize(x_norm))
        y_dist = center_to_pt.dot(ti.math.normalize(y_norm))
        z_dist = center_to_pt.dot(ti.math.normalize(z_norm))

        particle_in_box = (abs(x_dist) < self.cutter_size[None][0] / 2) * (abs(y_dist) < self.cutter_size[None][1] / 2) * (abs(z_dist) < self.cutter_size[None][2] / 2)

        return particle_in_box, x_dist, y_dist, z_dist
    
    @ti.func
    def is_particle_near_thicker_cutter(self, pt):
        center_to_pt = pt - self.cutter_pos[None]
        x_norm = self.cutter_rot[None][:, 0]
        y_norm = self.cutter_rot[None][:, 1]
        z_norm = self.cutter_rot[None][:, 2]

        x_dist = center_to_pt.dot(ti.math.normalize(x_norm))
        y_dist = center_to_pt.dot(ti.math.normalize(y_norm))
        z_dist = center_to_pt.dot(ti.math.normalize(z_norm))

        particle_in_box = (abs(x_dist) < self.cutter_size[None][0] / 2) * (abs(y_dist) < self.cutter_size[None][1]) * (abs(z_dist) < self.cutter_size[None][2] / 2)

        return particle_in_box, x_dist, y_dist, z_dist

        

    @ti.kernel
    def init_multi_material_cube(
        self,
        x_begin: float,
        y_begin: float,
        z_begin: float,
        x_size: float,
        y_size: float,
        z_size: float,
    ):
        for i in range(self.n_particles):
            self.F_x[i] = ti.Vector([ti.random() for i in range(self.dim)]) * ti.Vector([x_size, y_size, z_size]) + ti.Vector(
                [x_begin, y_begin, z_begin]
            )
            self.F_Jp[i] = 1
            self.F_dg[i] = ti.Matrix([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
            self.F_v[i] = ti.Vector([0.0, 0.0, 0.0])
            center1 = self.bone1_pos_taichi[None]
            dist_vec1 = self.F_x[i] - center1
            center2 = self.bone2_pos_taichi[None]
            dist_vec2 = self.F_x[i] - center2
            self.F_materials[i] = self.JELLY
            if dist_vec1.norm() < self.bone_size:
                self.F_materials[i] = self.BONE1
            if dist_vec2.norm() < self.bone_size:
                self.F_materials[i] = self.BONE2
            # if self.F_x[i][1] > y_begin + y_size / 5 and self.F_x[i][1] < y_begin + 2 * y_size / 5:
            #     self.F_materials[i] = self.BONE2
            # if self.F_x[i][1] > y_begin + 3 * y_size / 5 and self.F_x[i][1] < y_begin + 4 * y_size / 5:
            #     self.F_materials[i] = self.BONE1
            if i < self.n_particles // 15:
                while(dist_vec1.norm() > self.bone_size):
                    self.F_x[i] = ti.Vector([ti.random() for i in range(self.dim)]) * ti.Vector(
                        [self.bone_size * 2, self.bone_size * 2, self.bone_size * 2]) + center1 - ti.Vector(
                        [self.bone_size, self.bone_size, self.bone_size])
                    dist_vec1 = self.F_x[i] - center1
                self.F_materials[i] = self.BONE1
            if i >self.n_particles - self.n_particles // 15:
                while(dist_vec2.norm() > self.bone_size):
                    self.F_x[i] = ti.Vector([ti.random() for i in range(self.dim)]) * ti.Vector(
                        [self.bone_size * 2, self.bone_size * 2, self.bone_size * 2]) + center2 - ti.Vector(
                        [self.bone_size, self.bone_size, self.bone_size])
                    dist_vec2 = self.F_x[i] - center2
                self.F_materials[i] = self.BONE2
            self.F_used[i] = 1

    @ti.kernel
    def set_all_unused(self):
        for p in self.F_used:
            self.F_used[p] = 0
            # basically throw them away so they aren't rendered
            self.F_x[p] = ti.Vector([533799.0, 533799.0, 533799.0])
            self.F_Jp[p] = 1
            self.F_dg[p] = ti.Matrix([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
            self.F_C[p] = ti.Matrix([[0, 0, 0], [0, 0, 0], [0, 0, 0]])
            self.F_v[p] = ti.Vector([0.0, 0.0, 0.0])
    
    def init_vols(self):
        self.set_all_unused()
        self.init_multi_material_cube(0.05, 0.01, 0.05, 0.3, 0.55, 0.3) # xyz start pos, xyz size


    @ti.kernel
    def init_cutter(self, x_size:float, y_size:float, z_size:float):
        self.cutter_pos[None] = self.cutter_trajectory_pos[0]
        self.cutter_rot[None] = self.cutter_trajectory_rot[0]
        self.cutter_vel[None] = [0., 0., 0.]
        self.cutter_ang_vel[None] = [0., 0., 0.]
        self.cutter_size[None] = [x_size, y_size, z_size]
        
        self.cutter_vertices_in_cutter_frame[0] = [x_size / 2, y_size / 2, z_size / 2]
        self.cutter_vertices_in_cutter_frame[1] = [-x_size / 2, y_size / 2, z_size / 2]
        self.cutter_vertices_in_cutter_frame[2] = [x_size / 2, -y_size / 2, z_size / 2]
        self.cutter_vertices_in_cutter_frame[3] = [-x_size / 2, -y_size / 2, z_size / 2]
        self.cutter_vertices_in_cutter_frame[4] = [x_size / 2, y_size / 2, -z_size / 2]
        self.cutter_vertices_in_cutter_frame[5] = [-x_size / 2, y_size / 2, -z_size / 2]
        self.cutter_vertices_in_cutter_frame[6] = [x_size / 2, -y_size / 2, -z_size / 2]
        self.cutter_vertices_in_cutter_frame[7] = [-x_size / 2, -y_size / 2, -z_size / 2]

        self.cutter_size[None][1] = self.cutter_size[None][1] * 2

        self.progress_buf[None] = 0

        
        for i in self.cutter_vertices:
            self.cutter_vertices[i] = self.cutter_rot[None] @ self.cutter_vertices_in_cutter_frame[i] + self.cutter_pos[None]
            if i % 2 == 0:
                self.cutter_colors[i] = (0.8, 0.8, 0.8)
            else:
                self.cutter_colors[i] = (0.5, 0.5, 0.5)
    
    @ti.kernel
    def update_cutter(self): # next_pos:ti.types.vector(), next_rot:ti.types.matrix()
        # self.cutter_pos[None] += self.cutter_vel[None] * self.dt * self.steps
        # I = ti.Matrix.identity(float, 3)
        # theta = self.cutter_ang_vel[None].norm() * self.dt * self.steps
        # k = ti.math.normalize(self.cutter_ang_vel[None])
        # if ti.math.isnan(k[0]) or ti.math.isnan(k[1]) or ti.math.isnan(k[2]):
        #     k = [1.0, 0.0, 0.0]
        # K = ti.Matrix([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        # rot_diff = I + ti.sin(theta) * K + (1 - ti.cos(theta)) * K @ K
        # self.cutter_rot[None] = self.cutter_rot[None] @ rot_diff
        # for i in range(8):
        #     self.cutter_vertices[i] = self.cutter_rot[None] @ self.cutter_vertices_in_cutter_frame[i] + self.cutter_pos[None]

        self.cutter_pos[None] = self.cutter_trajectory_pos[0]
        self.cutter_rot[None] = self.cutter_trajectory_rot[0]

        self.sub_progress_buf[None] = 0

        # rot_prev = ti.Matrix.identity(float, 3)
        if self.progress_buf[None] == 0:
            self.cutter_vel[None] = [0., 0., 0.]
        else:
            self.cutter_vel[None] = (self.cutter_trajectory_pos[1] - self.cutter_trajectory_pos[0]) / (self.dt * self.steps)
        
        rot_prev = self.cutter_trajectory_rot[0]
        rot_new = self.cutter_trajectory_rot[1]
        rot_diff = rot_prev.transpose() @ rot_new
        angle = ti.math.acos((rot_diff[0, 0] + rot_diff[1, 1] + rot_diff[2, 2] - 1) / 2)

        if angle == 0:
            self.cutter_ang_vel[None] = [0., 0., 0.]
        else:
            r = ti.sqrt((rot_diff[2, 1] - rot_diff[1, 2])**2 + (rot_diff[0, 2] - rot_diff[2, 0])**2 + (rot_diff[1, 0] - rot_diff[0, 1])**2)
            x = (rot_diff[2, 1] - rot_diff[1, 2]) / r
            y = (rot_diff[0, 2] - rot_diff[2, 0]) / r
            z = (rot_diff[1, 0] - rot_diff[0, 1]) / r
            self.cutter_ang_vel[None] = [x, y, z]
            self.cutter_ang_vel[None] = self.cutter_ang_vel[None] * angle / (self.dt * self.steps)

        

        for i in range(8):
            self.cutter_vertices[i] = self.cutter_rot[None] @ self.cutter_vertices_in_cutter_frame[i] + self.cutter_pos[None]

        self.progress_buf[None] += 1

        if self.progress_buf[None] == self.trajectory_length:
            self.cutter_vel[None] = [0., 0., 0.]
            self.cutter_ang_vel[None] = [0., 0., 0.]
            self.progress_buf[None] -= 1


    
    
    @ti.kernel
    def set_color_by_material(self, mat_color: ti.types.ndarray()):
        for i in range(self.n_particles):
            mat = self.F_materials[i]
            self.F_colors[i] = ti.Vector([mat_color[mat, 0], mat_color[mat, 1], mat_color[mat, 2], 1.0])
    
    def init(self):
        self.init_vols()
        self.init_cutter(0.05, 0.015, 0.4)
        self.outer_progress = 0

    def reset_bone_pos(self, bone1_pos, bone2_pos, bone_size = 0.1): 
        self.bone1_pos = bone1_pos
        self.bone2_pos = bone2_pos
        self.bone_size = bone_size
        self.bone1_pos_taichi.from_numpy(self.bone1_pos)
        self.bone2_pos_taichi.from_numpy(self.bone2_pos)
        self.init()

    def set_ABC_point_pos(self, ABC_point):
        self.pointABC[0] = ABC_point[:3]
        self.pointABC[1] = ABC_point[3:6]
        self.pointABC[2] = ABC_point[6:9]

        self.ABC_colors[0] = [1.0, 1.0, 0.]
        self.ABC_colors[1] = [0., 0., 1.0]
        self.ABC_colors[2] = [0., 1.0, 0.]

    def load_cutter_trajectory(self, trajectory_pos, trajectory_rot):
        self.cutter_trajectory_pos.from_numpy(trajectory_pos)
        self.cutter_trajectory_rot.from_numpy(trajectory_rot)

    def load_global_trajectory(self, global_pos, global_rot):
        self.global_pos = global_pos
        self.global_rot = global_rot
    
    def render(self):
        # Initialize window if not initialized:
        if self.window == None:
            # print("Loading presets...this might take a minute")
            self.particles_radius = 0.001
            # self.material_colors = [(0.1, 0.6, 0.9), (0.93, 0.33, 0.23), (1.0, 1.0, 1.0)]
            self.material_colors = [(1.0, 1.0, 1.0), (0.93, 0.33, 0.23), (1.0, 1.0, 1.0)]

            res = (1080, 720)
            self.window = ti.ui.Window("Real MPM 3D", res, vsync=True)

            self.canvas = self.window.get_canvas()
            # self.canvas.set_background_color((1, 1, 1))
            self.gui = self.window.get_gui()
            self.scene = self.window.get_scene()
            self.camera = ti.ui.Camera()
            self.camera.position(1.95, 0.5, 1.0)
            self.camera.lookat(0.5, 0.5, 0.3)
            self.camera.up(0, 0, 1)
            self.camera.fov(55)

        self.camera.track_user_inputs(self.window, movement_speed=0.03, hold_key=ti.ui.RMB)
        self.scene.set_camera(self.camera)

        self.scene.ambient_light((0.2, 0.2, 0.2))

        with self.gui.sub_window("Bone cut", 0.05, 0.3, 0.2, 0.1) as w:
            w.text(f"Bone cut: {self.if_bone_cut}")
            w.text(f"Avoid Bone: {self.avoid_bone}")
            w.text(f"Bone cut count: {self.bone_cut_count}")
            w.text(f"Bone pos: {self.bone1_pos[0]}, {self.bone1_pos[1]}, {self.bone1_pos[2]}; {self.bone2_pos[0]}, {self.bone2_pos[1]}, {self.bone2_pos[2]}")

        self.set_color_by_material(np.array(self.material_colors, dtype=np.float32))
        colors_used = self.F_colors
        self.scene.particles(self.pointABC, per_vertex_color = self.ABC_colors, radius = 0.005)
        self.scene.particles(self.F_x, per_vertex_color=colors_used, radius=self.particles_radius)
        self.scene.lines(self.force_line, color = (0.28, 0.68, 0.99), width = 5.0)
        self.scene.mesh(self.cutter_vertices, self.cutter_v_indices, per_vertex_color = self.cutter_colors)

        self.scene.point_light(pos=(0.5, 0.5, 1.5), color=(0.5, 0.5, 0.5))
        self.scene.point_light(pos=(1.5, 0.5, 1.5), color=(0.5, 0.5, 0.5))

        self.canvas.scene(self.scene)

        self.window.show()
    
    # def run_sim(self):
    #     print("Loading presets...this might take a minute")

    #     self.paused = False

    #     self.particles_radius = 0.01

    #     self.material_colors = [(0.1, 0.6, 0.9), (0.93, 0.33, 0.23), (1.0, 1.0, 1.0)]

    #     self.init()

    #     res = (1080, 720)
    #     self.window = ti.ui.Window("Real MPM 3D", res, vsync=True)

    #     self.canvas = self.window.get_canvas()
    #     # self.canvas.set_background_color((1, 1, 1))
    #     self.gui = self.window.get_gui()
    #     self.scene = self.window.get_scene()
    #     self.camera = ti.ui.Camera()
    #     self.camera.position(1.95, 0.5, 1.0)
    #     self.camera.lookat(0.5, 0.5, 0.3)
    #     self.camera.up(0, 0, 1)
    #     self.camera.fov(55)

    #     frame_id = 0

    #     # force_recording = []
    #     while self.window.running:
    #         # print("heyyy ",frame_id)
    #         frame_id += 1
    #         frame_id = frame_id % 2

    #         if not self.paused:
    #             # self.cut_control += 1
    #             # self.cut_control = self.cut_control % 500
    #             # if self.cut_control < 250:
    #             #     self.cutter_vel[None][1] = -0.4
    #             #     # self.cutter_ang_vel[None][1] = -2
    #             # else:
    #             #     self.cutter_vel[None][1] = 0.4
    #                 # self.cutter_ang_vel[None][1] = 2
    #             if self.outer_progress + 1 > self.global_pos.shape[0]:
    #                 self.outer_progress -= 1
    #             if self.outer_progress:
    #                 two_pos = self.global_pos[self.outer_progress - 1:self.outer_progress + 1, :]
    #                 two_rot = self.global_rot[self.outer_progress - 1:self.outer_progress + 1, :, :]
    #                 self.load_cutter_trajectory(two_pos, two_rot)
    #             else:
    #                 two_pos = np.concatenate([np.array([[0, 0, 0]]),
    #                     self.global_pos[self.outer_progress:self.outer_progress + 1, :]], axis = 0)
    #                 two_rot = np.concatenate([np.array([[[1, 0, 0],
    #                                                      [0, 1, 0],
    #                                                      [0, 0, 1]]]),
    #                     self.global_rot[self.outer_progress:self.outer_progress + 1, :, :]], axis = 0)
    #                 self.load_cutter_trajectory(two_pos, two_rot)
    #             self.update_cutter()
    #             self.outer_progress += 1


    #         if not self.paused:
    #             for _ in range(self.steps):
    #                 self.substep(*self.GRAVITY)

    #         self.render()



if __name__ == "__main__":
    ti.init(arch=ti.gpu)

    # trajectory_pos = np.zeros((300, 3))
    # trajectory_pos[:, 1] = 0.15
    # trajectory_pos[:, 2] = 0.2
    # trajectory_pos[:, 0] = np.linspace(0.25, 0, 300)

    # rot = np.identity(3)
    # trajectory_rot = np.tile(rot, (300, 1, 1))

    log_dir = "./logs"
    new_logger = configure(log_dir, ["stdout", "log", "csv"])
    mpm_simulator = ChickenModel(render_mode=None) # render_mode="human" or None
    # check_env(mpm_simulator)
    mpm_simulator.reset()
    mpm_simulator.render()
    while mpm_simulator.window.running:
        obs, reward, terminated, truncated, info = mpm_simulator.step(np.array([0, 0, 0, 0, 0, 0]))
        mpm_simulator.render()
        if terminated:
            mpm_simulator.reset()

    # model = PPO("MlpPolicy", mpm_simulator, verbose=1, device = 'cuda')
    # model.set_logger(new_logger)
    # model.learn(total_timesteps=60000, log_interval=1)
    # model.save(f"./logs/deboning")

    # model = PPO.load("./logs/deboning", env=mpm_simulator)
    # obs, _ = mpm_simulator.reset()
    # mpm_simulator.render()
    # while mpm_simulator.window.running:
    #     action, _states = model.predict(obs, deterministic=True)
    #     obs, reward, terminated, truncated, info = mpm_simulator.step(action)
    #     mpm_simulator.render()
    #     if terminated:
    #         mpm_simulator.reset()