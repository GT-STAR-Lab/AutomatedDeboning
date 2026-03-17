import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation
from scipy.spatial.transform import Slerp
import os
import pickle

import taichi as ti

from mpm3d.mpm3d_v10_multi_material import MPM3D

def generate_wing_point():
    """
    Wingpoint data's distribution looks like a circle at x-y, x-z, y-z cross section, hence we assume the distribution is like
    a sphere. Its center is around [0.0175, 0.0575, -0.0025], with a radius of 0.0175
    """

    wingpoint = np.random.rand(3) * 0.035
    wingpoint += np.array([0., 0.04, -0.02])

    center = np.array([0.0175, 0.0575, -0.0025])

    while np.linalg.norm(wingpoint - center) > 0.0175:
        wingpoint = np.random.rand(3) * 0.035
        wingpoint += np.array([0., 0.04, -0.02])
    
    return wingpoint

def cal_left_keypoint(wingpoint):
    x4, y4, z4 = wingpoint[0], wingpoint[1], wingpoint[2]

    X = np.array([1, x4*1000, y4*1000, z4*1000])
    A = np.array([
        [1.7530  ,  0.5013  ,  0.1009  ,  0.0381],
        [-13.3609,   -0.0796,    0.6196,   -0.1103],
        [ 12.8831,    0.1059,    0.0389,    0.6960],
        [  1.5249,    0.7565,   -0.0286,   -0.0575],
        [ -1.5921,    0.0666,    0.7212,   -0.2220],
        [  7.0465,    0.1130,    0.1111,    0.6145],
        [-11.4499,    0.6416,   -0.0078,   -0.0179],
        [ -7.4082,    0.2658,    0.6247,   -0.1655],
        [  8.4500,    0.1834,    0.0981,    0.7000],
        ])
    Y = np.dot(A, X.T)
    Y = Y/1000
    
    return Y

def cal_waypoint(left_keypoint):
    left_A = left_keypoint[:3]
    left_B = left_keypoint[3:6]
    left_C = left_keypoint[6:9]

    # userInput_L = np.array([[0.0, 0.025, -0.005, 0, 0, -0.78, 2.0],
    #                         [-0.005, 0.0165, -0.025, 0, 0, 0, 2.0],
    #                         [0.0, -0.02, -0.001, 0.0, 0.0, 0.0, 3.000],
    #                         [0.015, 0.038, -0.045, 0.0, 0.7, 3.85, 4.0],
    #                         [0.037, 0.015, -0.1, 0.0, 1.7, 2.45, 4.0],
    #                         [0.043, 0.032, -0.18, 0.0, 1.2, 2.8, 4.0],
    #                         [0.038, 0.080, -0.05, 0.0, 0.5, 3.1, 4.000]]) # previous nominal trajectory
    userInput_L = np.array([[0.005, -0.005, -0.005, 0.0, 0.0, 0.0, 1.000],
                            [0.0000, 0.0080, -0.0010, 0.0000, 0.0000, 0.0000, 3.0000],
                            [0.0050, 0.0080, 0.0000, 0.0000, 0.9620, 0.0000, 3.0000],
                            [-0.0189, 0.0208, -0.0569, 0.0, 0.8574, -2.6805, 4.0000],
                            [-0.0522, 0.024, -0.1038, 0.209, 0.733, -2.90, 4.0000],
                            [-0.0822, 0.024, -0.1338, 0.209, 0.35, -2.90, 4.0000]]) # new nominal trajectory
    numposes = userInput_L.shape[0]
    # 1. Key frame AB.
    unitX = (left_B - left_A) / \
        np.linalg.norm(left_B-left_A)  # normalizing
    unitTemp = (left_C - left_A) / \
        np.linalg.norm(left_C-left_A)
    #Modified
    unitZ = np.cross(unitX, unitTemp)/np.linalg.norm(np.cross(unitX,unitTemp))
    unitY = np.cross(unitZ, unitX)/np.linalg.norm(np.cross(unitZ,unitX))
    R = np.transpose(np.array([unitX, unitY, unitZ]))

    scaler = np.transpose(np.expand_dims([0, 0, 0, 1], axis=1))
    matTemp = np.concatenate(
        (R, np.expand_dims(left_A, axis=1)), axis=1)
    AR_T_AB = np.concatenate(
        (matTemp, scaler), axis=0)  # [R, leftA; 0 0 0 1]
    # print(AR_T_AB)

    # 2. Key frame BC.
    unitX = (left_C - left_B)/np.linalg.norm(left_C-left_B)
    unitTemp = (left_A - left_B)/np.linalg.norm(left_A-left_B)
    unitZ = np.cross(unitX,unitTemp)/np.linalg.norm(np.cross(unitX,unitTemp))
    unitY = np.cross(unitZ,unitX)/np.linalg.norm(np.cross(unitZ,unitX))
    R = np.transpose(np.array([unitX, unitY, unitZ]))

    scaler = np.transpose(np.expand_dims([0, 0, 0, 1], axis=1))
    matTemp = np.concatenate(
        (R, np.expand_dims(left_B, axis=1)), axis=1)
    AR_T_BC = np.concatenate(
        (matTemp, scaler), axis=0)  # [R, leftB; 0 0 0 1]
    # print(AR_T_BC)

    # 3. Key frame insert BC
    insertBCPose = np.array(
        [-0.0068868, 0.0085205, -0.045, 0.2278901, 0.0585092, -0.0247237])
    offset_insBC = insertBCPose[0:3]
    dThetaX = insertBCPose[3]
    dThetaY = insertBCPose[4]
    dThetaZ = insertBCPose[5]
    RX = np.array([[1, 0, 0],
                    [0, np.cos(dThetaX), -np.sin(dThetaX)],
                    [0, np.sin(dThetaX), np.cos(dThetaX)]])
    RY = np.array([[np.cos(dThetaY), 0, np.sin(dThetaY)],
                    [0, 1, 0],
                    [-np.sin(dThetaY), 0, np.cos(dThetaY)]])
    RZ = np.array([[np.cos(dThetaZ), -np.sin(dThetaZ), 0],
                    [np.sin(dThetaZ), np.cos(dThetaZ), 0],
                    [0, 0, 1]])
    R = np.linalg.multi_dot([RZ, RY, RX])

    scaler = np.transpose(np.expand_dims([0, 0, 0, 1], axis=1))
    matTemp = np.concatenate(
        (R, np.expand_dims(offset_insBC, axis=1)), axis=1)
    BC_T_insertBC = np.concatenate(
        (matTemp, scaler), axis=0)  # [R, leftB; 0 0 0 1]
    AR_T_insertBC = np.dot(AR_T_BC, BC_T_insertBC)
    # print ("\nAR_T_insertBC: ")
    # print (AR_T_insertBC)

    # 6. Key frame insertAB.
    # insertABPose = np.array([-0.012, 0.016, 0, 0.2, 0, -self.pi/3]) # w.r.t. BC frame!
    insertABPose = np.array([-0.002, 0.016, 0, 0.2, 0, -np.pi/2.5]) # w.r.t. BC frame!
    offset_insAB = insertABPose[0:3]
    dThetaX = insertABPose[3]
    dThetaY = insertABPose[4]
    dThetaZ = insertABPose[5]
    RX = np.array([[1, 0, 0],
                [0, np.cos(dThetaX), -np.sin(dThetaX)],
                [0, np.sin(dThetaX), np.cos(dThetaX)]])
    RY = np.array([[np.cos(dThetaY), 0, np.sin(dThetaY)],
                [0, 1, 0],
                [-np.sin(dThetaY), 0, np.cos(dThetaY)]])
    RZ = np.array([[np.cos(dThetaZ), -np.sin(dThetaZ), 0],
                [np.sin(dThetaZ), np.cos(dThetaZ), 0], 
                [0, 0, 1]])
    R = np.linalg.multi_dot([RZ, RY, RX])
    scaler = np.transpose(np.expand_dims([0, 0, 0, 1], axis=1))
    matTemp = np.concatenate(
        (R, np.expand_dims(offset_insAB, axis=1)), axis=1)
    BC_T_insertAB = np.concatenate((matTemp, scaler), axis=0)  
    AR_T_insertAB = np.dot(AR_T_BC, BC_T_insertAB)

    # 7. Key frame offsetAB.
    percentAB = 0.0 # 0 to 1.0 % modified
    percentBC = 0.75 # 0 to 1.0 % modified
    newA = left_A +percentAB*(left_B - left_A) # modified
    newB = left_B + percentBC*(left_C - left_B) # modified
    unitX = (newB - newA)/np.linalg.norm(newB-newA,2) #modified
    unitTemp = (left_C - newA)/np.linalg.norm(left_C-newA,2) # modified
    unitZ = np.cross(unitX,unitTemp)/np.linalg.norm(np.cross(unitX,unitTemp))
    unitY = np.cross(unitZ,unitX)/np.linalg.norm(np.cross(unitZ,unitX))
    # Matlab
    # R = [unitX unitY unitZ]
    # AR_T_offsetAB = [R newA; 0 0 0 1] # modified
    R = np.transpose(np.array([unitX, unitY, unitZ]))
    scaler = np.transpose(np.expand_dims([0, 0, 0, 1], axis=1))
    matTemp = np.concatenate(
        (R, np.expand_dims(newA, axis=1)), axis=1)
    AR_T_offsetAB = np.concatenate(
        (matTemp, scaler), axis=0)  

    # 8. Key frame insertAB_fixed.
    insertABPose = np.array([left_A[0], left_A[1], left_A[2], 0, 0, 2.2]) #1.92
    offset_insAB = insertABPose[0:3]
    dThetaX = insertABPose[3]
    dThetaY = insertABPose[4]
    dThetaZ = insertABPose[5]
    RX = np.array([[1, 0, 0],
                [0, np.cos(dThetaX), -np.sin(dThetaX)],
                [0, np.sin(dThetaX), np.cos(dThetaX)]])
    RY = np.array([[np.cos(dThetaY), 0, np.sin(dThetaY)],
                [0, 1, 0],
                [-np.sin(dThetaY), 0, np.cos(dThetaY)]])
    RZ = np.array([[np.cos(dThetaZ), -np.sin(dThetaZ), 0],
                [np.sin(dThetaZ), np.cos(dThetaZ), 0], 
                [0, 0, 1]])
    R = np.linalg.multi_dot([RZ, RY, RX])
    scaler = np.transpose(np.expand_dims([0, 0, 0, 1], axis=1))
    matTemp = np.concatenate(
        (R, np.expand_dims(offset_insAB, axis=1)), axis=1)
    AR_T_insertAB_fixed = np.concatenate((matTemp, scaler), axis=0)  
    # AR_T_insertAB = np.dot(AR_T_BC, BC_T_insertAB)



    # 4. Load user knife paht input & form pose array taht is sent to UR3
    left_waypoints = []
    for i in range(numposes):
        offset = userInput_L[i, 0:3]
        dThetaX = userInput_L[i, 3]
        dThetaY = userInput_L[i, 4]
        dThetaZ = userInput_L[i, 5]
        # Form rotation matrix
        RX = np.array([[1, 0, 0],
                        [0, np.cos(dThetaX), -np.sin(dThetaX)],
                        [0, np.sin(dThetaX), np.cos(dThetaX)]
                        ])
        RY = np.array([[np.cos(dThetaY), 0, np.sin(dThetaY)],
                        [0, 1, 0],
                        [-np.sin(dThetaY), 0, np.cos(dThetaY)]
                        ])
        RZ = np.array([[np.cos(dThetaZ), -np.sin(dThetaZ), 0],
                        [np.sin(dThetaZ), np.cos(dThetaZ), 0],
                        [0, 0, 1]
                        ])
        R = np.linalg.multi_dot([RZ, RY, RX])  # R = RZ*RY*RX
        # And corresponding transform matrix
        keyframe = userInput_L[i, 6]  # '1' is AB and '2' is BC
        if keyframe == 1:
            matTemp = np.concatenate(
                (R, np.expand_dims([offset[0], offset[1], offset[2]], axis=1)), axis=1)
            AB_T_tool = np.concatenate(
                (matTemp, scaler), axis=0)  # [R, leftB; 0 0 0 1]
            T = np.dot(AR_T_AB, AB_T_tool)
        elif keyframe == 2:
            matTemp = np.concatenate(
                (R, np.expand_dims([offset[0], offset[1], offset[2]], axis=1)), axis=1)
            BC_T_tool = np.concatenate(
                (matTemp, scaler), axis=0)  # [R, leftB; 0 0 0 1]
            T = np.dot(AR_T_BC, BC_T_tool)
        elif keyframe == 3:
            matTemp = np.concatenate(
                (R, np.expand_dims([offset[0], offset[1], offset[2]], axis=1)), axis=1)
            insertBC_T_tool = np.concatenate(
                (matTemp, scaler), axis=0)  # [R, leftB; 0 0 0 1]
            T = np.linalg.multi_dot(
                [AR_T_BC, BC_T_insertBC, insertBC_T_tool])
        elif keyframe == 4: # hard-coded ar frame
            matTemp = np.concatenate(
                (R, np.expand_dims([offset[0], offset[1], offset[2]], axis=1)), axis=1)
            AR_T_tool = np.concatenate(
                (matTemp, scaler), axis=0)  # [R, leftB; 0 0 0 1]
            T = np.dot(np.eye(4), AR_T_tool)
        elif keyframe == 5: # hard-coded ar frame at left B point (simple translation of ar frame)
            matTemp = np.concatenate(
                (R, np.expand_dims([offset[0]+left_B[0], offset[1]+left_B[1], offset[2]+left_B[2]], axis=1)), axis=1)
            AR_T_tool = np.concatenate(
                (matTemp, scaler), axis=0)  # [R, leftB; 0 0 0 1]
            T = np.dot(np.eye(4), AR_T_tool)
        elif keyframe == 6:
            matTemp = np.concatenate(
                (R, np.expand_dims([offset[0], offset[1], offset[2]], axis=1)), axis=1)
            insertAB_T_tool = np.concatenate((matTemp, scaler), axis=0)  
            T = np.linalg.multi_dot(
                [AR_T_BC, BC_T_insertAB, insertAB_T_tool])                    
        elif keyframe == 7:
            matTemp = np.concatenate(
                (R, np.expand_dims([offset[0], offset[1], offset[2]], axis=1)), axis=1)
            offsetAB_T_tool = np.concatenate(
                (matTemp, scaler), axis=0)  
            T = np.dot(AR_T_offsetAB, offsetAB_T_tool)
        elif keyframe == 8: # hardcoded AB frame wrt AR_frame
            matTemp = np.concatenate(
                (R, np.expand_dims([offset[0], offset[1],offset[2]], axis=1)), axis=1)
            offsetAB_T_tool = np.concatenate(
                (matTemp, scaler), axis=0)  
            # T = offsetAB_T_tool
            T = np.dot(AR_T_insertAB_fixed, offsetAB_T_tool)

            
        #Modified    
        R = np.transpose(T[0:3, 0:3])

        # euler angles
        thetaY_eu = -np.arctan2(-R[2,0], np.sqrt(R[0,0]**2 + R[1,0]**2))
        thetaZ_eu = -np.arctan2(R[1,0]/np.cos(thetaY_eu), R[0,0]/np.cos(thetaY_eu))
        thetaX_eu = -np.arctan2(R[2,1]/np.cos(thetaY_eu), R[2,2]/np.cos(thetaY_eu))

        # quaternion conversion
        A = 0.5*(R-np.transpose(R))
        rho = np.transpose([[A[2, 1], A[0, 2], A[1, 0]]])
        s = np.linalg.norm(rho)
        c = 0.5*(R[0, 0] + R[1, 1] + R[2, 2] - 1)
        u = rho/s
        theta = np.arctan2(s, c)
        r = np.dot(u, theta)
        # poses[i,:] = [T[0,3], T[1,3], T[2,3], r[0], r[1], r[2]]

        # Test ONLY -- left trajectory
        tx = round(T[0, 3], 4)
        ty = round(T[1, 3], 4)
        tz = round(T[2, 3], 4)
        # rx = round(r[0], 4)  # thetaX
        # ry = round(r[1], 4)  # thetaY
        # rz = round(r[2], 4)  # thetaZ
        # print (tx, ty, tz, rx, ry, rz)
        rx = round(thetaX_eu, 4)
        ry = round(thetaY_eu, 4)
        rz = round(thetaZ_eu, 4)
        # print("{}, {}, {}, {}, {}, {}, 1".format(tx,ty,tz,rx,ry,rz))
        
        # left trajectory
        left_waypoints.append([round(T[0, 3], 4), round(T[1, 3], 4), round(T[2, 3], 4), round(thetaX_eu, 4), round(thetaY_eu, 4), round(thetaZ_eu, 4)])
    
    left_waypoints = np.array(left_waypoints)

    return left_waypoints

def waypoints2trajectory(waypoints, length):
    trajectory_pos = []

    for i in range(3):
        cs = CubicSpline(np.arange(waypoints.shape[0]), waypoints[:, i])
        interpolated = cs(np.linspace(0, waypoints.shape[0] - 1, length))
        trajectory_pos.append(interpolated)
        # plt.scatter(np.arange(waypoints.shape[0]), waypoints[:, i])
        # plt.plot(np.linspace(0, waypoints.shape[0] - 1, length), interpolated)
        # plt.show()
    
    # Can not directly interpolate Euler angle
    waypoints_rot = Rotation.from_euler('XYZ', waypoints[:, 3:6])
    slerp = Slerp(np.arange(waypoints.shape[0]), waypoints_rot)
    interpolated_rots = slerp(np.linspace(0, waypoints.shape[0] - 1, length))
    
    return np.array(trajectory_pos).T, interpolated_rots.as_matrix()

def euler2rotmat(euler_trajectory):
    # the data document says it's body-fixed euler angle
    rot = Rotation.from_euler('xyz', euler_trajectory)
    # euler_trajectory[:, 2] = -euler_trajectory[:, 2]
    # rot = Rotation.from_euler('zyx', euler_trajectory)

    return rot.as_matrix()

def generate_env_config(trajectory_length):
    wingpoint = generate_wing_point()
    left_key_points = cal_left_keypoint(wingpoint)
    waypoints = cal_waypoint(left_key_points)
    # print(waypoints)

    # original_waypoints = waypoints.copy()
    # original_trajectory = waypoints2trajectory(original_waypoints[:5, :], trajectory_length)


    # Need to wrap rotation
    # for i in range(3, 6):
    #     for j in range(waypoints.shape[0] - 1):
    #         if abs(waypoints[j, i] - waypoints[j+1, i]) > np.pi:
    #             if waypoints[j+1, i] < 0:
    #                 waypoints[j+1, i] += 2 * np.pi
    #             elif waypoints[j, i] < 0:
    #                 waypoints[j, i] += 2 * np.pi

    # we only need first 4
    # TODO: maybe only use 4?
    used_waypoints = waypoints[:5, :]
    # used_waypoints = np.concatenate([[[0.026, 0.02, 0.05, 0., 0., np.pi]], used_waypoints], axis = 0)
    trajectory_pos, trajectory_rot = waypoints2trajectory(used_waypoints, trajectory_length)

    # waypoints_used = waypoints[:5, :]
    # trajectory = np.repeat(waypoints_used, 60, axis = 0)
    # trajectory[:, 2] += 0.5
    # trajectory_pos = trajectory[:, :3]
    # trajectory_rot = euler2rotmat(trajectory[:, 3:6])

    # title = ['Rx', 'Ry', 'Rz']
    # for i in range(3, 6):
    #     plt.plot(trajectory[:, i])
    #     plt.scatter(np.array([0, 150, 300, 450, 600]), waypoints[:5, i], label = 'with wrapping')
    #     plt.plot(original_trajectory[:, i])
    #     plt.scatter(np.array([0, 150, 300, 450, 600]), original_waypoints[:5, i], label = 'without wrapping')
    #     plt.title(title[i - 3])
    #     plt.legend()
    #     plt.savefig(f'media/nominal_trajectory_interpolated_{title[i - 3]}.png')
    #     plt.show()

    # calculate bone pos
    pointA = left_key_points[:3]
    pointB = left_key_points[3:6]
    pointC = left_key_points[6:9]

    key_points = left_key_points.copy()
    key_points = np.concatenate((key_points, wingpoint), axis=0)


    # midpoint = (pointB + pointC) / 2
    # trajectory_pos_rel = trajectory_pos - midpoint
    # trajectory_pos = trajectory_pos_rel * scale + midpoint
    # print(trajectory_pos_rel)

    midpoint = (pointB + pointC) / 2
    vec_BC = pointC - pointB
    vec_BA = pointA - pointB
    ABC_norm_vec = np.cross(vec_BA, vec_BC)
    bone_line_vec = np.cross(vec_BC, ABC_norm_vec)
    bone_line_vec = bone_line_vec / np.linalg.norm(bone_line_vec)

    pos1 = midpoint + bone_line_vec * 0.05
    pos2 = midpoint - bone_line_vec * 0.05

    # rescale and offset the configuration
    # trajectory_pos = trajectory_pos * scale + offset

    return trajectory_pos, trajectory_rot, pos1, pos2, key_points

if __name__ == "__main__":
    ti.init(arch=ti.gpu)
    trajectory_pos, trajectory_rot, pos1, pos2, key_points = generate_env_config(150)

    offset = np.array([0.2, 0.15, 0.43])
    key_points[:3] = key_points[:3] + offset
    key_points[3:6] = key_points[3:6] + offset
    key_points[6:9] = key_points[6:9] + offset
    key_points[9:12] = key_points[9:12] + offset

    z_dir_vec = np.array([[0.], [0.], [0.2]])
    z_dir_vec_in_world = trajectory_rot @ z_dir_vec

    trajectory_pos = trajectory_pos + z_dir_vec_in_world.squeeze()

    trajectory_pos = trajectory_pos + offset
    pos1 = pos1 + offset
    pos2 = pos2 + offset

    print(pos1)
    print(pos2)
    # print(trajectory_pos[::60, ...])

    # pre_rot = np.array([[1., 0., 0.],
    #                     [0., 0., -1.],
    #                     [0., 1., 0.]])
    # trajectory_rot = pre_rot @ trajectory_rot
    # trajectory_pos = np.zeros((150, 3))
    # trajectory_pos[...] = 0.5
    # rot = np.identity(3)
    # trajectory_rot = np.tile(rot, (150, 1, 1))

    # Should not use the processed demo data (rotation is not correct)
    use_demo = False
    if use_demo:
        # the rotation data might be incorrect, wrapping might not be correct, 
        # euler angle is not continues
        shape_file = os.path.join("./data/koopman/test/raw_data", "raw_100.p")
        demo_data = pickle.load(open(shape_file, "rb"))
        wingpoint_data = demo_data["wingpoint"]
        key_points = wingpoint_data[2][0]

        pA = key_points[:3]
        pB = key_points[3:6]
        pC = key_points[6:9]
        midpoint = (pB + pC) / 2
        BC = pC - pB
        BA = pA - pB
        ABC_norm_vec = np.cross(BA, BC)
        bone_line_vec = np.cross(BC, ABC_norm_vec)
        bone_line_vec = bone_line_vec / np.linalg.norm(bone_line_vec)

        pos1 = midpoint + bone_line_vec * 0.15
        pos2 = midpoint - bone_line_vec * 0.15
        pos1 = midpoint + bone_line_vec * 0.15
        pos2 = midpoint - bone_line_vec * 0.15

        trajectory = demo_data["trajectory"][:150, :]
        trajectory_rot = euler2rotmat(trajectory[:, 3:6])
        trajectory_pos = trajectory[:, :3]

        z_dir_vec = np.array([[0.], [0.], [0.2]])
        z_dir_vec_in_world = trajectory_rot @ z_dir_vec
        trajectory_pos = trajectory_pos + z_dir_vec_in_world.squeeze()

        offset = np.array([0.3, 0.15, 0.39])
        trajectory_pos = trajectory_pos + offset
        pos1 = pos1 + offset
        pos2 = pos2 + offset
    
    # print(key_points)

    mpm_simulator = MPM3D()
    mpm_simulator.reset_bone_pos(pos1, pos2, 0.1)
    mpm_simulator.set_ABC_point_pos(key_points[:9])
    mpm_simulator.load_cutter_trajectory(trajectory_pos, trajectory_rot)
    mpm_simulator.run_sim()