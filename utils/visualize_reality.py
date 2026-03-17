import pickle
import numpy as np
import argparse

import taichi as ti
from scipy.spatial.transform import Rotation


@ti.data_oriented
class RealityVisualizer():
    def __init__(self, data_dir, rand_shift = 0.0, res = (1080, 720), record_image = False):
        self.load_robot_data(data_dir)
        self.rand_shift = rand_shift
        self.res = res
        self.record_image = record_image
        self.image_list = []

        dim = 3
        self.dim = dim

        self.bone_pos = ti.Vector.field(dim, float, 2)
        self.bone_colors = ti.Vector.field(4, float, 2)
        self.cuboid_vertices = ti.Vector.field(dim, float, 8)
        self.cuboid_edge_indices = ti.field(int, 24)
        cuboid_edge_indices = np.array([0, 1, 0, 2, 0, 3, 4, 1, 4, 3, 4, 7, 
                                        5, 1, 5, 2, 5, 7, 6, 2, 6, 3, 6, 7], dtype = np.int32)
        self.cuboid_edge_indices.from_numpy(cuboid_edge_indices)

        self.cutter_vertices = ti.Vector.field(dim, float, 4)
        self.cutter_vertices_in_cutter_frame = ti.Vector.field(dim, float, 4)
        self.cutter_pos = ti.Vector.field(dim, float, ())
        self.cutter_rot = ti.Matrix.field(dim, dim, float, ())
        self.cutter_rot.from_numpy(np.identity(3, dtype = float))
        self.cutter_edge_indices = ti.field(int, 8)
        cutter_edge_indices = np.array([0, 1, 1, 2, 2, 3, 3, 0], dtype = np.int32)
        self.cutter_edge_indices.from_numpy(cutter_edge_indices)

        self.n_knife_particles = 3200
        self.knife_particles = ti.Vector.field(dim, float, self.n_knife_particles)
        self.knife_particles_in_knife_frame = ti.Vector.field(dim, float, self.n_knife_particles)
        self.knife_particles_color = ti.Vector.field(3, float, self.n_knife_particles)
        self.knife_norm = ti.Vector.field(dim, float, ())
        self.knife_norm_in_knife_frame = ti.Vector.field(dim, float, ())

        self.n_particles = 20000
        self.bone_size = 0.1
        self.bone_surface_points = ti.Vector.field(dim, float, self.n_particles)

        self.scale = 0.2
        self.offset = [-0.0363, 0.335, -0.0176] # [-0.0363, 0.3296, -0.0176] previously
        
        self.color_gray = [0.375, 0.375, 0.375]
        self.color_red = [1.0, 0, 0]


    def load_robot_data(self, dir):
        with open(dir, 'rb') as f:
            self.robot_data = pickle.load(f)
        
        print("data length: ", len(self.robot_data))

        self.ur_trajectory = [x['actual_TCP_pose'] for x in self.robot_data]

    @ti.kernel
    def init_scene(self):
        self.bone_pos[0] = [0.27, 0.2, 0.15]
        self.bone_pos[1] = [0.12, 0.4, 0.15] # Adjust the bone height a little because real bone height is different from sim
        # self.bone_colors[0] = [1.0, 1.0, 1.0, 0.5]
        # self.bone_colors[1] = [1.0, 1.0, 1.0, 1.0]

        # The real deformable model position might be a little different than simulation
        env_offset = ti.Vector([0, 0.01, 0])
        self.bone_pos[0] = self.bone_pos[0] + env_offset
        self.bone_pos[1] = self.bone_pos[1] + env_offset

        # cube vertex positions (real cube size is different from sim)
        vertex_pos = [0.02, 0.01, 0.0]
        xyz_length = [0.41, 0.55, 0.3]
        vertex_pos[1] += env_offset[1]
        for i in range(8):
            self.cuboid_vertices[i] = vertex_pos
        self.cuboid_vertices[1][0] += xyz_length[0]
        self.cuboid_vertices[2][1] += xyz_length[1]
        self.cuboid_vertices[3][2] += xyz_length[2]
        self.cuboid_vertices[4][0] += xyz_length[0]
        self.cuboid_vertices[4][2] += xyz_length[2]
        self.cuboid_vertices[5][0] += xyz_length[0]
        self.cuboid_vertices[5][1] += xyz_length[1]
        self.cuboid_vertices[6][1] += xyz_length[1]
        self.cuboid_vertices[6][2] += xyz_length[2]
        self.cuboid_vertices[7][0] += xyz_length[0]
        self.cuboid_vertices[7][1] += xyz_length[1]
        self.cuboid_vertices[7][2] += xyz_length[2]

        # cutter vertex positions
        xz_size = [0.05, 0.4] # x, y, z: [0.05, 0.015, 0.4]
        self.cutter_vertices_in_cutter_frame[0] = [xz_size[0] / 2, 0, xz_size[1] / 2 * 1.4]
        self.cutter_vertices_in_cutter_frame[1] = [-xz_size[0] / 2, 0, xz_size[1] / 2 * 1.4]
        self.cutter_vertices_in_cutter_frame[2] = [-xz_size[0] / 2, -0, -xz_size[1] / 2 * 0.7] # Can change the value to adjust the knife length
        self.cutter_vertices_in_cutter_frame[3] = [xz_size[0] / 2, -0, -xz_size[1] / 2 * 0.7]
        for i in self.cutter_vertices:
            self.cutter_vertices[i] = self.cutter_rot[None] @ self.cutter_vertices_in_cutter_frame[i] + self.cutter_pos[None]
        
        self.knife_norm_in_knife_frame[None] = [0, 1.0, 0]
        self.knife_norm[None] = self.cutter_rot[None] @ self.knife_norm_in_knife_frame[None]

        for I in range(self.n_knife_particles):
            dx = (I % 20) / 20
            dz = (I // 20) / 160
            self.knife_particles_in_knife_frame[I] = [-xz_size[0] / 2 + dx * xz_size[0], 0, self.cutter_vertices_in_cutter_frame[2][2] + 
                                                      dz * (self.cutter_vertices_in_cutter_frame[0][2] - self.cutter_vertices_in_cutter_frame[2][2])]
            self.knife_particles[I] = self.cutter_rot[None] @ self.knife_particles_in_knife_frame[I] + self.cutter_pos[None]
            self.knife_particles_color[I] = [0.375, 0.375, 0.375]

        # Use sampled points on bone surface to create transparent bone sphere
        for I in range(self.n_particles // 2):
            sampled_points = ti.Vector([ti.randn() for i in range(self.dim)])
            self.bone_surface_points[I] = sampled_points * self.bone_size / sampled_points.norm() + self.bone_pos[0]
        
        for I in range(self.n_particles // 2, self.n_particles):
            sampled_points = ti.Vector([ti.randn() for i in range(self.dim)])
            self.bone_surface_points[I] = sampled_points * self.bone_size / sampled_points.norm() + self.bone_pos[1]
        
    def step(self, urpose):
        sim_pos, sim_rot = self.urpose2simpose(urpose)
        self.cutter_pos.from_numpy(sim_pos)
        self.cutter_rot.from_numpy(sim_rot)
        self.update_cutter()

    @ti.kernel
    def update_cutter(self):
        for i in range(4):
            self.cutter_vertices[i] = self.cutter_rot[None] @ self.cutter_vertices_in_cutter_frame[i] + self.cutter_pos[None]
        
        for I in range(self.n_knife_particles):
            self.knife_particles[I] = self.cutter_rot[None] @ self.knife_particles_in_knife_frame[I] + self.cutter_pos[None]
        
        self.knife_norm[None] = self.cutter_rot[None] @ self.knife_norm_in_knife_frame[None]
        knife_bone1vec = self.cutter_pos[None] - self.bone_pos[0]
        knife_bone2vec = self.cutter_pos[None] - self.bone_pos[1]
        
        knife_bone1dist = knife_bone1vec.dot(self.knife_norm[None])
        knife_bone2dist = knife_bone2vec.dot(self.knife_norm[None])

        if abs(knife_bone1dist) < self.bone_size:
            intersection_center = self.bone_pos[0] + knife_bone1dist * self.knife_norm[None]
            intersect_circle_radius = ti.math.sqrt(self.bone_size * self.bone_size - knife_bone1dist * knife_bone1dist)
            for I in range(self.n_knife_particles):
                if ti.math.length(self.knife_particles[I] - intersection_center) < intersect_circle_radius:
                    self.knife_particles_color[I] = self.color_red
                else:
                    self.knife_particles_color[I] = self.color_gray

        if abs(knife_bone2dist) < self.bone_size:
            intersection_center = self.bone_pos[1] + knife_bone2dist * self.knife_norm[None]
            intersect_circle_radius = ti.math.sqrt(self.bone_size * self.bone_size - knife_bone2dist * knife_bone2dist)
            for I in range(self.n_knife_particles):
                if ti.math.length(self.knife_particles[I] - intersection_center) < intersect_circle_radius:
                    self.knife_particles_color[I] = self.color_red
                elif not abs(knife_bone1dist) < self.bone_size: # in case knife intersect with both bones
                    self.knife_particles_color[I] = self.color_gray


    def urpose2simpose(self, urpose):
        rot = Rotation.from_rotvec(urpose[3:6])
        # simpose = np.zeros(7)
        # Convert urpose to simulation coordinate, also subtract rand_shift to create knife centric coordinate,
        # because in simulation, the nominal trajectory is constant (so that the agent is unaware of bone position)
        sim_pos = (urpose[:3] - self.offset) / self.scale
        sim_rot = rot.as_matrix()

        return sim_pos, sim_rot
    
    def output_images(self):
        return self.image_list

    def visualize(self):
        res = self.res

        self.init_scene()
        window = ti.ui.Window("Reality 3D", res, vsync=True, pos = (2600, 300)) # pos is for showing the window at my second screen

        canvas =  window.get_canvas()
        canvas.set_background_color((0.66, 0.66, 0.66))
        # self.canvas.set_background_color((1, 1, 1))
        gui = window.get_gui()
        scene = window.get_scene()
        camera = ti.ui.Camera()
        camera.position(0.75, 0.6, 0.4)
        camera.lookat(0.15, 0.3, 0.07)
        camera.up(0, 0, 1)
        camera.fov(55)

        progress = 0

        i = 0

        while window.running:
            self.step(np.array(self.ur_trajectory[progress]))
            if progress < len(self.ur_trajectory) - 1:
                progress += 1
            else:
                progress = 0
                if self.record_image:
                    break
            camera.track_user_inputs(window, movement_speed=0.03, hold_key=ti.ui.RMB)
            scene.set_camera(camera)

            scene.ambient_light((0.2, 0.2, 0.2))

            scene.particles(self.bone_surface_points, color = (1.0, 1.0, 1.0), radius = 0.0006)
            scene.particles(self.knife_particles, per_vertex_color = self.knife_particles_color, radius = 0.0006)
            scene.lines(self.cuboid_vertices, indices = self.cuboid_edge_indices, color = (0.99, 0.60, 0.20), width = 5.0)
            scene.lines(self.cutter_vertices, indices = self.cutter_edge_indices, color = (0.375, 0.375, 0.375), width = 3.0)

            scene.point_light(pos=(0.5, 0.5, 1.5), color=(0.5, 0.5, 0.5))
            scene.point_light(pos=(1.5, 0.5, 1.5), color=(0.5, 0.5, 0.5))

            canvas.scene(scene)
            
            if self.record_image:
                self.image_list.append(window.get_image_buffer_as_numpy())
                print(self.image_list[-1][0, 0, :])
            
            # if i % 20 == 10:
            #     window.save_image(f"./data/robot_trajectory/residual_policy_cut/exp_with_video/rp_vis{i // 20}.png")
            # i += 1

            window.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', action='store', type=str)
    parser.add_argument('--shift', action='store', type=str)
    args = parser.parse_args()

    ti.init(arch=ti.cuda)

    # rand_shift = eval(args.shift)
    visualizer = RealityVisualizer(args.data_dir)

    visualizer.visualize()