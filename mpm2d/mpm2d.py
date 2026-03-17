import taichi as ti
import numpy as np

ti.init(arch=ti.gpu, debug=True)  # Try to run on GPU

quality = 1  # Use a larger value for higher-res simulationss
n_particles, n_grid = 9000 * quality**2, 128 * quality
dx, inv_dx = 1 / n_grid, float(n_grid)
dt = 1e-4 / quality
p_vol, p_rho = (dx * 0.5) ** 2, 1
p_mass = p_vol * p_rho
E, nu = 5e3, 0.2  # Young's modulus and Poisson's ratio
mu_0, lambda_0 = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))  # Lame parameters

x = ti.Vector.field(2, dtype=float, shape=n_particles)  # position
v = ti.Vector.field(2, dtype=float, shape=n_particles)  # velocity
C = ti.Matrix.field(2, 2, dtype=float, shape=n_particles)  # affine velocity field
F = ti.Matrix.field(2, 2, dtype=float, shape=n_particles)  # deformation gradient
material = ti.field(dtype=int, shape=n_particles)  # material id
Jp = ti.field(dtype=float, shape=n_particles)  # plastic deformation
grid_v = ti.Vector.field(2, dtype=float, shape=(n_grid, n_grid))  # grid node momentum/velocity
grid_m = ti.field(dtype=float, shape=(n_grid, n_grid))  # grid node mass
gravity = ti.Vector.field(2, dtype=float, shape=())
attractor_strength = ti.field(dtype=float, shape=())
attractor_pos = ti.Vector.field(2, dtype=float, shape=())
cutter_pos = ti.Vector.field(2, dtype=float, shape=())
cutter_vel = ti.Vector.field(2, dtype=float, shape=())
cutter_dir = ti.Vector.field(2, dtype=float, shape=())


@ti.func
def is_on_the_same_side(pt1, pt2):
    a = cutter_dir[None][1]
    b = -cutter_dir[None][0]
    c = -cutter_pos[None][0] * cutter_dir[None][1] + cutter_pos[None][1] * cutter_dir[None][0]
    dist1_unnormalized = a * pt1[0] + b * pt1[1] + c
    dist2_unnormalized = a * pt2[0] + b * pt2[1] + c
    return dist1_unnormalized * dist2_unnormalized >= 0

@ti.func
def is_pos_close_to_cutter(pt_x, pt_y):
    dist_to_cutter_line = ti.abs(pt_x * cutter_dir[None][1] - cutter_dir[None][0] * pt_y - 
                                      cutter_pos[None][0] * cutter_dir[None][1] + cutter_pos[None][1] * cutter_dir[None][0]) / cutter_dir[None].norm()
    dist_to_cutter_pos = ti.sqrt((pt_x - cutter_pos[None][0]) ** 2 + (pt_y - cutter_pos[None][1]) ** 2)
    return dist_to_cutter_line < dx and dist_to_cutter_pos < 2 * dx


@ti.kernel
def substep():
    cutter_pos[None] = cutter_pos[None] + (attractor_pos[None] - cutter_pos[None]) * dt * 10 * attractor_strength[None]
    cutter_vel[None] = (attractor_pos[None] - cutter_pos[None]) * 10 * attractor_strength[None]
    for i, j in grid_m:
        grid_v[i, j] = [0, 0]
        grid_m[i, j] = 0
    for p in x:  # Particle state update and scatter to grid (P2G)
        base = (x[p] * inv_dx - 0.5).cast(int)
        fx = x[p] * inv_dx - base.cast(float)
        # Quadratic kernels  [http://mpm.graphics   Eqn. 123, with x=fx, fx-1,fx-2]
        w = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1) ** 2, 0.5 * (fx - 0.5) ** 2]
        # deformation gradient update
        F[p] = (ti.Matrix.identity(float, 2) + dt * C[p]) @ F[p]
        # Hardening coefficient: snow gets harder when compressed
        h = ti.max(0.1, ti.min(5, ti.exp(10 * (1.0 - Jp[p]))))
        if material[p] == 1:  # jelly, make it softer
            h = 0.3
        if material[p] == 0 or material[p] == 2:  # harder jelly
            h = 0.9
        mu, la = mu_0 * h, lambda_0 * h
        # if material[p] == 0:  # liquid
        #     mu = 0.0
        U, sig, V = ti.svd(F[p])
        J = 1.0
        for d in ti.static(range(2)):
            new_sig = sig[d, d]
            # if material[p] == 2:  # Snow
            #     new_sig = min(max(sig[d, d], 1 - 2.5e-2), 1 + 4.5e-3)  # Plasticity
            Jp[p] *= sig[d, d] / new_sig
            sig[d, d] = new_sig
            J *= new_sig
        # if material[p] == 0:
        #     # Reset deformation gradient to avoid numerical instability
        #     # F[p] = ti.Matrix.identity(float, 2) * ti.sqrt(J)
        #     pass
        # elif material[p] == 2:
        #     # Reconstruct elastic deformation gradient after plasticity
        #     F[p] = U @ sig @ V.transpose()
        stress = 2 * mu * (F[p] - U @ V.transpose()) @ F[p].transpose() + ti.Matrix.identity(float, 2) * la * J * (
            J - 1
        )
        stress = (-dt * p_vol * 4 * inv_dx * inv_dx) * stress
        affine = stress + p_mass * C[p]
        is_particle_close_to_cutter = is_pos_close_to_cutter(x[p][0], x[p][1])
        for i, j in ti.static(ti.ndrange(3, 3)):
            # Loop over 3x3 grid node neighborhood
            offset = ti.Vector([i, j])
            dpos = (offset.cast(float) - fx) * dx
            weight = w[i][0] * w[j][1]
            if is_particle_close_to_cutter and not is_on_the_same_side(x[p], (base + offset) / n_grid):
                pass
            else:
                grid_v[base + offset] += weight * (p_mass * v[p] + affine @ dpos)
                grid_m[base + offset] += weight * p_mass
    for i, j in grid_m:
        if grid_m[i, j] > 0:  # No need for epsilon here
            # Momentum to velocity
            grid_v[i, j] = (1 / grid_m[i, j]) * grid_v[i, j]
            grid_v[i, j] += dt * gravity[None] * 30  # gravity
            # dist = attractor_pos[None] - dx * ti.Vector([i, j])
            # grid_v[i, j] += dist / (0.01 + dist.norm()) * attractor_strength[None] * dt * 100
            if i < 3 and grid_v[i, j][0] < 0:
                grid_v[i, j][0] = 0  # Boundary conditions
            if i > n_grid - 3 and grid_v[i, j][0] > 0:
                grid_v[i, j][0] = 0
            if j < 3 and grid_v[i, j][1] < 0:
                grid_v[i, j][1] = 0
            if j > n_grid - 3 and grid_v[i, j][1] > 0:
                grid_v[i, j][1] = 0
            grid_x = i / n_grid
            grid_y = j / n_grid
            if grid_x > 0.28 and grid_x < 0.32:
                grid_v[i, j] = 0
            dist_to_cutter_line = ti.abs(grid_x * cutter_dir[None][1] - cutter_dir[None][0] * grid_y - 
                                      cutter_pos[None][0] * cutter_dir[None][1] + cutter_pos[None][1] * cutter_dir[None][0]) / cutter_dir[None].norm()
            dist_to_cutter_pos = ti.sqrt((grid_x - cutter_pos[None][0]) ** 2 + (grid_y - cutter_pos[None][1]) ** 2)
            if dist_to_cutter_line < 0.01 and dist_to_cutter_pos < 0.02:
                a = cutter_dir[None][1]
                b = -cutter_dir[None][0]
                c = -cutter_pos[None][0] * cutter_dir[None][1] + cutter_pos[None][1] * cutter_dir[None][0]
                perp_pt = ti.Vector.zero(float, 2)
                perp_pt = [b * (b * grid_x - a * grid_y) - a * c, a * (-b * grid_x + a * grid_y) - b * c]
                perp_pt = perp_pt / (a ** 2 + b ** 2)
                directed_dist = ti.Vector.zero(float, 2)
                directed_dist = [grid_x, grid_y]
                directed_dist = directed_dist - perp_pt
                grid_rel_vel = grid_v[i, j] - cutter_vel[None]
                if directed_dist.dot(grid_rel_vel) < 0:
                    grid_rel_vel =  cutter_dir[None] * (grid_rel_vel.dot(cutter_dir[None]))
                    grid_v[i, j] =  grid_rel_vel + cutter_vel[None]
                grid_v[i, j] += ti.math.normalize(directed_dist) * (0.015 - dist_to_cutter_line) * 20.0
    for p in x:  # grid to particle (G2P)
        base = (x[p] * inv_dx - 0.5).cast(int)
        fx = x[p] * inv_dx - base.cast(float)
        w = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1.0) ** 2, 0.5 * (fx - 0.5) ** 2]
        new_v = ti.Vector.zero(float, 2)
        new_C = ti.Matrix.zero(float, 2, 2)
        is_particle_close_to_cutter = is_pos_close_to_cutter(x[p][0], x[p][1])
        for i, j in ti.static(ti.ndrange(3, 3)):
            # loop over 3x3 grid node neighborhood
            if is_particle_close_to_cutter and not is_on_the_same_side(x[p], (base + ti.Vector([i, j])) / n_grid):
                pass
            else:
                dpos = ti.Vector([i, j]).cast(float) - fx
                g_v = grid_v[base + ti.Vector([i, j])]
                weight = w[i][0] * w[j][1]
                new_v += weight * g_v
                new_C += 4 * inv_dx * weight * g_v.outer_product(dpos)
        v[p], C[p] = new_v, new_C
        x[p] += dt * v[p]  # advection


@ti.kernel
def reset():
    cutter_pos[None] = [0.5, 0.8]
    cutter_dir[None] = [0.0, -1.0]
    group_size = n_particles // 3
    for i in range(n_particles):
        x[i] = [
            ti.random() * 0.2 + 0.2 + 0.20 * (i // group_size), # ti.random() * 0.2 + 0.3 + 0.10 * (i // group_size),
            ti.random() * 0.2 + 0.25 + 0.0 * (i // group_size), # ti.random() * 0.2 + 0.05 + 0.32 * (i // group_size),
        ]
        material[i] = i // group_size  # 0: fluid 1: jelly 2: snow
        v[i] = [0, 0]
        F[i] = ti.Matrix([[1, 0], [0, 1]])
        Jp[i] = 1
        C[i] = ti.Matrix.zero(float, 2, 2)


print("[Hint] Use WSAD/arrow keys to control gravity. Use left/right mouse buttons to attract/repel. Press R to reset.")
gui = ti.GUI("Taichi MLS-MPM-128", res=512, background_color=0x112F41)
reset()
gravity[None] = [0, -1]

for frame in range(20000):
    if gui.get_event(ti.GUI.PRESS):
        if gui.event.key == "r":
            reset()
        elif gui.event.key in [ti.GUI.ESCAPE, ti.GUI.EXIT]:
            break
    if gui.event is not None:
        gravity[None] = [0, 0]  # if had any event
    if gui.is_pressed(ti.GUI.LEFT, "a"):
        gravity[None][0] = -1
    if gui.is_pressed(ti.GUI.RIGHT, "d"):
        gravity[None][0] = 1
    if gui.is_pressed(ti.GUI.UP, "w"):
        gravity[None][1] = 1
    if gui.is_pressed(ti.GUI.DOWN, "s"):
        gravity[None][1] = -1
    mouse = gui.get_cursor_pos()
    gui.line(begin = cutter_pos[None] - cutter_dir[None] * 0.01, end = cutter_pos[None] + cutter_dir[None] * 0.01, radius = 2, color=0x336699)
    attractor_pos[None] = [mouse[0], mouse[1]]
    attractor_strength[None] = 0
    if gui.is_pressed(ti.GUI.LMB):
        attractor_strength[None] = 1
    if gui.is_pressed(ti.GUI.RMB):
        attractor_strength[None] = -1
    for s in range(int(2e-3 // dt)):
        substep()

    # print(max(material.to_numpy().astype(np.uint32)))
    gui.circles(
        x.to_numpy(),
        radius=1.5,
        palette=[0x068587, 0xED553B, 0xEEEEF0],
        palette_indices=material,
    )

    # Change to gui.show(f'{frame:06d}.png') to write images to disk
    gui.show()