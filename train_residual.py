from mpm3d.mpm3d_gym_wrapped import MPM3D
from mpm3d.mpm3d_chicken_setting import ChickenModel
from stable_baselines3 import SAC, PPO, DDPG, TD3

import numpy as np
import taichi as ti
from stable_baselines3.common.logger import configure
from stable_baselines3.common.callbacks import BaseCallback
import time
import argparse

class MoreInfoCallback(BaseCallback):
    """
    Custom callback for plotting additional values in tensorboard.
    """

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.bone_cut_count_list = []

    def _on_step(self) -> bool:
        if self.locals['dones'][0]:
            self.bone_cut_count_list.append(self.locals['infos'][0]["bone_cut_count"])
        if self.n_calls % self.model.n_steps == 0:
            mean_bone_cut_count = np.mean(self.bone_cut_count_list[-self.model._stats_window_size:])
            self.logger.record("rollout/ep_bone_cut_count_mean", mean_bone_cut_count)
            self.model.save(self.logger.get_dir()+f"/deboning{self.n_calls}")
        return True



if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('--eval', action='store_true', default=False)
    parser.add_argument('--headless', action='store_true', default=False)
    parser.add_argument('--model_dir', action='store', type=str)
    parser.add_argument('--without_force_obs', action='store_true', default=False)
    parser.add_argument('--chicken_model', action='store_true', default=False)
    parser.add_argument('--training_steps', action='store', type=str)
    args = parser.parse_args()

    ti.init(arch=ti.gpu)

    # trajectory_pos = np.zeros((300, 3))
    # trajectory_pos[:, 1] = 0.15
    # trajectory_pos[:, 2] = 0.2
    # trajectory_pos[:, 0] = np.linspace(0.25, 0, 300)

    # rot = np.identity(3)
    # trajectory_rot = np.tile(rot, (300, 1, 1))

    log_dir = f"./logs/{round(time.time())}"
    new_logger = configure(log_dir, ["stdout", "log", "csv"])

    if args.training_steps is None:
        args.training_steps = 50000
    else:
        args.training_steps = eval(args.training_steps)

    if args.headless:
        render_mode = None
    else:
        render_mode = "human"
    if args.chicken_model:
        mpm_simulator = ChickenModel(render_mode=render_mode, without_force=args.without_force_obs)
    else:
        mpm_simulator = MPM3D(render_mode=render_mode, without_force=args.without_force_obs) # render_mode="human" or None
    # check_env(mpm_simulator)
    # mpm_simulator.reset()
    # mpm_simulator.render()
    # while mpm_simulator.window.running:
    #     obs, reward, terminated, truncated, info = mpm_simulator.step(np.array([0, 0, 0, 0, 0, 0]))
    #     mpm_simulator.render()
    #     if terminated:
    #         mpm_simulator.reset()

    if not args.eval:
        if args.model_dir is None:
            model = PPO("MlpPolicy", mpm_simulator, n_steps = 2048, verbose=1, device = 'cuda', stats_window_size = 40)
            model.set_logger(new_logger)
            model.learn(total_timesteps=args.training_steps, log_interval=1, callback=MoreInfoCallback())
            model.save(log_dir + "/deboning")
        else:
            model = PPO.load(args.model_dir, env=mpm_simulator)
            model.set_logger(new_logger)
            model.learn(total_timesteps=args.training_steps, log_interval=1, callback=MoreInfoCallback())
            model.save(log_dir + "/deboning")
    else:
        if args.model_dir is None:
            raise FileNotFoundError("Use --model_dir to specify the trained model directory")
        model = PPO.load(args.model_dir, env=mpm_simulator)
        obs, _ = mpm_simulator.reset()
        mpm_simulator.render()

        bone_cut_count_list = []
        success_count = []
        i = 0
        while mpm_simulator.window.running:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = mpm_simulator.step(action)
            # print("res act: ", obs[20:23] / 30, obs[23:26] / 3)
            mpm_simulator.render()
            if terminated:
                mpm_simulator.reset()
                bone_cut_count_list.append(info['bone_cut_count'])
                success_count.append(info['is_success'])
                print(i, ": ","Bone cut count: ", info['bone_cut_count'],
                      " Avg bone cut count: ", np.mean(bone_cut_count_list),
                      " success rate: ", np.mean(success_count))
                i += 1