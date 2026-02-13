import os

if "SLURM_STEP_GPUS" in os.environ:
    os.environ["EGL_DEVICE_ID"] = os.environ["SLURM_STEP_GPUS"]
    os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"

import torch
import argparse
import numpy as np
import json
from tqdm import tqdm
import cv2
import imageio
import mujoco
from matplotlib import cm

import sys

sys.path.insert(0, "/home/raymond112514/robocasa/robomimic/stable_baselines3")
sys.path.insert(1, "/home/raymond112514/robocasa/robomimic")
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecMonitor
import multiprocessing
import wandb
from gymnasium.wrappers import TimeLimit

import robomimic.utils.obs_utils as ObsUtils
import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.file_utils as FileUtils
from robomimic.config import config_factory
from robocasa_wrapper import PolicyEnvWrapper, RobocasaGymEnvWrapper

sys.path.append("/home/raymond112514/robocasa/robomimic/classifier")
from classifier import Classifier
from buffer import LabelBuffer

MAX_STEPS = 500

CHECKPOINT_PATH = "/home/raymond112514/robocasa/robomimic/expdata/robocasa/bc_xfmr/02-03-pnpcountertocab_3000/seed_123_ds_PnPCounterToCab-mg-3000/20260203192237/bc_transformer_weights/model_epoch_1000.pth"
CONFIG_PATH = "/home/raymond112514/tmp/banana.json"


def project_3d_to_2d(
    sim, pos_3d, camera_name="robot0_agentview_left", img_height=256, img_width=256
):
    try:
        cam_id = sim.model.camera_name2id(camera_name)
        pos_3d_homogeneous = np.append(pos_3d, 1.0)
        view_matrix = np.zeros((4, 4))
        mujoco.mjv_cameraFromModel(view_matrix, sim.data, sim.model, None, cam_id)
        point_cam = view_matrix @ pos_3d_homogeneous
        if point_cam[2] <= 0:
            return None
        fovy = np.deg2rad(sim.model.cam_fovy[cam_id])
        f = img_height / (2.0 * np.tan(fovy / 2.0))
        x = int(point_cam[0] / point_cam[2] * f + img_width / 2.0)
        y = int(-point_cam[1] / point_cam[2] * f + img_height / 2.0)
        return (x, y)
    except:
        try:
            cam_id = sim.model.camera_name2id(camera_name)
            cam_pos = sim.data.cam_xpos[cam_id]
            cam_mat = sim.data.cam_xmat[cam_id].reshape(3, 3)
            world_to_cam = pos_3d - cam_pos
            cam_space = cam_mat.T @ world_to_cam
            if cam_space[2] >= 0:
                return None
            fovy = np.deg2rad(sim.model.cam_fovy[cam_id])
            f = img_height / (2.0 * np.tan(fovy / 2.0))
            x = int(cam_space[0] / -cam_space[2] * f + img_width / 2.0)
            y = int(-cam_space[1] / -cam_space[2] * f + img_height / 2.0)
            return (x, y)
        except:
            return None


def draw_trajectory_with_rewards(image, trajectory_2d, rewards):
    if len(image.shape) == 3 and image.shape[0] == 3:
        img = image.transpose(1, 2, 0).copy()
    else:
        img = image.copy()
    if img.max() <= 1.0:
        img = (img * 255).astype(np.uint8)
    else:
        img = img.astype(np.uint8)
    if len(trajectory_2d) > 1 and len(rewards) > 0:
        points = np.array([p for p in trajectory_2d if p is not None], dtype=np.int32)
        if len(points) > 1:
            h, w = img.shape[:2]
            valid = (
                (points[:, 0] >= 0)
                & (points[:, 0] < w)
                & (points[:, 1] >= 0)
                & (points[:, 1] < h)
            )
            points = points[valid]
            if len(points) > 1:
                reward_values = np.array(
                    [r for i, r in enumerate(rewards) if trajectory_2d[i] is not None]
                )
                if len(reward_values) == len(points):
                    reward_min = reward_values.min()
                    reward_max = reward_values.max()
                    reward_range = (
                        reward_max - reward_min if reward_max > reward_min else 1.0
                    )
                    magma = cm.get_cmap("magma")
                    for i in range(len(points) - 1):
                        if i < len(reward_values):
                            normalized_reward = (
                                (reward_values[i] - reward_min) / reward_range
                                if reward_range > 0
                                else 0.5
                            )
                            color = magma(normalized_reward)[:3]
                            color_bgr = (
                                int(color[2] * 255),
                                int(color[1] * 255),
                                int(color[0] * 255),
                            )
                            cv2.line(
                                img,
                                tuple(points[i]),
                                tuple(points[i + 1]),
                                color_bgr,
                                4,
                            )
                    if len(points) > 0:
                        final_reward = (
                            reward_values[-1] if len(reward_values) > 0 else 0
                        )
                        normalized_reward = (
                            (final_reward - reward_min) / reward_range
                            if reward_range > 0
                            else 0.5
                        )
                        color = magma(normalized_reward)[:3]
                        color_bgr = (
                            int(color[2] * 255),
                            int(color[1] * 255),
                            int(color[0] * 255),
                        )
                        cv2.circle(img, tuple(points[-1]), 8, color_bgr, -1)
    if len(image.shape) == 3 and image.shape[0] == 3:
        img = img.transpose(2, 0, 1)
    if image.max() <= 1.0:
        img = img.astype(np.float32) / 255.0
    return img


def init_zero_residual_weights(model):
    actor = model.policy.actor
    if hasattr(actor, "mu"):
        if isinstance(actor.mu, torch.nn.Linear):
            torch.nn.init.zeros_(actor.mu.weight)
            if actor.mu.bias is not None:
                torch.nn.init.zeros_(actor.mu.bias)
        elif isinstance(actor.mu, torch.nn.Sequential):
            for layer in actor.mu:
                if isinstance(layer, torch.nn.Linear):
                    torch.nn.init.zeros_(layer.weight)
                    if layer.bias is not None:
                        torch.nn.init.zeros_(layer.bias)
    return model


def collect_rollouts(model, env, num_rollouts, max_steps, log_data=False):
    success = []
    success_transitions = []
    failed_transitions = []
    for i in tqdm(range(num_rollouts), desc="Collecting rollouts"):
        obs = env.reset()
        trajectory = [[] for _ in range(env.num_envs)]
        reward_total = None
        is_success = np.zeros(env.num_envs, dtype=bool)
        for _ in range(max_steps):
            action, _ = model.predict(obs, deterministic=False)
            action *= 0.001
            env.step_async(action)
            next_obs, reward, done, info = env.step_wait()
            if log_data:
                model.replay_buffer.add(
                    obs=obs,
                    next_obs=next_obs,
                    action=action,
                    reward=reward,
                    done=done,
                    infos=info,
                )
            for k in range(env.num_envs):
                if not is_success[k]:
                    transition = dict(
                        obs=obs[k],
                        action=action[k],
                        reward=reward[k],
                        next_obs=next_obs[k],
                        done=done[k],
                    )
                    trajectory[k].append(transition)
                if (
                    k < len(info)
                    and "is_success" in info[k]
                    and "task" in info[k]["is_success"]
                ):
                    is_success[k] = is_success[k] | info[k]["is_success"]["task"]
            obs = next_obs
            if reward_total is None:
                reward_total = reward
            else:
                reward_total += reward
            if all(is_success):
                break
        success_flag = is_success
        print(f"Success flag: {success_flag}")
        for k in range(env.num_envs):
            if success_flag[k]:
                success_transitions.extend(trajectory[k])
            else:
                failed_transitions.extend(trajectory[k])
        success.append(np.mean(success_flag))
    if log_data:
        model.replay_buffer.final_offline_step()
    return np.mean(success), success_transitions, failed_transitions


class CustomWandbCallback(BaseCallback):
    def __init__(
        self,
        log_freq=1000,
        use_wandb=True,
        name=None,
        logging_env=None,
        eval_interval=5000,
        eval_episodes=20,
        verbose=0,
        max_steps=-1,
        eval_plots_dir=None,
    ):
        super().__init__(verbose)
        self.log_freq = log_freq
        self.episode_rewards = []
        self.episode_lengths = []
        self.use_wandb = use_wandb
        self.name = name
        self.logging_env = logging_env
        self.eval_episodes = eval_episodes
        self.eval_interval = eval_interval
        self.success_rate = 0
        self.success_count = 0
        self.max_steps = max_steps
        self.timesteps = 0
        self.total_episodes = 0
        self.eval_plots_dir = eval_plots_dir

    def _on_step(self):
        dones = self.locals["dones"]
        num_dones = np.sum(dones)
        rewards = self.locals["rewards"]
        for info in self.locals["infos"]:
            if "episode" in info:
                episode_length = info["episode"]["l"]
                episode_reward = info["episode"].get("r", 0.0)
                self.episode_lengths.append(episode_length)
                self.total_episodes += 1
                print(
                    f"Episode completed: length={episode_length}, reward={episode_reward:.3f} (total episodes: {self.total_episodes})"
                )
        rew = self.locals["rewards"]
        self.episode_rewards.append(np.mean(rew))
        self.success_count += num_dones
        for idx, info in enumerate(self.locals["infos"]):
            if dones[idx] and "is_success" in info and "task" in info["is_success"]:
                if info["is_success"]["task"]:
                    self.success_rate += 1
        self.timesteps += 1

        if self.n_calls % self.log_freq == 0:
            if len(self.episode_lengths) > 0:
                ep_len_mean = np.mean(self.episode_lengths)
                ep_rew_mean = (
                    np.mean(self.episode_rewards)
                    if len(self.episode_rewards) > 0
                    else 0.0
                )
                success_rate = self.success_rate / max(self.success_count, 1)
                if self.use_wandb:
                    wandb.log(
                        {
                            "train/ep_len_mean": ep_len_mean,
                            "train/success_rate": success_rate,
                            "train/ep_rew_mean": ep_rew_mean,
                            "train/timesteps": self.num_timesteps,
                            "train/ent_coef": self.locals[
                                "self"
                            ].logger.name_to_value.get("train/ent_coef", 0.0),
                            "train/actor_loss": self.locals[
                                "self"
                            ].logger.name_to_value.get("train/actor_loss", 0.0),
                            "train/critic_loss": self.locals[
                                "self"
                            ].logger.name_to_value.get("train/critic_loss", 0.0),
                            "train/ent_coef_loss": self.locals[
                                "self"
                            ].logger.name_to_value.get("train/ent_coef_loss", 0.0),
                        },
                        step=self.timesteps,
                    )
            self.episode_rewards = []
            self.episode_lengths = []
            self.success_rate = 0
            self.success_count = 0
        if self.timesteps % self.eval_interval == 0:
            self.evaluate(self.locals["self"], deterministic=False)
        return True

    def evaluate(self, agent, deterministic=False):
        if self.eval_episodes > 0:
            with torch.no_grad():
                success = []
                trajectories = []
                num_envs = self.logging_env.num_envs
                for i in tqdm(range(self.eval_episodes), desc="Evaluating"):
                    obs = self.logging_env.reset()
                    success_i = np.zeros(obs.shape[0])
                    if i < 2:
                        sim = None
                        try:
                            robocasa_wrapper = self.logging_env.venv.envs[0].env.env
                            base_env = robocasa_wrapper.env
                            current = base_env
                            depth = 0
                            while current is not None and depth < 10:
                                if hasattr(current, "sim"):
                                    sim = current.sim
                                    break
                                elif hasattr(current, "env"):
                                    current = current.env
                                    depth += 1
                                else:
                                    break
                        except RuntimeError:
                            raise
                        except Exception as e:
                            raise RuntimeError(
                                f"Episode {i}: Exception getting sim: {e}. Cannot project 3D to 2D for trajectory visualization."
                            )

                        initial_image = None
                        if sim is not None:
                            try:
                                initial_image = sim.render(
                                    height=512,
                                    width=512,
                                    camera_name="robot0_agentview_left",
                                )
                                if initial_image is not None:
                                    initial_image = initial_image[::-1]
                                    if (
                                        len(initial_image.shape) == 3
                                        and initial_image.shape[2] == 3
                                    ):
                                        initial_image = initial_image.transpose(2, 0, 1)
                            except Exception as e:
                                print(
                                    f"DEBUG: Episode {i}: Could not render initial frame at 512x512: {e}"
                                )
                                initial_image = None

                        traj_per_env = [
                            {
                                "obs": [obs[env_idx].copy()],
                                "action": [],
                                "pixel_points": [],
                                "initial_frame": initial_image.copy()
                                if initial_image is not None
                                else None,
                                "sim": sim,
                            }
                            for env_idx in range(num_envs)
                        ]

                    for t in range(self.max_steps):
                        action, _ = agent.predict(obs, deterministic=deterministic)

                        if i < 2:
                            for env_idx in range(num_envs):
                                traj_per_env[env_idx]["action"].append(
                                    action[env_idx].copy()
                                )

                        self.logging_env.step_async(action)
                        next_obs, reward, done, info = self.logging_env.step_wait()

                        if i < 2:
                            for env_idx in range(num_envs):
                                traj_per_env[env_idx]["obs"].append(
                                    next_obs[env_idx].copy()
                                )

                                if sim is not None:
                                    last_obs_dicts = self.logging_env.venv.get_attr(
                                        "last_obs_dict", indices=[env_idx]
                                    )
                                    if (
                                        last_obs_dicts
                                        and len(last_obs_dicts) > 0
                                        and last_obs_dicts[0] is not None
                                    ):
                                        if "robot0_eef_pos" in last_obs_dicts[0]:
                                            eef_pos = last_obs_dicts[0][
                                                "robot0_eef_pos"
                                            ]
                                            if len(eef_pos.shape) > 1:
                                                eef_pos = eef_pos[-1]

                                            if (
                                                traj_per_env[env_idx]["initial_frame"]
                                                is not None
                                            ):
                                                pos_2d = project_3d_to_2d(
                                                    sim,
                                                    eef_pos,
                                                    img_height=512,
                                                    img_width=512,
                                                )
                                                traj_per_env[env_idx][
                                                    "pixel_points"
                                                ].append(pos_2d)

                        obs = next_obs
                        for env_idx in range(len(info)):
                            if (
                                "is_success" in info[env_idx]
                                and "task" in info[env_idx]["is_success"]
                            ):
                                if info[env_idx]["is_success"]["task"]:
                                    success_i[env_idx] = 1

                    if i < 2:
                        for env_idx in range(num_envs):
                            traj = traj_per_env[env_idx]
                            traj["obs"] = np.array(traj["obs"])
                            traj["action"] = np.array(traj["action"])
                            trajectories.append(traj)
                            print(
                                f"DEBUG: Episode {i} env {env_idx}: obs shape={traj['obs'].shape}, action shape={traj['action'].shape}, pixel_points={len(traj['pixel_points'])}"
                            )

                    success.extend(success_i)

                if (
                    len(trajectories) > 0
                    and hasattr(agent, "classifier")
                    and agent.classifier is not None
                ):
                    print(
                        f"DEBUG: Processing {len(trajectories)} trajectories for visualization"
                    )
                    if self.eval_plots_dir is not None:
                        os.makedirs(self.eval_plots_dir, exist_ok=True)
                    device = next(agent.classifier.parameters()).device
                    print(f"DEBUG: Using device: {device}")

                    saved_count = 0
                    for traj_idx, traj in enumerate(trajectories):
                        if traj["initial_frame"] is None:
                            print(
                                f"DEBUG: Trajectory {traj_idx}: Skipping - no initial_frame"
                            )
                            continue

                        T = traj["action"].shape[0]
                        if T == 0:
                            print(
                                f"DEBUG: Trajectory {traj_idx}: Skipping - no actions"
                            )
                            continue

                        if len(traj["pixel_points"]) != T:
                            print(
                                f"DEBUG: Trajectory {traj_idx}: pixel_points length ({len(traj['pixel_points'])}) != action length ({T}), using min"
                            )

                        min_len = min(T, len(traj["pixel_points"]))
                        if min_len == 0:
                            print(
                                f"DEBUG: Trajectory {traj_idx}: Skipping - min_len is 0"
                            )
                            continue

                        rewards = []
                        for idx in range(min_len):
                            obs = traj["obs"][idx + 1]
                            act = traj["action"][idx]

                            if hasattr(agent.policy, "get_cached_transformer_inputs"):
                                obs_dict = (
                                    {"obs": obs} if isinstance(obs, np.ndarray) else obs
                                )
                                agent.policy(ob=obs_dict, goal=None)
                                encoded_obs = (
                                    agent.policy.get_cached_transformer_inputs()[0][-1]
                                )
                                if len(encoded_obs.shape) > 1:
                                    encoded_obs = encoded_obs.squeeze(0)
                                encoded_obs = encoded_obs.detach().cpu().numpy()
                            else:
                                encoded_obs = obs

                            obs_flat = np.array(encoded_obs).flatten()
                            act_flat = np.array(act).flatten()

                            obs_tensor = (
                                torch.from_numpy(obs_flat)
                                .to(device)
                                .float()
                                .unsqueeze(0)
                            )
                            act_tensor = (
                                torch.from_numpy(act_flat)
                                .to(device)
                                .float()
                                .unsqueeze(0)
                            )

                            if idx == 0:
                                print(
                                    f"DEBUG: Trajectory {traj_idx} step {idx}: encoded_obs shape={obs_flat.shape}, act shape={act_flat.shape}, obs_tensor shape={obs_tensor.shape}, act_tensor shape={act_tensor.shape}"
                                )

                            with torch.no_grad():
                                reward = agent.classifier.rewards(
                                    obs_tensor, act_tensor
                                ).item()
                            rewards.append(reward)

                        print(
                            f"DEBUG: Trajectory {traj_idx}: Computed {len(rewards)} rewards, range: [{min(rewards):.4f}, {max(rewards):.4f}]"
                        )

                        if len(rewards) > 0 and len(traj["pixel_points"]) > 0:
                            vis_image = draw_trajectory_with_rewards(
                                traj["initial_frame"],
                                traj["pixel_points"][: len(rewards)],
                                rewards,
                            )

                            if self.eval_plots_dir is not None:
                                filename = os.path.join(
                                    self.eval_plots_dir,
                                    f"eval_traj_{self.timesteps}_{traj_idx}.png",
                                )
                            else:
                                filename = f"media_shaped_visualization_new_randomized/eval_traj_{self.timesteps}_{traj_idx}.png"
                            if len(vis_image.shape) == 3 and vis_image.shape[0] == 3:
                                save_img = vis_image.transpose(1, 2, 0)
                            else:
                                save_img = vis_image
                            if save_img.max() <= 1.0:
                                save_img = (save_img * 255).astype(np.uint8)
                            else:
                                save_img = save_img.astype(np.uint8)
                            imageio.imwrite(filename, save_img)
                            print(f"DEBUG: Saved trajectory {traj_idx} to {filename}")
                            saved_count += 1
                        else:
                            print(
                                f"DEBUG: Trajectory {traj_idx}: Skipping visualization - rewards={len(rewards)}, pixel_points={len(traj['pixel_points'])}"
                            )

                    print(f"DEBUG: Saved {saved_count} trajectory visualizations")
                else:
                    print(
                        f"DEBUG: Skipping visualization - trajectories={len(trajectories)}, has_classifier={hasattr(agent, 'classifier') if hasattr(agent, 'classifier') else False}, classifier_not_none={agent.classifier is not None if hasattr(agent, 'classifier') else False}"
                    )

                success_rate = np.mean(success)
                if self.use_wandb:
                    if deterministic:
                        wandb.log(
                            {"eval/success_rate_deterministic": success_rate},
                            step=self.timesteps,
                        )
                    else:
                        wandb.log(
                            {"eval/success_rate": success_rate}, step=self.timesteps
                        )


def main(args):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.use_wandb:
        wandb.init(
            project="robocasa_residual",
            name=args.name,
            monitor_gym=True,
            group="robocasa-residual",
            save_code=True,
            config=vars(args),
        )

    num_env = args.num_env
    with open(CONFIG_PATH, "r") as f:
        ext_cfg = json.load(f)
    config = config_factory(ext_cfg["algo_name"])
    with config.values_unlocked():
        config.update(ext_cfg)
    config.lock()
    ObsUtils.initialize_obs_utils_with_config(config)
    dataset_path = os.path.expanduser(config.train.data[0]["path"])
    ds_format = config.train.data_format
    env_meta = FileUtils.get_env_metadata_from_dataset(
        dataset_path=dataset_path, ds_format=ds_format
    )
    if args.lang is not None:
        env_meta["env_lang"] = args.lang

    if "env_kwargs" not in env_meta:
        env_meta["env_kwargs"] = {}
    env_meta["env_kwargs"]["hard_reset"] = False

    from robomimic.utils.script_utils import deep_update

    deep_update(env_meta, config.experiment.env_meta_update_dict)

    shape_meta = FileUtils.get_shape_metadata_from_dataset(
        dataset_path=dataset_path,
        action_keys=config.train.action_keys,
        all_obs_keys=config.all_obs_keys,
        ds_format=ds_format,
        verbose=False,
    )
    max_steps = int(MAX_STEPS)
    train_seed = args.seed
    use_image_obs = shape_meta["use_images"]
    env_meta_copy = env_meta.copy() if isinstance(env_meta, dict) else dict(env_meta)
    shape_meta_copy = (
        shape_meta.copy() if isinstance(shape_meta, dict) else dict(shape_meta)
    )

    def make_env():
        with open(CONFIG_PATH, "r") as f:
            ext_cfg = json.load(f)
        subprocess_config = config_factory(ext_cfg["algo_name"])
        with subprocess_config.values_unlocked():
            subprocess_config.update(ext_cfg)
        subprocess_config.lock()
        ObsUtils.initialize_obs_utils_with_config(subprocess_config)
        env_kwargs = dict(
            env_meta=env_meta_copy,
            env_name=env_meta_copy["env_name"],
            render=False,
            render_offscreen=False,
            use_image_obs=use_image_obs,
            seed=train_seed * 1000,
        )
        base_env = EnvUtils.create_env_from_metadata(**env_kwargs)
        base_env = EnvUtils.wrap_env_from_config(base_env, config=subprocess_config)
        gym_env = RobocasaGymEnvWrapper(base_env)
        gym_env = TimeLimit(gym_env, max_episode_steps=max_steps)
        return gym_env

    if num_env > 1:
        vec_env = make_vec_env(make_env, n_envs=num_env, vec_env_cls=SubprocVecEnv)
    else:
        vec_env = make_vec_env(make_env, n_envs=num_env, vec_env_cls=DummyVecEnv)

    base_dir = f"/home/raymond112514/robocasa/robomimic/visualizations/{args.save_name}"
    videos_dir = os.path.join(base_dir, "videos")
    eval_plots_dir = os.path.join(base_dir, "eval_plots")
    os.makedirs(videos_dir, exist_ok=True)
    os.makedirs(eval_plots_dir, exist_ok=True)

    vec_env = VecMonitor(vec_env)
    env = PolicyEnvWrapper(
        env=vec_env,
        checkpoint_path=CHECKPOINT_PATH,
        config_path=CONFIG_PATH,
        num_env=num_env,
        residual_scale=args.residual_scale,
        videos_dir=videos_dir,
    )

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    classifier = Classifier(obs_dim=220, action_dim=12).to(device)
    label_buffer = LabelBuffer(obs_dim=220, act_dim=12)

    if args.activation == "tanh":
        activation_fn = torch.nn.Tanh
    elif args.activation == "relu":
        activation_fn = torch.nn.ReLU
    elif args.activation == "silu":
        activation_fn = torch.nn.SiLU
    post_linear_modules = None
    if args.use_layer_norm > 0:
        post_linear_modules = [torch.nn.LayerNorm for _ in range(args.use_layer_norm)]

        policy_kwargs = dict(
            net_arch=dict(pi=args.net_arch, qf=args.net_arch),
            activation_fn=activation_fn,
            log_std_init=-4.0,
            post_linear_modules=post_linear_modules,
            n_critics=args.n_critics,
            standard_gauss_init=args.standard_gauss_init,
        )
        replay_buffer_kwargs = dict(
            offline_mix_ratio=args.offline_mix_ratio,
        )

        if args.ep_train_freq:
            train_freq = (args.train_freq, "episode")
        else:
            train_freq = args.train_freq

        model = SAC(
            "MlpPolicy",
            env,
            learning_rate=args.lr,
            buffer_size=4000000,
            learning_starts=1,
            batch_size=args.batch_size,
            tau=args.tau,
            gamma=args.discount,
            train_freq=train_freq,
            gradient_steps=args.utd,
            action_noise=None,
            optimize_memory_usage=False,
            ent_coef="auto" if args.ent_coef == -1 else args.ent_coef,
            target_update_interval=1,
            target_entropy="auto" if args.target_ent == -1 else args.target_ent,
            use_sde=False,
            sde_sample_freq=-1,
            tensorboard_log=f"./logs/sac_robocasa/",
            verbose=1,
            policy_kwargs=policy_kwargs,
            replay_buffer_kwargs=replay_buffer_kwargs,
            classifier=classifier,
            label_buffer=label_buffer,
            shaping_type="default",
            reward_type="classifier",
            shaping_weight=args.reward_scale,
            device=device,
        )
        model = init_zero_residual_weights(model)

    eval_num_env = 4
    eval_vec_env = make_vec_env(make_env, n_envs=eval_num_env, vec_env_cls=DummyVecEnv)

    eval_vec_env = VecMonitor(eval_vec_env)
    eval_env = PolicyEnvWrapper(
        env=eval_vec_env,
        checkpoint_path=CHECKPOINT_PATH,
        config_path=CONFIG_PATH,
        num_env=eval_num_env,
        residual_scale=args.residual_scale,
        videos_dir=videos_dir,
    )

    logging_callback = CustomWandbCallback(
        log_freq=1000,
        use_wandb=args.use_wandb,
        name=args.name if len(args.name) > 0 else None,
        logging_env=eval_env,
        max_steps=max_steps,
        eval_plots_dir=eval_plots_dir,
    )
    logging_callback.evaluate(model)
    print("Evaluated model")

    rollout_success_rate, success_transitions, failed_transitions = collect_rollouts(
        model, env, args.init_rollouts, max_steps, log_data=True
    )
    if args.use_wandb:
        wandb.log({"eval/rollout_success_rate": rollout_success_rate})

    # Add success and failed transitions to label buffer
    for data in success_transitions:
        obs = data["obs"]
        action = data["action"]
        action = action.reshape(-1)
        label_buffer.add(obs, action, 1)

    for data in failed_transitions:
        obs = data["obs"]
        action = data["action"]
        action = action.reshape(-1)
        label_buffer.add(obs, action, 0)

    # Pretrain classifier
    print("Pretraining classifier...")
    for step in range(500):
        obs, action, label = label_buffer.sample(256)
        obs = torch.from_numpy(obs).to(device).float()
        action = torch.from_numpy(action).to(device).float()
        label = torch.from_numpy(label).to(device).float()
        loss = classifier.update(obs, action, label)
        if step % 100 == 0:
            print(f"Classifier pretrain step {step}, Loss: {loss}")

    callbacks = [logging_callback]
    model.learn(total_timesteps=1000000, callback=callbacks, reset_num_timesteps=True)

    env.close()
    eval_env.close()
    if args.use_wandb:
        wandb.finish()


def parse_args():
    parser = argparse.ArgumentParser(description="Robocasa Residual Policy Training")
    parser.add_argument("--name", type=str, default="", help="Name of the run")
    parser.add_argument(
        "--use_wandb", action="store_true", help="Use wandb for logging"
    )
    parser.add_argument(
        "--lang",
        type=str,
        default="pick the banana from the counter and place it in the cabinet",
        help="Language instruction for the task",
    )
    parser.add_argument(
        "--num_env", type=int, default=4, help="Number of parallel environments"
    )
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--tau", type=float, default=0.005, help="Target update rate")
    parser.add_argument("--train_freq", type=int, default=2, help="Update frequency")
    parser.add_argument(
        "--ep_train_freq", action="store_true", help="Train frequency in episodes"
    )
    parser.add_argument("--utd", type=int, default=20, help="Gradient steps per update")
    parser.add_argument(
        "--activation", type=str, default="tanh", help="Activation function"
    )
    parser.add_argument(
        "--use_layer_norm", type=int, default=1, help="Number of layer norm modules"
    )
    parser.add_argument("--net_arch", type=int, nargs="+", default=[1024, 1024, 1024])
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--ent_coef", type=float, default=-1)
    parser.add_argument("--target_ent", type=float, default=0)
    parser.add_argument(
        "--init_rollouts",
        type=int,
        default=20,
        help="Initial rollouts for replay buffer",
    )
    parser.add_argument(
        "--offline_mix_ratio", type=float, default=-1, help="Offline data mix ratio"
    )
    parser.add_argument(
        "--n_critics", type=int, default=2, help="Number of critic networks"
    )
    parser.add_argument(
        "--standard_gauss_init",
        action="store_true",
        help="Standard gaussian initialization",
    )
    parser.add_argument(
        "--residual_scale",
        type=float,
        default=0.1,
        help="Scale factor for residual actions",
    )
    parser.add_argument(
        "--reward_scale",
        type=float,
        default=0.1,
        help="Reward scale for classifier shaping",
    )
    parser.add_argument(
        "--save_name",
        type=str,
        default="run_name",
        help="Path to save the visualizations",
    )
    parser.add_argument(
        "--seed", type=int, default=123, help="Seed for the random number generator"
    )
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args()
    main(args)
