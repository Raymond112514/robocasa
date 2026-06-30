import argparse
import json
import numpy as np
import os
import sys
import time
import traceback
import pickle
from collections import OrderedDict
from copy import deepcopy

import torch
import imageio

import robomimic.utils.train_utils as TrainUtils
import robomimic.utils.torch_utils as TorchUtils
import robomimic.utils.tensor_utils as TensorUtils
import robomimic.utils.obs_utils as ObsUtils
import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.lang_utils as LangUtils
from robomimic.config import config_factory
from robomimic.algo import algo_factory, RolloutPolicy
from robomimic.envs.env_base import EnvBase
from robomimic.envs.wrappers import EnvWrapper

import sys

sys.path.insert(0, "/global/home/users/r112358/robocasa/robomimic/stable_baselines3")
from stable_baselines3.common.vec_env import VecEnvWrapper
import gymnasium
from gymnasium import spaces


class RobocasaGymEnvWrapper(gymnasium.Env):
    def __init__(self, env):
        super().__init__()
        self.env = env
        ac_dim = env.action_dimension
        self.action_space = spaces.Box(
            low=-np.inf * np.ones(ac_dim),
            high=np.inf * np.ones(ac_dim),
            dtype=np.float32,
        )
        obs_dim = sum([np.prod(v.shape) for v in self.env.reset().values()])
        self.observation_space = spaces.Box(
            low=-np.inf * np.ones(obs_dim),
            high=np.inf * np.ones(obs_dim),
            dtype=np.float32,
        )
        self.last_obs_dict = None

    def reset(self, seed=None, options=None):
        obs_dict = self.env.reset()
        self.last_obs_dict = obs_dict.copy()
        return self.flatten(obs_dict), {}

    def step(self, action):
        obs_dict, reward, done, info = self.env.step(action)
        self.last_obs_dict = obs_dict.copy()
        reward = 1.0 if info["is_success"]["task"] else 0.0
        reward -= 1.0
        if not done and "is_success" in info and "task" in info["is_success"]:
            if info["is_success"]["task"]:
                done = True
        return self.flatten(obs_dict), reward, done, False, info

    def flatten(self, obs_dict):
        flat_parts = []
        for v in obs_dict.values():
            arr = np.asarray(v)
            flat_parts.append(arr.flatten())
        if len(flat_parts) == 0:
            return np.array([])
        return np.concatenate(flat_parts)

    def render(self):
        return

    def close(self):
        return


class PolicyEnvWrapper(VecEnvWrapper):
    def __init__(
        self,
        env,
        checkpoint_path,
        config_path,
        num_env=1,
        residual_scale=0.1,
        lang="pick the banana from the counter and place it in the cabinet",
        videos_dir=None,
    ):
        super().__init__(env)
        self.residual_scale = residual_scale
        self.num_env = num_env
        self.lang = lang
        self.videos_dir = videos_dir
        self.video_counter = 0

        self.observation_space = spaces.Box(
            low=-np.inf * np.ones(220), high=np.inf * np.ones(220), dtype=np.float32
        )
        with open(config_path, "r") as f:
            ext_cfg = json.load(f)
        config = config_factory(ext_cfg["algo_name"])
        with config.values_unlocked():
            config.update(ext_cfg)
        config.lock()

        device = TorchUtils.get_torch_device(try_to_use_cuda=config.train.cuda)
        ObsUtils.initialize_obs_utils_with_config(config)

        dataset_path = os.path.expanduser(config.train.data[0]["path"])
        ds_format = config.train.data_format
        shape_meta = FileUtils.get_shape_metadata_from_dataset(
            dataset_path=dataset_path,
            action_keys=config.train.action_keys,
            all_obs_keys=config.all_obs_keys,
            ds_format=ds_format,
            verbose=False,
        )

        model = algo_factory(
            algo_name=config.algo_name,
            config=config,
            obs_key_shapes=shape_meta["all_shapes"],
            ac_dim=shape_meta["ac_dim"],
            device=device,
        )

        ckpt_dict = FileUtils.maybe_dict_from_checkpoint(ckpt_path=checkpoint_path)
        model.deserialize(ckpt_dict["model"])

        # Create ONE shared lang encoder for trainset and all policies (saves ~15GB memory)
        shared_lang_encoder = LangUtils.LangEncoder(device=device)
        trainset, _ = TrainUtils.load_data_for_training(
            config, obs_keys=shape_meta["all_obs_keys"], lang_encoder=shared_lang_encoder
        )

        obs_normalization_stats = None
        if config.train.hdf5_normalize_obs:
            obs_normalization_stats = trainset.get_obs_normalization_stats()

        action_normalization_stats = trainset.get_action_normalization_stats()

        self.policies = []
        for env_idx in range(num_env):
            policy_model = algo_factory(
                algo_name=config.algo_name,
                config=config,
                obs_key_shapes=shape_meta["all_shapes"],
                ac_dim=shape_meta["ac_dim"],
                device=device,
            )
            policy_model.deserialize(ckpt_dict["model"])

            # Reuse shared lang encoder instead of creating a new one for each policy
            # Safe to share since it's inference-only and all policies use the same language
            policy = RolloutPolicy(
                policy_model,
                obs_normalization_stats=obs_normalization_stats,
                action_normalization_stats=action_normalization_stats,
                lang_encoder=shared_lang_encoder,
            )
            self.policies.append(policy)

        self.policy = self.policies[0] if len(self.policies) > 0 else None
        self.device = device
        self.ac_dim = shape_meta["ac_dim"]
        self.action_space = spaces.Box(
            low=-1.0 * np.ones(self.ac_dim),
            high=1.0 * np.ones(self.ac_dim),
            dtype=np.float32,
        )
        self.base_actions = None
        self.encoded_obs = None
        self.obs_dicts = [None] * num_env
        self.encoded_obs_dim = None
        self._is_subproc = hasattr(self.venv, "remotes") and hasattr(
            self.venv, "processes"
        )
        self.frames = [[] for _ in range(num_env)]
        self.is_success = np.array([False] * num_env)

    def get_base_action_flat(self):
        if self.base_actions is None:
            return None
        return np.asarray(self.base_actions, dtype=np.float32)

    def step_async(self, residual_actions):
        final_actions = self.base_actions + self.residual_scale * residual_actions
        self.venv.step_async(final_actions)

    def step_wait(self):
        next_obs, rewards, dones, infos = self.venv.step_wait()
        last_obs_dicts = self.venv.get_attr("last_obs_dict", indices=None)
        self.is_success = self.is_success | (rewards == 0.0)

        # Only store frames if videos_dir is set (saves memory)
        if self.videos_dir is not None:
            for env_idx in range(self.num_env):
                self.frames[env_idx].append(
                    last_obs_dicts[env_idx]["robot0_agentview_left_image"][-1]
                )

        for env_idx in range(self.num_env):
            if dones[env_idx] and env_idx < len(infos) and self.encoded_obs is not None:
                prev_encoded = torch.tensor(
                    self.encoded_obs[env_idx], device=self.device, dtype=torch.float32
                )
                prev_base_action = torch.tensor(
                    self.base_actions[env_idx], device=self.device, dtype=torch.float32
                )
                terminal_obs_vec = torch.cat(
                    [prev_encoded, prev_base_action], dim=0
                ).cpu().numpy()
                infos[env_idx]["terminal_observation"] = terminal_obs_vec

        obs_with_base_actions = []
        for env_idx in range(self.num_env):
            policy = self.policies[env_idx]
            lang = self.lang

            if env_idx < len(last_obs_dicts) and last_obs_dicts[env_idx] is not None:
                obs_dict = last_obs_dicts[env_idx]  # s_{t+1} (or s_0 of new ep if done)
            else:
                obs_dict = self.obs_dicts[env_idx]

            if dones[env_idx]:
                policy.start_episode(lang=lang)
            if obs_dict is not None:
                base_action = policy(ob=obs_dict, goal=None)  # a_{t+1} from s_{t+1}
                encoded_obs = policy.get_cached_transformer_inputs()[0][
                    -1
                ]  # encoded s_{t+1}
                if len(encoded_obs.shape) > 1:
                    encoded_obs = encoded_obs.squeeze(0)
            else:
                base_action = np.zeros(self.ac_dim)
                encoded_obs = torch.zeros(1, device=self.device)

            base_action_tensor = torch.tensor(
                base_action, device=self.device, dtype=torch.float32
            )
            obs_with_base_action = torch.cat([encoded_obs, base_action_tensor], dim=0)
            obs_with_base_actions.append(obs_with_base_action.detach().cpu().numpy())

            self.base_actions[env_idx] = base_action
            self.encoded_obs[env_idx] = encoded_obs.detach().cpu().numpy()
            if obs_dict is not None:
                self.obs_dicts[env_idx] = obs_dict

        return np.array(obs_with_base_actions), rewards, dones, infos

    def reset(self):
        self.save_frames()
        self.frames = [[] for _ in range(self.num_env)]
        self.is_success = np.array([False] * self.num_env)
        obs = self.venv.reset()
        last_obs_dicts = self.venv.get_attr("last_obs_dict", indices=None)
        # Only store frames if videos_dir is set (saves memory)
        if self.videos_dir is not None:
            for env_idx in range(self.num_env):
                self.frames[env_idx].append(
                    last_obs_dicts[env_idx]["robot0_agentview_left_image"][-1]
                )

        obs_with_base_actions = []
        self.base_actions = []
        self.encoded_obs = []

        for env_idx in range(self.num_env):
            policy = self.policies[env_idx]
            lang = self.lang
            policy.start_episode(lang=lang)
            if env_idx < len(last_obs_dicts) and last_obs_dicts[env_idx] is not None:
                obs_dict = last_obs_dicts[env_idx]

            base_action = policy(ob=obs_dict, goal=None)
            encoded_obs = policy.get_cached_transformer_inputs()[0][-1]
            if len(encoded_obs.shape) > 1:
                encoded_obs = encoded_obs.squeeze(0)
            base_action_tensor = torch.tensor(
                base_action, device=self.device, dtype=torch.float32
            )
            obs_with_base_action = torch.cat([encoded_obs, base_action_tensor], dim=0)
            obs_with_base_actions.append(obs_with_base_action.detach().cpu().numpy())

            self.base_actions.append(base_action)
            self.encoded_obs.append(encoded_obs.detach().cpu().numpy())
            self.obs_dicts[env_idx] = obs_dict

        self.base_actions = np.array(self.base_actions)
        self.encoded_obs = np.array(self.encoded_obs)

        return np.array(obs_with_base_actions)

    def save_frames(self):
        if self.videos_dir is None:
            return
        os.makedirs(self.videos_dir, exist_ok=True)
        for env_idx in range(self.num_env):
            if len(self.frames[env_idx]) > 0:
                success = "success" if self.is_success[env_idx] else "failure"
                video_idx = self.get_idx()
                filename = os.path.join(
                    self.videos_dir, f"frame_{video_idx}_{success}.mp4"
                )
                frames = np.array(self.frames[env_idx])
                frames = frames.transpose(0, 2, 3, 1) * 255.0
                frames = frames.astype(np.uint8)
                imageio.mimsave(filename, frames, fps=30)

    def get_idx(self):
        idx = [
            int(file.split("_")[1])
            for file in os.listdir(self.videos_dir)
            if file.endswith(".mp4")
        ]
        return (max(idx) + 1) % 200 if idx else 0

