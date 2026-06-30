import os

if "SLURM_STEP_GPUS" in os.environ:
    os.environ["EGL_DEVICE_ID"] = os.environ["SLURM_STEP_GPUS"]
    os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"

import argparse
import json
import sys

import numpy as np
import torch
import wandb
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, os.path.join(REPO_ROOT, "stable_baselines3"))
sys.path.insert(1, REPO_ROOT)

from gymnasium.wrappers import TimeLimit
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.obs_utils as ObsUtils
from robomimic.config import config_factory
from robomimic.utils.action_eigenspace import (
    fit_action_basis,
    load_action_basis,
    resolve_offline_basis_path,
    save_action_basis,
)
from robocasa_wrapper import RobocasaGymEnvWrapper
from robocasa_wrapper_basis import PolicyBasisEnvWrapper

MAX_STEPS = 500

WEIGHTS_DIR = "/home/raymond112514/robocasa/robocasa_weights"
DEFAULT_CHECKPOINT_PATH = os.path.join(WEIGHTS_DIR, "model_epoch_1000.pth")
DEFAULT_CONFIG_PATH = os.path.join(WEIGHTS_DIR, "tomato.json")
DEFAULT_TENSORBOARD_LOG = "/home/raymond112514/robocasa/logs/sac_robocasa_basis/"
DEFAULT_SCRATCH_DIR = "/home/raymond112514/robocasa"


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


def collect_rollouts(
    model,
    env,
    num_rollouts,
    max_steps,
    log_data=False,
    collect_base_actions=False,
):
    success = []
    base_actions = []
    for i in tqdm(range(num_rollouts), desc="Collecting rollouts"):
        obs = env.reset()
        is_success = np.zeros(env.num_envs, dtype=bool)
        for _ in range(max_steps):
            if collect_base_actions:
                base = env.get_base_action_flat()
                if base is not None:
                    base_actions.append(base)
            action, _ = model.predict(obs, deterministic=False)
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
                if (
                    k < len(info)
                    and "is_success" in info[k]
                    and "task" in info[k]["is_success"]
                ):
                    is_success[k] = is_success[k] | info[k]["is_success"]["task"]
            obs = next_obs
            if all(is_success):
                break
        print(f"Success flag: {is_success}")
        success.append(np.mean(is_success))
    if log_data:
        model.replay_buffer.final_offline_step()
    if collect_base_actions:
        return np.mean(success), np.concatenate(base_actions, axis=0)
    return np.mean(success)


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
        self.residual_to_base_ratios = []
        self.max_steps = max_steps
        self.timesteps = 0
        self.total_episodes = 0

    def _on_step(self):
        dones = self.locals["dones"]
        num_dones = np.sum(dones)
        for info in self.locals["infos"]:
            if "episode" in info:
                episode_length = info["episode"]["l"]
                episode_reward = info["episode"].get("r", 0.0)
                self.episode_lengths.append(episode_length)
                self.total_episodes += 1
                print(
                    f"Episode completed: length={episode_length}, "
                    f"reward={episode_reward:.3f} "
                    f"(total episodes: {self.total_episodes})"
                )
            if "residual_to_base_ratio" in info:
                self.residual_to_base_ratios.append(info["residual_to_base_ratio"])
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
                    log_dict = {
                        "train/ep_len_mean": ep_len_mean,
                        "train/success_rate": success_rate,
                        "train/ep_rew_mean": ep_rew_mean,
                        "train/timesteps": self.num_timesteps,
                        "train/ent_coef": self.locals["self"].logger.name_to_value.get(
                            "train/ent_coef", 0.0
                        ),
                        "train/actor_loss": self.locals["self"].logger.name_to_value.get(
                            "train/actor_loss", 0.0
                        ),
                        "train/critic_loss": self.locals["self"].logger.name_to_value.get(
                            "train/critic_loss", 0.0
                        ),
                        "train/ent_coef_loss": self.locals[
                            "self"
                        ].logger.name_to_value.get("train/ent_coef_loss", 0.0),
                    }
                    if self.residual_to_base_ratios:
                        log_dict["train/residual_to_base_ratio"] = np.mean(
                            self.residual_to_base_ratios
                        )
                    wandb.log(log_dict, step=self.timesteps)
            self.episode_rewards = []
            self.episode_lengths = []
            self.success_rate = 0
            self.success_count = 0
            self.residual_to_base_ratios = []
        if self.timesteps % self.eval_interval == 0:
            self.evaluate(self.locals["self"], deterministic=False)
        return True

    def evaluate(self, agent, deterministic=False):
        if self.eval_episodes > 0:
            with torch.no_grad():
                success = []
                for i in tqdm(range(self.eval_episodes), desc="Evaluating"):
                    obs = self.logging_env.reset()
                    success_i = np.zeros(obs.shape[0])
                    for _ in range(self.max_steps):
                        action, _ = agent.predict(obs, deterministic=deterministic)
                        self.logging_env.step_async(action)
                        next_obs, reward, done, info = self.logging_env.step_wait()
                        obs = next_obs
                        for env_idx in range(len(info)):
                            if (
                                "is_success" in info[env_idx]
                                and "task" in info[env_idx]["is_success"]
                            ):
                                if info[env_idx]["is_success"]["task"]:
                                    success_i[env_idx] = 1
                    success.extend(success_i)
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


def load_training_config(config_path):
    with open(config_path, "r") as f:
        ext_cfg = json.load(f)
    config = config_factory(ext_cfg["algo_name"])
    with config.values_unlocked():
        config.update(ext_cfg)
    config.lock()
    return config


def build_env(
    config,
    env_meta,
    use_image_obs,
    train_seed,
    max_steps,
    num_env,
    args,
    videos_dir=None,
):
    env_meta_copy = env_meta.copy() if isinstance(env_meta, dict) else dict(env_meta)

    def make_env():
        subprocess_config = load_training_config(args.config_path)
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
        return TimeLimit(gym_env, max_episode_steps=max_steps)

    if num_env > 1:
        vec_env = make_vec_env(make_env, n_envs=num_env, vec_env_cls=SubprocVecEnv)
    else:
        vec_env = make_vec_env(make_env, n_envs=num_env, vec_env_cls=DummyVecEnv)

    vec_env = VecMonitor(vec_env)
    return PolicyBasisEnvWrapper(
        env=vec_env,
        checkpoint_path=args.checkpoint_path,
        config_path=args.config_path,
        num_env=num_env,
        basis_scale=args.basis_scale,
        lang=args.lang,
        videos_dir=videos_dir,
        n_basis=args.n_basis,
        action_mag=args.action_mag,
    )


def build_model(env, args, device):
    if args.activation == "tanh":
        activation_fn = torch.nn.Tanh
    elif args.activation == "relu":
        activation_fn = torch.nn.ReLU
    elif args.activation == "silu":
        activation_fn = torch.nn.SiLU
    else:
        raise ValueError(f"Unsupported activation: {args.activation}")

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
    replay_buffer_kwargs = dict(offline_mix_ratio=args.offline_mix_ratio)
    train_freq = (args.train_freq, "episode") if args.ep_train_freq else args.train_freq

    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=args.lr,
        buffer_size=4_000_000,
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
        tensorboard_log=args.tensorboard_log,
        verbose=1,
        policy_kwargs=policy_kwargs,
        replay_buffer_kwargs=replay_buffer_kwargs,
        device=device,
    )
    return init_zero_residual_weights(model)


def main(args):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.use_wandb:
        wandb.init(
            project="robocasa_residual_basis",
            name=args.name or None,
            monitor_gym=True,
            group="basis",
            save_code=True,
            config=vars(args),
            dir=args.scratch_dir,
        )

    config = load_training_config(args.config_path)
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
    use_image_obs = shape_meta["use_images"]
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    base_dir = os.path.join(args.scratch_dir, "visualizations", args.save_name)
    videos_dir = os.path.join(base_dir, "videos")
    os.makedirs(videos_dir, exist_ok=True)

    env = build_env(
        config,
        env_meta,
        use_image_obs,
        args.seed,
        max_steps,
        args.num_env,
        args,
        videos_dir=videos_dir,
    )
    eval_num_env = 4
    eval_env = build_env(
        config,
        env_meta,
        use_image_obs,
        args.seed,
        max_steps,
        eval_num_env,
        args,
        videos_dir=videos_dir,
    )

    model = build_model(env, args, device)

    if args.init_rollouts <= 0:
        raise ValueError("init_rollouts must be > 0 to seed the replay buffer")

    use_offline_basis = (
        args.use_offline_basis or args.offline_basis_path or args.offline_basis_dir
    )
    if use_offline_basis:
        if args.offline_basis_path:
            basis_path = args.offline_basis_path
        elif args.offline_basis_dir:
            basis_path = resolve_offline_basis_path(
                args.offline_basis_dir,
                env.ac_dim,
                suite=args.basis_suite,
            )
        else:
            raise ValueError(
                "use_offline_basis requires --offline_basis_path or --offline_basis_dir"
            )
        V, explained_ratio = load_action_basis(basis_path, n_basis=args.n_basis)
        if V.shape[0] != env.ac_dim:
            raise ValueError(
                f"Offline basis feature dim {V.shape[0]} != action dim {env.ac_dim}"
            )
        print(f"Loaded offline basis from {basis_path} (shape {V.shape})")
        env.set_basis(V)
        eval_env.set_basis(V)
        init_success_rate = collect_rollouts(
            model,
            env,
            args.init_rollouts,
            max_steps=max_steps,
            log_data=True,
            collect_base_actions=False,
        )
    else:
        init_success_rate, base_actions = collect_rollouts(
            model,
            env,
            args.init_rollouts,
            max_steps=max_steps,
            log_data=True,
            collect_base_actions=True,
        )
        V, explained_ratio = fit_action_basis(base_actions, args.n_basis)
        env.set_basis(V)
        eval_env.set_basis(V)
        if args.basis_save_path:
            save_action_basis(
                args.basis_save_path,
                V,
                explained_ratio,
                source="rollout",
                n_rollouts=args.init_rollouts,
            )
            print(f"Saved fitted basis to {args.basis_save_path}")

    if args.use_wandb:
        wandb.log(
            {
                "train/init_rollout_success_rate": init_success_rate,
                "train/buffer_size": model.replay_buffer.size(),
                "basis/source": "offline" if use_offline_basis else "rollout",
                "basis/total_explained_variance": float(explained_ratio.sum()),
                **{
                    f"basis/pc_{i}_explained_variance": float(ratio)
                    for i, ratio in enumerate(explained_ratio)
                },
            }
        )

    logging_callback = CustomWandbCallback(
        log_freq=1000,
        use_wandb=args.use_wandb,
        name=args.name if len(args.name) > 0 else None,
        logging_env=eval_env,
        max_steps=max_steps,
    )
    logging_callback.evaluate(model)
    print("Evaluated model")

    model.learn(
        total_timesteps=args.total_timesteps,
        callback=[logging_callback],
        reset_num_timesteps=True,
    )

    env.close()
    eval_env.close()
    if args.use_wandb:
        wandb.finish()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Robocasa Eigenbasis Residual Policy Training"
    )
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
    parser.add_argument("--total_timesteps", type=int, default=1_000_000)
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
        help="Initial rollouts to fit basis and seed replay buffer",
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
        "--n_basis",
        type=int,
        default=8,
        help="Number of PCA basis vectors for residual actions",
    )
    parser.add_argument(
        "--basis_scale",
        type=float,
        default=0.1,
        help="Scale factor lambda for basis residual",
    )
    parser.add_argument(
        "--action_mag",
        type=int,
        default=20,
        help="Maximum magnitude for basis coefficients",
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default=DEFAULT_CHECKPOINT_PATH,
        help="Path to pretrained base policy checkpoint",
    )
    parser.add_argument(
        "--config_path",
        type=str,
        default=DEFAULT_CONFIG_PATH,
        help="Path to base policy config JSON",
    )
    parser.add_argument(
        "--tensorboard_log",
        type=str,
        default=DEFAULT_TENSORBOARD_LOG,
        help="TensorBoard log directory",
    )
    parser.add_argument(
        "--scratch_dir",
        type=str,
        default=DEFAULT_SCRATCH_DIR,
        help="Scratch directory for logs and visualizations",
    )
    parser.add_argument(
        "--save_name",
        type=str,
        default="run_name",
        help="Path suffix for visualizations",
    )
    parser.add_argument(
        "--seed", type=int, default=123, help="Seed for the random number generator"
    )
    parser.add_argument(
        "--basis_save_path",
        type=str,
        default="",
        help="Optional path to save rollout-fitted basis (.npz)",
    )
    parser.add_argument(
        "--use_offline_basis",
        action="store_true",
        help="Load a precomputed basis instead of fitting from rollouts",
    )
    parser.add_argument(
        "--offline_basis_path",
        type=str,
        default="",
        help="Path to offline basis .npz",
    )
    parser.add_argument(
        "--offline_basis_dir",
        type=str,
        default="",
        help="Directory containing <suite>_k<ac_dim>.npz basis files",
    )
    parser.add_argument(
        "--basis_suite",
        type=str,
        default="robocasa",
        help="Suite name used when resolving offline basis files",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
