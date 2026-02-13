import os

if "SLURM_STEP_GPUS" in os.environ:
    os.environ["EGL_DEVICE_ID"] = os.environ["SLURM_STEP_GPUS"]
    os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"

import pickle
import argparse
import numpy as np
import json
import torch
from tqdm import tqdm

import sys

sys.path.insert(0, "/home/raymond112514/robocasa/robomimic/stable_baselines3")
sys.path.insert(1, "/home/raymond112514/robocasa/robomimic")
from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecMonitor
from gymnasium.wrappers import TimeLimit

import robomimic.utils.obs_utils as ObsUtils
import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.file_utils as FileUtils
from robomimic.config import config_factory
from robocasa_wrapper import PolicyEnvWrapper, RobocasaGymEnvWrapper

MAX_STEPS = 500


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

    success_rate = np.mean(success)
    return success_rate, success_transitions, failed_transitions


def collect_and_save_rollouts(
    model, env, num_rollouts, max_steps, output_path, log_data=False
):
    success_rate, success_transitions, failed_transitions = collect_rollouts(
        model, env, num_rollouts, max_steps, log_data=log_data
    )
    rollouts_data = {
        "success_rate": success_rate,
        "success_transitions": success_transitions,
        "failed_transitions": failed_transitions,
        "num_rollouts": num_rollouts,
        "max_steps": max_steps,
        "num_success_transitions": len(success_transitions),
        "num_failed_transitions": len(failed_transitions),
    }
    with open(output_path, "wb") as f:
        pickle.dump(rollouts_data, f)
    print(f"\nRollouts saved to {output_path}")
    print(f"Success rate: {success_rate:.4f}")
    print(f"Total success transitions: {len(success_transitions)}")
    print(f"Total failed transitions: {len(failed_transitions)}")


def main(args):
    num_env = args.num_env
    with open(args.config, "r") as f:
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

    from robomimic.utils.script_utils import deep_update

    deep_update(env_meta, config.experiment.env_meta_update_dict)

    shape_meta = FileUtils.get_shape_metadata_from_dataset(
        dataset_path=dataset_path,
        action_keys=config.train.action_keys,
        all_obs_keys=config.all_obs_keys,
        ds_format=ds_format,
        verbose=False,
    )
    max_steps = int(args.max_steps)
    train_seed = config.train.seed
    use_image_obs = shape_meta["use_images"]
    env_meta_copy = env_meta.copy() if isinstance(env_meta, dict) else dict(env_meta)
    shape_meta_copy = (
        shape_meta.copy() if isinstance(shape_meta, dict) else dict(shape_meta)
    )

    def make_env():
        with open(args.config, "r") as f:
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
            seed=train_seed * 1000 + np.random.randint(0, 1000),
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

    vec_env = VecMonitor(vec_env)
    env = PolicyEnvWrapper(
        env=vec_env,
        checkpoint_path=args.checkpoint_path,
        config_path=args.config,
        num_env=num_env,
        residual_scale=args.residual_scale,
        lang=args.lang
        if args.lang
        else "pick the banana from the counter and place it in the cabinet",
    )

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # Load model from checkpoint if provided, otherwise create new model
    if args.model_path:
        model = SAC.load(args.model_path, env=env, device=device)
    else:
        # Create a new model (similar to train_residual.py)
        policy_kwargs = dict(
            net_arch=dict(pi=[1024, 1024, 1024], qf=[1024, 1024, 1024]),
            activation_fn=torch.nn.Tanh,
            log_std_init=-4.0,
            n_critics=2,
        )
        replay_buffer_kwargs = dict(
            offline_mix_ratio=-1,
        )
        model = SAC(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            buffer_size=4000000,
            learning_starts=1,
            batch_size=256,
            tau=0.005,
            gamma=0.99,
            train_freq=2,
            gradient_steps=20,
            action_noise=None,
            optimize_memory_usage=False,
            ent_coef="auto",
            target_update_interval=1,
            target_entropy="auto",
            use_sde=False,
            sde_sample_freq=-1,
            tensorboard_log=None,
            verbose=1,
            policy_kwargs=policy_kwargs,
            replay_buffer_kwargs=replay_buffer_kwargs,
            device=device,
        )

    collect_and_save_rollouts(
        model, env, args.num_rollouts, args.max_steps, args.output, args.log_data
    )

    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Collect rollouts and save to pickle file"
    )
    parser.add_argument(
        "--output", type=str, default="rollouts.pkl", help="Output pickle file path"
    )
    parser.add_argument(
        "--num_rollouts", type=int, default=20, help="Number of rollouts to collect"
    )
    parser.add_argument(
        "--max_steps", type=int, default=500, help="Maximum steps per rollout"
    )
    parser.add_argument(
        "--log_data", action="store_true", help="Log data to model's replay buffer"
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        required=True,
        help="Path to base policy checkpoint",
    )
    parser.add_argument(
        "--config", type=str, required=True, help="Path to config JSON file"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Path to residual policy model (optional, creates new if not provided)",
    )
    parser.add_argument(
        "--num_env", type=int, default=4, help="Number of parallel environments"
    )
    parser.add_argument(
        "--residual_scale",
        type=float,
        default=0.1,
        help="Scale factor for residual actions",
    )
    parser.add_argument(
        "--lang", type=str, default=None, help="Language instruction for the task"
    )
    args = parser.parse_args()
    main(args)

CHECKPOINT_PATH = "/home/raymond112514/robocasa/robomimic/expdata/robocasa/bc_xfmr/02-03-pnpcountertocab_3000/seed_123_ds_PnPCounterToCab-mg-3000/20260203192237/bc_transformer_weights/model_epoch_1000.pth"
CONFIG_PATH = "/home/raymond112514/tmp/banana.json"

# python robomimic/scripts/collect_rollouts.py \
#     --checkpoint_path "/home/raymond112514/robocasa/robomimic/expdata/robocasa/bc_xfmr/02-03-pnpcountertocab_3000/seed_123_ds_PnPCounterToCab-mg-3000/20260203192237/bc_transformer_weights/model_epoch_1000.pth" \
#     --config "/home/raymond112514/tmp/banana.json" \
#     --num_rollouts 20 \
#     --max_steps 500 \
#     --output rollouts.pkl
