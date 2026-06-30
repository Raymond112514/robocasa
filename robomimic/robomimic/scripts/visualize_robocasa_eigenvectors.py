#!/usr/bin/env python3
"""Collect base-policy rollouts, fit PCA, and visualize principal components in RoboCasa.

Mirrors dimension/visualize_rollout_eigenvectors.py:
  1. Collect rollouts with the frozen base policy (zero residual).
  2. Fit PCA on base actions; keep PCs until 99% explained variance.
  3. For each PC, reset once and step the same clipped action num_action_repeats times.
  4. Save GIFs and metadata JSON (matches dimension/visualize_rollout_eigenvectors.py).

Example:
  cd robocasa/robomimic/robomimic/scripts
  python visualize_robocasa_eigenvectors.py --num-rollouts 20 --num-action-repeats 10
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import imageio
import numpy as np
from tqdm import tqdm

if "SLURM_STEP_GPUS" in os.environ:
    os.environ["EGL_DEVICE_ID"] = os.environ["SLURM_STEP_GPUS"]
    os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(REPO_ROOT / "stable_baselines3"))
sys.path.insert(1, str(REPO_ROOT))

from gymnasium.wrappers import TimeLimit
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.obs_utils as ObsUtils
from robomimic.config import config_factory
from robomimic.utils.action_eigenspace import (
    fit_action_basis_for_variance,
    save_action_basis,
)
from robocasa_wrapper import PolicyEnvWrapper, RobocasaGymEnvWrapper

MAX_STEPS = 500
WEIGHTS_DIR = "/home/raymond112514/robocasa/robocasa_weights"
DEFAULT_CHECKPOINT_PATH = str(Path(WEIGHTS_DIR) / "model_epoch_1000.pth")
DEFAULT_CONFIG_PATH = str(Path(WEIGHTS_DIR) / "tomato.json")
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "output" / "robocasa_eigenvector_viz"


def load_training_config(config_path: str):
    with open(config_path, "r") as f:
        ext_cfg = json.load(f)
    config = config_factory(ext_cfg["algo_name"])
    with config.values_unlocked():
        config.update(ext_cfg)
    config.lock()
    return config


def build_gym_env(config, env_meta, use_image_obs, seed, max_steps, config_path):
    """Bare RoboCasa gym env for direct action playback (no base policy)."""
    env_meta_copy = env_meta.copy() if isinstance(env_meta, dict) else dict(env_meta)

    def make_env():
        subprocess_config = load_training_config(config_path)
        ObsUtils.initialize_obs_utils_with_config(subprocess_config)
        env_kwargs = dict(
            env_meta=env_meta_copy,
            env_name=env_meta_copy["env_name"],
            render=False,
            render_offscreen=False,
            use_image_obs=use_image_obs,
            seed=seed * 1000,
        )
        base_env = EnvUtils.create_env_from_metadata(**env_kwargs)
        base_env = EnvUtils.wrap_env_from_config(base_env, config=subprocess_config)
        gym_env = RobocasaGymEnvWrapper(base_env)
        return TimeLimit(gym_env, max_episode_steps=max_steps)

    vec_env = make_vec_env(make_env, n_envs=1, vec_env_cls=DummyVecEnv)
    return vec_env.envs[0]


def unwrap_robocasa_gym(env) -> RobocasaGymEnvWrapper:
    while not isinstance(env, RobocasaGymEnvWrapper):
        env = env.env
    return env


def build_policy_env(config, env_meta, use_image_obs, seed, max_steps, args):
    """Policy-wrapped env for collecting base-policy rollouts."""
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
            seed=seed * 1000,
        )
        base_env = EnvUtils.create_env_from_metadata(**env_kwargs)
        base_env = EnvUtils.wrap_env_from_config(base_env, config=subprocess_config)
        gym_env = RobocasaGymEnvWrapper(base_env)
        return TimeLimit(gym_env, max_episode_steps=max_steps)

    vec_env = make_vec_env(make_env, n_envs=1, vec_env_cls=DummyVecEnv)
    vec_env = VecMonitor(vec_env)
    return PolicyEnvWrapper(
        env=vec_env,
        checkpoint_path=args.checkpoint_path,
        config_path=args.config_path,
        num_env=1,
        residual_scale=0.0,
        lang=args.lang,
        videos_dir=None,
    )


def get_frame_from_gym(wrapped_env) -> np.ndarray:
    gym_env = unwrap_robocasa_gym(wrapped_env)
    obs_dict = gym_env.last_obs_dict
    img = np.asarray(obs_dict["robot0_agentview_left_image"][-1], dtype=np.float32)
    if img.max() <= 1.0:
        img = img * 255.0
    if img.ndim == 3 and img.shape[0] in (1, 3):
        img = np.transpose(img, (1, 2, 0))
    return img.astype(np.uint8)


def clip_action(action: np.ndarray, action_magnitude: float) -> np.ndarray:
    return np.clip(action, -action_magnitude, action_magnitude).astype(np.float32)


def collect_base_actions(
    env: PolicyEnvWrapper,
    num_rollouts: int,
    max_steps: int,
) -> np.ndarray:
    """Roll out base policy with zero residual and record base actions."""
    actions = []
    for rollout_idx in tqdm(range(num_rollouts), desc="Collecting rollouts"):
        env.reset()
        base = env.get_base_action_flat()
        if base is not None:
            actions.append(base[0].copy())
        for _ in range(max_steps):
            env.step_async(np.zeros(env.ac_dim, dtype=np.float32))
            _, _, dones, _ = env.step_wait()
            base = env.get_base_action_flat()
            if base is not None:
                actions.append(base[0].copy())
            if dones[0]:
                break
        print(f"Rollout {rollout_idx + 1}/{num_rollouts}: {len(actions)} actions so far")
    if len(actions) < 2:
        raise ValueError(f"Need >=2 base actions for PCA, got {len(actions)}")
    return np.stack(actions, axis=0)


def pc_summary(pc: np.ndarray, ac_dim: int) -> str:
    parts = []
    for i in range(min(ac_dim, 6)):
        parts.append(f"a{i}={pc[i]:+.3f}")
    if ac_dim > 6:
        dominant = int(np.argmax(np.abs(pc)))
        parts.append(f"... dom=a{dominant}={pc[dominant]:+.3f}")
    return ", ".join(parts)


def save_gif(frames: list[np.ndarray], path: Path, fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(path), frames, duration=1.0 / fps, loop=0)


def record_repeated_action_playback(
    gym_env,
    action: np.ndarray,
    *,
    num_action_repeats: int,
) -> tuple[list[np.ndarray], int]:
    """One reset, then replay the same action (dimension's chunk-repeat pattern).

    LIBERO repeats a (4,7) chunk num_chunk_repeats times in one episode.
    RoboCasa uses single-step actions, so each repeat is one env.step(action).
    """
    gym_env.reset()
    frames = [get_frame_from_gym(gym_env)]
    env_steps = 0

    for _ in range(num_action_repeats):
        _, _, terminated, truncated, _ = gym_env.step(action)
        env_steps += 1
        frames.append(get_frame_from_gym(gym_env))
        if terminated or truncated:
            break

    return frames, env_steps


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-rollouts", type=int, default=20)
    parser.add_argument(
        "--num-action-repeats",
        type=int,
        default=10,
        help="Replay the same action this many times in one episode (dimension: --num-chunk-repeats).",
    )
    parser.add_argument(
        "--variance-threshold",
        type=float,
        default=0.99,
        help="Keep PCs until cumulative explained variance reaches this value.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=2.0,
        help="Multiplier on eigenvector added to mean action chunk.",
    )
    parser.add_argument("--sign", type=float, default=1.0, choices=[-1.0, 1.0])
    parser.add_argument("--action-magnitude", type=float, default=1.5)
    parser.add_argument("--fps", type=int, default=10, help="GIF frame rate.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--checkpoint-path", type=str, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--config-path", type=str, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--lang",
        type=str,
        default="pick the banana from the counter and place it in the cabinet",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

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
    use_image_obs = shape_meta["use_images"]
    max_steps = int(MAX_STEPS)

    env = build_policy_env(config, env_meta, use_image_obs, args.seed, max_steps, args)
    gym_env = build_gym_env(
        config, env_meta, use_image_obs, args.seed, max_steps, args.config_path
    )

    try:
        print(f"Collecting {args.num_rollouts} rollouts...")
        base_actions = collect_base_actions(env, args.num_rollouts, max_steps)
        print(f"Collected {base_actions.shape[0]} base actions (dim={base_actions.shape[1]})")

        mean, V, explained, num_pcs = fit_action_basis_for_variance(
            base_actions, variance_threshold=args.variance_threshold
        )
        cumvar = float(np.cumsum(explained)[-1])
        print(
            f"PCA: {num_pcs} PCs explain {cumvar * 100:.1f}% variance "
            f"(threshold={args.variance_threshold})"
        )
        for i, ratio in enumerate(explained):
            print(f"  PC{i + 1}: {ratio * 100:.2f}%")

        basis_path = output_dir / "fitted_basis.npz"
        save_action_basis(
            basis_path,
            V,
            explained,
            source="rollout",
            num_rollouts=args.num_rollouts,
            variance_threshold=args.variance_threshold,
            mean_action=mean.tolist(),
        )
        print(f"Saved basis -> {basis_path}")

        metadata = {
            "num_rollouts": args.num_rollouts,
            "num_pca_samples": int(base_actions.shape[0]),
            "action_dim": int(base_actions.shape[1]),
            "variance_threshold": args.variance_threshold,
            "num_pcs": num_pcs,
            "total_explained_variance": cumvar,
            "scale": args.scale,
            "sign": args.sign,
            "action_magnitude": args.action_magnitude,
            "num_action_repeats": args.num_action_repeats,
            "expected_env_steps": args.num_action_repeats,
            "fps": args.fps,
            "mean_action": mean.tolist(),
            "basis_path": str(basis_path),
            "pcs": [],
        }

        for pc_idx in range(num_pcs):
            pc = V[:, pc_idx]
            var_pct = float(explained[pc_idx] * 100.0)
            summary = pc_summary(pc, env.ac_dim)

            print(f"\nPC{pc_idx + 1} ({var_pct:.1f}%): {summary}")
            played_action = clip_action(
                mean + args.sign * args.scale * pc,
                args.action_magnitude,
            )
            frames, env_steps = record_repeated_action_playback(
                gym_env,
                played_action,
                num_action_repeats=args.num_action_repeats,
            )

            gif_path = output_dir / f"pc{pc_idx + 1:02d}.gif"
            save_gif(frames, gif_path, fps=args.fps)

            entry = {
                "pc_index": pc_idx + 1,
                "explained_variance_ratio": float(explained[pc_idx]),
                "summary": summary,
                "eigenvector": pc.tolist(),
                "played_action": played_action.tolist(),
                "gif_path": str(gif_path),
                "num_frames": len(frames),
                "env_steps": env_steps,
            }
            metadata["pcs"].append(entry)
            print(
                f"[ok] PC{pc_idx + 1} ({var_pct:.1f}%): {summary}\n"
                f"     gif -> {gif_path.name} "
                f"({len(frames)} frames, {env_steps} env steps)"
            )

        meta_path = output_dir / "eigenvector_viz_metadata.json"
        with meta_path.open("w") as f:
            json.dump(metadata, f, indent=2)

        print("-" * 72)
        print(f"Saved metadata: {meta_path}")
        print(f"Output dir:    {output_dir}")
    finally:
        env.close()
        gym_env.close()


if __name__ == "__main__":
    main()
