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


def extract_obs_for_transition(ob_dict):
    image_keys = []
    for key in ob_dict.keys():
        key_lower = key.lower()
        if any(
            term in key_lower
            for term in ["image", "view", "rgb", "agentview", "eye_in_hand", "camera"]
        ):
            image_keys.append(key)
    image_keys = sorted(image_keys)
    proprio_keys = []
    for key in ob_dict.keys():
        key_lower = key.lower()
        if any(
            term in key_lower
            for term in ["proprio", "robot0_eef", "robot0_joint", "robot-state"]
        ):
            proprio_keys.append(key)
    if len(proprio_keys) == 0:
        for key in ob_dict.keys():
            if key not in image_keys:
                proprio_keys.append(key)
    proprio_keys = sorted(proprio_keys)
    obs_dict = {}
    for i, img_key in enumerate(image_keys[:3]):
        obs_dict[f"img_view{i+1}"] = ob_dict[img_key]
    for i in range(len(image_keys), 3):
        obs_dict[f"img_view{i+1}"] = None
    if len(proprio_keys) > 0:
        proprio_states = []
        for key in proprio_keys:
            val = ob_dict[key]
            if isinstance(val, np.ndarray):
                proprio_states.append(val.flatten())
            else:
                proprio_states.append(np.array(val).flatten())
        obs_dict["prio_state"] = (
            np.concatenate(proprio_states) if proprio_states else np.array([])
        )
    else:
        obs_dict["prio_state"] = np.array([])
    return obs_dict


def run_rollout(
    policy,
    env,
    horizon,
    render=False,
    use_goals=False,
    video_writer=None,
    video_skip=5,
    terminate_on_success=False,
    save_trajectory=False,
):
    ob_dict = env.reset()
    lang = env._ep_lang_str
    policy.start_episode(lang=lang)

    goal_dict = None
    if use_goals:
        goal_dict = env.get_goal()

    results = {}
    video_count = 0
    rews = []
    success = None
    end_step = None
    video_frames = []

    # Collect trajectory data if needed
    trajectory_transitions = None
    if save_trajectory:
        trajectory_transitions = []

    for step_i in range(horizon):
        # get action from policy
        policy_ob = ob_dict
        ac = policy(ob=policy_ob, goal=goal_dict)

        cached_transformer_inputs = policy.get_cached_transformer_inputs()
        if cached_transformer_inputs is not None:
            cached_inputs_np = TensorUtils.to_numpy(cached_transformer_inputs)

        # play action
        next_ob_dict, r, done, info = env.step(ac)
        if save_trajectory:
            obs = extract_obs_for_transition(ob_dict)
            transition = {
                "obs": cached_transformer_inputs,
                "action": deepcopy(ac),
                "is_success": None,  # Will be set later based on trajectory success
            }
            trajectory_transitions.append(transition)

        # Update ob_dict for next iteration
        ob_dict = next_ob_dict

        # render to screen
        if render:
            env.render(mode="human")

        # compute reward
        rews.append(r)

        # track success metrics
        cur_success_metrics = info["is_success"]

        if success is None:
            success = deepcopy(cur_success_metrics)
        else:
            for k in success:
                success[k] = success[k] | cur_success_metrics[k]

        # visualization
        if video_writer is not None:
            if video_count % video_skip == 0:
                frame = env.render(mode="rgb_array", height=512, width=512)
                video_frames.append(frame)

            video_count += 1

        # break if done
        if done or (terminate_on_success and success["task"]):
            end_step = step_i
            break

    if video_writer is not None:
        for frame in video_frames:
            video_writer.append_data(frame)

    end_step = end_step or step_i
    total_reward = np.sum(rews[: end_step + 1])

    results["Return"] = total_reward
    results["Horizon"] = end_step + 1
    results["Success_Rate"] = float(success["task"])

    # log additional success metrics
    for k in success:
        if k != "task":
            results["{}_Success_Rate".format(k)] = float(success[k])

    if save_trajectory:
        is_success_value = 1 if success["task"] else 0
        print(f"Is success value: {is_success_value}, success: {success}")
        for transition in trajectory_transitions:
            transition["is_success"] = is_success_value
        results["trajectory"] = trajectory_transitions

    return results


def collect_rollouts(
    policy,
    envs,
    horizon,
    use_goals=False,
    num_episodes=None,
    render=False,
    video_dir=None,
    video_path=None,
    epoch=None,
    video_skip=5,
    terminate_on_success=False,
    verbose=False,
    del_envs_after_rollouts=False,
    save_rollouts=False,
    rollout_dir=None,
):
    """
    Collect rollouts and compute statistics. Similar to rollout_with_stats but self-contained.

    Args:
        policy (RolloutPolicy instance): policy to use for rollouts.
        envs (iterator): iterator that yields environments to evaluate on
        horizon (int or list): maximum number of steps per rollout (or list of horizons per env)
        use_goals (bool): if True, agent is goal-conditioned
        num_episodes (int): number of rollout episodes per environment
        render (bool): if True, render the rollout to the screen
        video_dir (str): if not None, dump rollout videos to this directory (one per environment)
        video_path (str): if not None, dump a single rollout video for all environments
        epoch (int): epoch number (used for video naming)
        video_skip (int): how often to write video frame
        terminate_on_success (bool): if True, terminate episode early as soon as a success is encountered
        verbose (bool): if True, print results of each rollout
        del_envs_after_rollouts (bool): if True, delete environments after use
        save_rollouts (bool): if True, save all trajectories (success and failed) as pickle files
        rollout_dir (str): directory to save rollout trajectories (required if save_rollouts is True)

    Returns:
        all_rollout_logs (dict): dictionary of rollout statistics averaged across all rollouts
        video_paths (dict): path to rollout videos for each environment
    """
    assert isinstance(policy, RolloutPolicy)

    all_rollout_logs = OrderedDict()
    video_paths = {}

    # handle paths and create writers for video writing
    assert (video_path is None) or (
        video_dir is None
    ), "collect_rollouts: can't specify both video path and dir"
    write_video = (video_path is not None) or (video_dir is not None)

    if isinstance(horizon, list):
        horizon_list = horizon
    else:
        horizon_list = [horizon]

    for env, horizon in zip(envs, horizon_list):
        if env is None:
            continue

        env_name = env.name

        env_video_path = None
        if video_dir is not None:
            # video is written per env
            video_str = "_epoch_{}.mp4".format(epoch) if epoch is not None else ".mp4"
            env_video_path = os.path.join(video_dir, "{}{}".format(env_name, video_str))
            video_paths[env_name] = env_video_path
        elif video_path is not None:
            # single video for all envs
            env_video_path = video_path

        env_video_writer = None
        if write_video and env_video_path is not None:
            print("video writes to " + env_video_path)

        # Setup rollout directory if saving trajectories
        env_rollout_dir = None
        if save_rollouts:
            if rollout_dir is None:
                raise ValueError(
                    "rollout_dir must be provided when save_rollouts is True"
                )
            env_rollout_dir = os.path.join(rollout_dir, env_name)
            os.makedirs(env_rollout_dir, exist_ok=True)
            print("rollouts will be saved to " + env_rollout_dir)

        if write_video and env_video_path is not None:
            env_video_writer = imageio.get_writer(env_video_path, fps=20)

        print(
            "rollout: env={}, horizon={}, use_goals={}, num_episodes={}".format(
                env_name,
                horizon,
                use_goals,
                num_episodes,
            )
        )
        rollout_logs = []
        iterator = range(num_episodes)

        # Collect all transitions from all episodes
        all_transitions = []

        num_success = 0
        for ep_i in iterator:
            rollout_timestamp = time.time()
            try:
                rollout_info = run_rollout(
                    policy=policy,
                    env=env,
                    horizon=horizon,
                    render=render,
                    use_goals=use_goals,
                    video_writer=env_video_writer,
                    video_skip=video_skip,
                    terminate_on_success=terminate_on_success,
                    save_trajectory=save_rollouts,
                )
            except Exception as e:
                print("Rollout exception at episode number {}!".format(ep_i))
                print(traceback.format_exc())
                break

            rollout_info["time"] = time.time() - rollout_timestamp

            # Collect transitions if requested
            if save_rollouts and "trajectory" in rollout_info:
                all_transitions.extend(rollout_info["trajectory"])
                # Remove trajectory from rollout_info to keep it clean
                del rollout_info["trajectory"]

            rollout_logs.append(rollout_info)
            num_success += rollout_info["Success_Rate"]

            if verbose:
                success_rate = num_success / (ep_i + 1)
                print(
                    "Episode {}, horizon={}, num_success={}, success_rate={:.3f}".format(
                        ep_i + 1, horizon, num_success, success_rate
                    )
                )
                print(json.dumps(rollout_info, sort_keys=True, indent=4))

        # Save all transitions to a single pickle file
        if save_rollouts and len(all_transitions) > 0:
            trajectory_path = os.path.join(env_rollout_dir, "all_transitions.pkl")
            with open(trajectory_path, "wb") as f:
                pickle.dump(all_transitions, f)
            print(f"Saved {len(all_transitions)} transitions to {trajectory_path}")

        if env_video_writer is not None:
            env_video_writer.close()

        # average metric across all episodes
        if len(rollout_logs) > 0:
            rollout_logs = dict(
                (k, [rollout_logs[i][k] for i in range(len(rollout_logs))])
                for k in rollout_logs[0]
            )
            rollout_logs_mean = dict((k, np.mean(v)) for k, v in rollout_logs.items())
            rollout_logs_mean["Time_Episode"] = (
                np.sum(rollout_logs["time"]) / 60.0
            )  # total time in minutes
            all_rollout_logs[env_name] = rollout_logs_mean
        else:
            all_rollout_logs[env_name] = {
                "Time_Episode": -1,
                "Return": -1,
                "Success_Rate": -1,
                "time": -1,
            }

        if del_envs_after_rollouts:
            # delete the environment after use
            env.close()
            del env

    return all_rollout_logs, video_paths


def evaluate(
    config, device, ckpt_path, num_episodes=None, video_dir=None, save_rollouts=False
):
    """
    Evaluate a trained policy by running rollouts.
    """
    # Set seeds
    np.random.seed(config.train.seed)
    torch.manual_seed(config.train.seed)
    torch.set_num_threads(1)

    print("\n============= Evaluation Run =============")
    print(f"Checkpoint: {ckpt_path}")
    print(f"Config: {config}")
    print("")

    # Get output directories
    log_dir, ckpt_dir, default_video_dir, vis_dir = TrainUtils.get_exp_dir(config)
    if video_dir is None:
        video_dir = default_video_dir
    os.makedirs(video_dir, exist_ok=True)

    # Setup rollout directory if saving trajectories
    rollout_dir = None
    if save_rollouts:
        rollout_dir = os.path.join(os.path.dirname(video_dir), "rollouts")
        os.makedirs(rollout_dir, exist_ok=True)
        print(f"\nTrajectories will be saved to: {rollout_dir}")

    # Initialize observation utilities
    ObsUtils.initialize_obs_utils_with_config(config)

    # Extract metadata from datasets
    env_meta_list = []
    shape_meta_list = []
    for dataset_cfg in config.train.data:
        dataset_path = os.path.expanduser(dataset_cfg["path"])
        ds_format = config.train.data_format
        if not os.path.exists(dataset_path):
            raise Exception(f"Dataset at provided path {dataset_path} not found!")

        print("\n============= Loaded Environment Metadata =============")
        env_meta = FileUtils.get_env_metadata_from_dataset(
            dataset_path=dataset_path, ds_format=ds_format
        )
        env_meta["env_lang"] = dataset_cfg.get("lang", None)

        from robomimic.utils.script_utils import deep_update

        deep_update(env_meta, dataset_cfg.get("env_meta_update_dict", {}))
        deep_update(env_meta, config.experiment.env_meta_update_dict)
        env_meta_list.append(env_meta)

        shape_meta = FileUtils.get_shape_metadata_from_dataset(
            dataset_path=dataset_path,
            action_keys=config.train.action_keys,
            all_obs_keys=config.all_obs_keys,
            ds_format=ds_format,
            verbose=True,
        )
        shape_meta_list.append(shape_meta)

    if config.experiment.env is not None:
        env_meta["env_name"] = config.experiment.env
        print("=" * 30 + "\n" + f"Replacing Env to {env_meta['env_name']}\n" + "=" * 30)

    # Prepare evaluation environments
    eval_env_meta_list = []
    eval_shape_meta_list = []
    eval_env_name_list = []
    eval_env_horizon_list = []
    for (dataset_i, dataset_cfg) in enumerate(config.train.data):
        do_eval = dataset_cfg.get("do_eval", True)
        if do_eval is not True:
            continue
        eval_env_meta_list.append(env_meta_list[dataset_i])
        eval_shape_meta_list.append(shape_meta_list[dataset_i])
        eval_env_name_list.append(env_meta_list[dataset_i]["env_name"])
        horizon = dataset_cfg.get("horizon", config.experiment.rollout.horizon)
        eval_env_horizon_list.append(horizon)

    # Create environment iterator
    def env_iterator():
        for (env_meta, shape_meta, env_name) in zip(
            eval_env_meta_list, eval_shape_meta_list, eval_env_name_list
        ):
            try:
                env_kwargs = dict(
                    env_meta=env_meta,
                    env_name=env_name,
                    render=False,
                    render_offscreen=config.experiment.render_video,
                    use_image_obs=shape_meta["use_images"],
                    seed=config.train.seed * 1000,
                )
                env = EnvUtils.create_env_from_metadata(**env_kwargs)
                env = EnvUtils.wrap_env_from_config(env, config=config)

                # Print all fixture names to help identify specific fixtures
                # Try to get the base environment if wrapped
                base_env = env
                if hasattr(env, "env"):
                    base_env = env.env
                if hasattr(base_env, "env"):
                    base_env = base_env.env

                if hasattr(base_env, "fixtures") and base_env.fixtures is not None:
                    print("\n============= Available Fixtures =============")
                    print(f"Total fixtures: {len(base_env.fixtures)}")
                    print("\nAll fixture names:")
                    for i, name in enumerate(sorted(base_env.fixtures.keys())):
                        fixture = base_env.fixtures[name]
                        fixture_type = type(fixture).__name__
                        print(f"  {i+1}. {name} (type: {fixture_type})")

                    # Filter for cabinets
                    cabinet_fixtures = [
                        name
                        for name in base_env.fixtures.keys()
                        if "cabinet" in name.lower() or "cab" in name.lower()
                    ]
                    if cabinet_fixtures:
                        print("\nCabinet-related fixtures:")
                        for name in sorted(cabinet_fixtures):
                            fixture = base_env.fixtures[name]
                            fixture_type = type(fixture).__name__
                            print(f"  - {name} (type: {fixture_type})")

                    # Filter for counters
                    counter_fixtures = [
                        name
                        for name in base_env.fixtures.keys()
                        if "counter" in name.lower()
                    ]
                    if counter_fixtures:
                        print("\nCounter-related fixtures:")
                        for name in sorted(counter_fixtures):
                            fixture = base_env.fixtures[name]
                            fixture_type = type(fixture).__name__
                            print(f"  - {name} (type: {fixture_type})")
                    print("=" * 50 + "\n")
            except Exception as e:
                print("EXCEPTION! creating envs for eval led to error:")
                print(traceback.format_exc())
                env = None
            print(env)
            yield env

    print("")

    # Create model
    model = algo_factory(
        algo_name=config.algo_name,
        config=config,
        obs_key_shapes=shape_meta_list[0]["all_shapes"],
        ac_dim=shape_meta_list[0]["ac_dim"],
        device=device,
    )

    # Load checkpoint
    ckpt_path = os.path.expanduser(ckpt_path)
    if not os.path.isfile(ckpt_path):
        raise Exception(f"Checkpoint file not found: {ckpt_path}")

    print(f"LOADING MODEL WEIGHTS FROM {ckpt_path}")
    ckpt_dict = FileUtils.maybe_dict_from_checkpoint(ckpt_path=ckpt_path)
    model.deserialize(ckpt_dict["model"])

    print("\n============= Model Summary =============")
    print(model)
    print("")

    # Load dataset to get normalization stats
    lang_encoder = LangUtils.LangEncoder(device=device)
    trainset, _ = TrainUtils.load_data_for_training(
        config, obs_keys=shape_meta_list[0]["all_obs_keys"], lang_encoder=lang_encoder
    )

    # Get normalization statistics
    obs_normalization_stats = None
    if config.train.hdf5_normalize_obs:
        obs_normalization_stats = trainset.get_obs_normalization_stats()

    action_normalization_stats = trainset.get_action_normalization_stats()

    # Wrap model as RolloutPolicy
    rollout_model = RolloutPolicy(
        model,
        obs_normalization_stats=obs_normalization_stats,
        action_normalization_stats=action_normalization_stats,
        lang_encoder=lang_encoder,
    )

    # Run rollouts
    num_episodes = num_episodes or config.experiment.rollout.n
    print(f"\n============= Running {num_episodes} Rollouts =============")

    all_rollout_logs, video_paths = collect_rollouts(
        policy=rollout_model,
        envs=env_iterator(),
        horizon=eval_env_horizon_list,
        use_goals=config.use_goals,
        num_episodes=num_episodes,
        render=False,
        video_dir=video_dir if config.experiment.render_video else None,
        epoch=0,
        video_skip=config.experiment.get("video_skip", 5),
        terminate_on_success=config.experiment.rollout.terminate_on_success,
        del_envs_after_rollouts=True,
        save_rollouts=save_rollouts,
        rollout_dir=rollout_dir,
    )

    # Print results
    print("\n============= Evaluation Results =============")
    for env_name in all_rollout_logs:
        rollout_logs = all_rollout_logs[env_name]
        print(f"\nEnvironment: {env_name}")
        print(f"Success Rate: {rollout_logs.get('Success_Rate', 0.0):.3f}")
        print(f"Average Return: {rollout_logs.get('Return', 0.0):.3f}")
        print(f"Average Horizon: {rollout_logs.get('Horizon', 0.0):.1f}")
        print(f"Time per Episode: {rollout_logs.get('time', 0.0):.3f}s")
        print(json.dumps(rollout_logs, sort_keys=True, indent=4))

    if video_dir and config.experiment.render_video:
        print(f"\nVideos saved to: {video_dir}")

    if save_rollouts and rollout_dir:
        print(f"\nTrajectories saved to: {rollout_dir}")

    return all_rollout_logs


def main(args):
    # Load config
    if args.config is not None:
        ext_cfg = json.load(open(args.config, "r"))
        config = config_factory(ext_cfg["algo_name"])
        with config.values_unlocked():
            config.update(ext_cfg)
    else:
        raise ValueError("--config is required")

    # Override config settings for evaluation
    config.experiment.rollout.enabled = True
    config.experiment.rollout.warmstart = -1  # Always run rollouts
    if args.num_episodes is not None:
        config.experiment.rollout.n = args.num_episodes

    # Get checkpoint path
    ckpt_path = args.ckpt_path or config.experiment.ckpt_path
    if ckpt_path is None:
        raise ValueError("--ckpt_path is required or must be specified in config")

    # Get device
    device = TorchUtils.get_torch_device(try_to_use_cuda=config.train.cuda)

    # Lock config
    config.lock()

    # Run evaluation
    res_str = "finished evaluation successfully!"
    try:
        evaluate(
            config=config,
            device=device,
            ckpt_path=ckpt_path,
            num_episodes=args.num_episodes,
            video_dir=args.video_dir,
            save_rollouts=args.save_rollouts,
        )
    except Exception as e:
        res_str = f"evaluation failed with error:\n{e}\n\n{traceback.format_exc()}"

    print(f"\n{res_str}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="path to a config json file",
    )

    parser.add_argument(
        "--ckpt_path",
        type=str,
        default=None,
        help="path to model checkpoint file (required if not in config)",
    )

    parser.add_argument(
        "--num_episodes",
        type=int,
        default=None,
        help="number of rollout episodes to run (default: from config)",
    )

    parser.add_argument(
        "--video_dir",
        type=str,
        default=None,
        help="directory to save videos (default: from config)",
    )

    parser.add_argument(
        "--save_rollouts",
        action="store_true",
        help="save all trajectories (success and failed) as pickle files",
    )

    args = parser.parse_args()
    main(args)
