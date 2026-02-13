import os

if "SLURM_STEP_GPUS" in os.environ:
    os.environ["EGL_DEVICE_ID"] = os.environ["SLURM_STEP_GPUS"]
    os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"

import torch
import numpy as np
import json
import cv2
import imageio
import sys

sys.path.insert(0, "/home/raymond112514/robocasa/robomimic/stable_baselines3")
sys.path.insert(1, "/home/raymond112514/robocasa/robomimic")

import robomimic.utils.obs_utils as ObsUtils
import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.train_utils as TrainUtils
import robomimic.utils.torch_utils as TorchUtils
import robomimic.utils.lang_utils as LangUtils
from robomimic.config import config_factory
from robomimic.algo import algo_factory, RolloutPolicy
from robocasa_wrapper import RobocasaGymEnvWrapper
from gymnasium.wrappers import TimeLimit

CHECKPOINT_PATH = "/home/raymond112514/robocasa/robomimic/expdata/robocasa/bc_xfmr/02-03-pnpcountertocab_3000/seed_123_ds_PnPCounterToCab-mg-3000/20260203192237/bc_transformer_weights/model_epoch_1000.pth"
CONFIG_PATH = "/home/raymond112514/tmp/banana.json"
MAX_STEPS = 500
LANG = "pick the banana from the counter and place it in the cabinet"


def print_green(text):
    print(f"\033[92m{text}\033[0m")


def project_3d_to_2d(
    sim, pos_3d, camera_name="robot0_agentview_left", img_height=256, img_width=256
):
    try:
        import mujoco

        cam_id = sim.model.camera_name2id(camera_name)

        pos_3d_homogeneous = np.append(pos_3d, 1.0)

        view_matrix = np.zeros((4, 4))
        proj_matrix = np.zeros((4, 4))

        mujoco.mjv_cameraFromModel(view_matrix, sim.data, sim.model, None, cam_id)

        point_cam = view_matrix @ pos_3d_homogeneous

        if point_cam[2] <= 0:
            return None

        fovy = np.deg2rad(sim.model.cam_fovy[cam_id])
        aspect = 1.0
        f = img_height / (2.0 * np.tan(fovy / 2.0))

        x = int(point_cam[0] / point_cam[2] * f + img_width / 2.0)
        y = int(-point_cam[1] / point_cam[2] * f + img_height / 2.0)

        return (x, y)
    except Exception as e:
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
        except Exception as e2:
            return None


def draw_trajectory_on_image(image, trajectory_2d):
    if len(image.shape) == 3 and image.shape[0] == 3:
        img = image.transpose(1, 2, 0).copy()
    else:
        img = image.copy()

    if img.max() <= 1.0:
        img = (img * 255).astype(np.uint8)
    else:
        img = img.astype(np.uint8)

    if len(trajectory_2d) > 1:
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
                for i in range(len(points) - 1):
                    cv2.line(
                        img, tuple(points[i]), tuple(points[i + 1]), (0, 255, 0), 2
                    )
                cv2.circle(img, tuple(points[-1]), 5, (0, 0, 255), -1)
                if len(points) > 0:
                    cv2.circle(img, tuple(points[0]), 5, (255, 0, 0), -1)
            else:
                print(
                    f"WARNING: No valid points after filtering. Total points: {len(trajectory_2d)}, Valid: {len(points)}, Image size: {h}x{w}"
                )
        else:
            print(
                f"WARNING: Not enough valid points to draw. Total: {len(trajectory_2d)}, Valid: {len(points)}"
            )
    else:
        if len(trajectory_2d) == 0:
            print(f"WARNING: Empty trajectory_2d list")
        else:
            print(
                f"WARNING: Only {len(trajectory_2d)} point(s) in trajectory_2d, need at least 2"
            )

    if len(image.shape) == 3 and image.shape[0] == 3:
        img = img.transpose(2, 0, 1)
    if image.max() <= 1.0:
        img = img.astype(np.float32) / 255.0

    return img


def main():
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
    env_meta["env_lang"] = LANG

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
    env_kwargs = dict(
        env_meta=env_meta,
        env_name=env_meta["env_name"],
        render=False,
        render_offscreen=False,
        use_image_obs=use_image_obs,
        seed=123,
    )

    base_env = EnvUtils.create_env_from_metadata(**env_kwargs)
    base_env = EnvUtils.wrap_env_from_config(base_env, config=config)
    gym_env = RobocasaGymEnvWrapper(base_env)
    gym_env = TimeLimit(gym_env, max_episode_steps=MAX_STEPS)

    device = TorchUtils.get_torch_device(try_to_use_cuda=config.train.cuda)

    model = algo_factory(
        algo_name=config.algo_name,
        config=config,
        obs_key_shapes=shape_meta["all_shapes"],
        ac_dim=shape_meta["ac_dim"],
        device=device,
    )

    ckpt_dict = FileUtils.maybe_dict_from_checkpoint(ckpt_path=CHECKPOINT_PATH)
    model.deserialize(ckpt_dict["model"])

    lang_encoder = LangUtils.LangEncoder(device=device)
    trainset, _ = TrainUtils.load_data_for_training(
        config, obs_keys=shape_meta["all_obs_keys"], lang_encoder=lang_encoder
    )

    obs_normalization_stats = None
    if config.train.hdf5_normalize_obs:
        obs_normalization_stats = trainset.get_obs_normalization_stats()

    action_normalization_stats = trainset.get_action_normalization_stats()

    policy = RolloutPolicy(
        model,
        obs_normalization_stats=obs_normalization_stats,
        action_normalization_stats=action_normalization_stats,
        lang_encoder=lang_encoder,
    )

    obs_dict = gym_env.reset()
    policy.start_episode(lang=LANG)

    gripper_trajectory_3d = []
    frames = []
    trajectory_2d = []

    robocasa_wrapper = gym_env.env
    base_env = robocasa_wrapper.env

    sim = None
    current = base_env
    path = ["base_env"]
    max_depth = 10
    depth = 0

    while current is not None and depth < max_depth:
        if hasattr(current, "sim"):
            sim = current.sim
            print(f"Found sim at {' -> '.join(path)}.sim")
            break
        elif hasattr(current, "env"):
            current = current.env
            path.append("env")
            depth += 1
        else:
            break

    if sim is None:
        print(f"ERROR: Could not find sim! Traversed path: {' -> '.join(path)}")
        print(f"  Final object type: {type(current)}")
        print(
            f"  Final object attributes with 'sim': {[attr for attr in dir(current) if 'sim' in attr.lower()]}"
        )

    print(f"Starting rollout. Sim available: {sim is not None}")

    for step in range(MAX_STEPS):
        action = policy(ob=robocasa_wrapper.last_obs_dict, goal=None)

        obs_dict, reward, done, truncated, info = gym_env.step(action)

        has_eef_pos = "robot0_eef_pos" in robocasa_wrapper.last_obs_dict
        has_image = "robot0_agentview_left_image" in robocasa_wrapper.last_obs_dict

        if has_eef_pos:
            eef_pos = robocasa_wrapper.last_obs_dict["robot0_eef_pos"]
            if len(eef_pos.shape) > 1:
                eef_pos = eef_pos[-1]
            gripper_trajectory_3d.append(eef_pos.copy())
            if step < 5 or step % 50 == 0:
                print(f"Step {step}: Collected EEF pos: {eef_pos}")
        else:
            if step < 5:
                print(
                    f"Step {step}: WARNING - robot0_eef_pos not in obs_dict. Keys: {list(robocasa_wrapper.last_obs_dict.keys())}"
                )

        if has_image:
            image = robocasa_wrapper.last_obs_dict["robot0_agentview_left_image"]
            if len(image.shape) == 4:
                image = image[-1]

            if sim is not None and len(gripper_trajectory_3d) > 0:
                if len(image.shape) == 3 and image.shape[0] == 3:
                    img_h, img_w = image.shape[1], image.shape[2]
                else:
                    img_h, img_w = image.shape[0], image.shape[1]
                pos_2d = project_3d_to_2d(
                    sim, gripper_trajectory_3d[-1], img_height=img_h, img_width=img_w
                )
                trajectory_2d.append(pos_2d)
                if step < 5 or (pos_2d is not None and step % 50 == 0):
                    print(
                        f"Step {step}: Projected 3D {gripper_trajectory_3d[-1]} -> 2D {pos_2d}, Image size: {img_h}x{img_w}"
                    )
                elif pos_2d is None and step < 10:
                    print(
                        f"Step {step}: Projection returned None for 3D pos {gripper_trajectory_3d[-1]}"
                    )
            else:
                trajectory_2d.append(None)
                if step < 5:
                    print(
                        f"Step {step}: WARNING - sim={sim is not None}, gripper_trajectory_3d len={len(gripper_trajectory_3d)}"
                    )

            image_with_traj = draw_trajectory_on_image(image, trajectory_2d)
            frames.append(image_with_traj)
        else:
            if step < 5:
                print(
                    f"Step {step}: WARNING - robot0_agentview_left_image not in obs_dict"
                )

        if done or truncated:
            print(
                f"Episode ended at step {step}. Total frames: {len(frames)}, Total 3D points: {len(gripper_trajectory_3d)}, Total 2D points: {len(trajectory_2d)}"
            )
            break

    print(f"\nFinal stats:")
    print(f"  Total steps: {step + 1}")
    print(f"  Frames collected: {len(frames)}")
    print(f"  3D gripper positions: {len(gripper_trajectory_3d)}")
    print(f"  2D projected points: {len(trajectory_2d)}")
    valid_2d = sum(1 for p in trajectory_2d if p is not None)
    print(f"  Valid 2D points: {valid_2d}")
    if len(gripper_trajectory_3d) > 0:
        print(f"  First 3D pos: {gripper_trajectory_3d[0]}")
        print(f"  Last 3D pos: {gripper_trajectory_3d[-1]}")
    if valid_2d > 0:
        valid_points = [p for p in trajectory_2d if p is not None]
        print(f"  First valid 2D: {valid_points[0]}")
        print(f"  Last valid 2D: {valid_points[-1]}")

    os.makedirs("media_shaped_visualization", exist_ok=True)
    filename = "media_shaped_visualization/trajectory_visualization.mp4"
    frames_array = np.array(frames)
    if len(frames_array.shape) == 4 and frames_array.shape[1] == 3:
        frames_array = frames_array.transpose(0, 2, 3, 1)
    if frames_array.max() <= 1.0:
        frames_array = (frames_array * 255).astype(np.uint8)
    else:
        frames_array = frames_array.astype(np.uint8)

    imageio.mimsave(filename, frames_array, fps=30)
    print(f"Saved trajectory visualization to {filename}")


if __name__ == "__main__":
    main()
