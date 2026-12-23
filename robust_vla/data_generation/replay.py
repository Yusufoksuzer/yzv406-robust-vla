import os

import numpy as np

from .perturbations import apply_camera, restore_camera


def create_env(task, cfg):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    size = cfg["render_size"]
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=size, camera_widths=size)
    return env


def noop(action, previous, threshold):
    return (np.linalg.norm(action[:6]) < threshold
            and (previous is None or action[6] == previous[6]))


def proprioception(obs):
    from robosuite.utils.transform_utils import quat2axisangle

    return np.concatenate((obs["robot0_eef_pos"],
                           quat2axisangle(obs["robot0_eef_quat"].copy()),
                           obs["robot0_gripper_qpos"])).astype(np.float32)


def replay(env, actions, states, cfg, perturbation=None):
    if actions.ndim != 2 or actions.shape[1] != 7 or len(actions) == 0 or len(states) == 0:
        raise ValueError("Invalid raw demonstration")
    if not np.isfinite(actions).all() or not np.isfinite(states[0]).all():
        raise ValueError("Nonfinite demonstration")
    env.seed(0)
    env.reset()
    obs = env.set_init_state(states[0])
    saved = None
    data = {key: [] for key in ("image", "wrist_image", "state", "action")}
    skipped = 0
    done = False
    try:
        if perturbation is not None:
            saved = apply_camera(env, perturbation, cfg["camera"]["reference_distance"])
        for _ in range(cfg["settle_steps"]):
            obs, _, done, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        if perturbation is not None and not cfg["settle_steps"]:
            raise ValueError("Camera replay needs at least one post-change settle step")
        for action in actions:
            previous = data["action"][-1] if data["action"] else None
            if cfg["skip_noops"] and noop(action, previous, cfg["noop_threshold"]):
                skipped += 1
                continue
            data["image"].append(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
            data["wrist_image"].append(np.ascontiguousarray(
                obs["robot0_eye_in_hand_image"][::-1, ::-1]))
            data["state"].append(proprioception(obs))
            data["action"].append(np.asarray(action, dtype=np.float32))
            obs, _, done, _ = env.step(action.tolist())
        success = bool(env.check_success()) if hasattr(env, "check_success") else bool(done)
        success = bool(success and data["action"])
        if not success:
            return None, {"success": False, "raw_actions": len(actions), "skipped_noops": skipped}
        result = {key: np.stack(value) for key, value in data.items()}
        return result, {"success": True, "raw_actions": len(actions), "skipped_noops": skipped}
    finally:
        if saved is not None:
            restore_camera(env, saved)
