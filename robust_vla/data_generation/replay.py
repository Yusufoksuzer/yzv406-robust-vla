import os

import numpy as np

from .perturbations import calibrated_pose, fixed_camera_id, quat_rotation, same_geometry, table_geometry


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


def canonical_image(image):
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB frame")
    return np.ascontiguousarray(image[::-1, ::-1]).copy()


RENDER_MAX_ABS_DIFF = 1        # 0-255 ölçeğinde
RENDER_MAX_CHANGED_PIXELS = 8  # kare başına


def same_render(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    d = d[None] if d.ndim == 3 else d
    return bool(d.max() <= RENDER_MAX_ABS_DIFF
                and d.any(axis=-1).sum(axis=(1, 2)).max() <= RENDER_MAX_CHANGED_PIXELS)


def direct_render(env, name, size):
    image = np.asarray(env.sim.render(camera_name=name, width=size, height=size))
    if image.shape != (size, size, 3) or image.dtype != np.uint8:
        raise ValueError(f"Invalid direct render: {name} {image.shape} {image.dtype}")
    return image.copy()


def transform_image(image, mode):
    if mode == "identity":
        transformed = image
    elif mode == "flip_v":
        transformed = image[::-1]
    elif mode == "flip_h":
        transformed = image[:, ::-1]
    elif mode == "flip_both":
        transformed = image[::-1, ::-1]
    else:
        raise ValueError(mode)
    return np.ascontiguousarray(transformed).copy()


def match_transform(rendered, target):
    modes = ("identity", "flip_v", "flip_h", "flip_both")
    errors = {mode: float(np.abs(transform_image(rendered, mode).astype(np.int16) -
                                 target.astype(np.int16)).mean()) for mode in modes}
    ranked = sorted(errors, key=errors.get)
    if errors[ranked[0]] > .5 or errors[ranked[1]] - errors[ranked[0]] < .1:
        raise RuntimeError(f"Cannot establish direct-render image convention: {errors}")
    return ranked[0], errors


def physics_state(env):
    return np.asarray(env.sim.get_state().flatten()).copy()


def image_difference(a, b):
    diff = np.abs(np.asarray(a, dtype=np.int16) - np.asarray(b, dtype=np.int16))
    return {"mae": float(diff.mean()), "max": int(diff.max()),
            "changed_pixel_fraction": float(np.any(diff != 0, axis=-1).mean())}


def render_variant(env, position, quaternion, size, mode, state_before, wrist_reference=None):
    sim = env.sim
    model, data = sim.model, sim.data
    index = fixed_camera_id(env)
    wrist_id = model.camera_name2id("robot0_eye_in_hand")
    old_positions = np.asarray(data.cam_xpos).copy()
    old_matrices = np.asarray(data.cam_xmat).copy()
    model_positions = np.asarray(model.cam_pos).copy()
    model_quats = np.asarray(model.cam_quat).copy()
    expected_position = np.asarray(position, dtype=float)
    expected_matrix = quat_rotation(quaternion).as_matrix().reshape(old_matrices[index].shape)
    other = np.arange(len(old_positions)) != index
    try:
        data.cam_xpos[index] = expected_position
        data.cam_xmat[index] = expected_matrix
        image = transform_image(direct_render(env, "agentview", size), mode)
        if not (np.allclose(data.cam_xpos[index], expected_position, atol=1e-10, rtol=0)
                and np.allclose(data.cam_xmat[index], expected_matrix, atol=1e-10, rtol=0)):
            raise RuntimeError("Renderer recomputed the camera pose instead of using the temporary world-space pose")
        if wrist_reference is not None:
            wrist = direct_render(env, "robot0_eye_in_hand", size)
            if not same_render(wrist, wrist_reference):
                raise RuntimeError(f"Third-person render changed wrist pixels: {image_difference(wrist, wrist_reference)}")
        if not np.array_equal(physics_state(env), state_before):
            raise RuntimeError("Camera render changed physics state")
        if not (np.array_equal(data.cam_xpos[other], old_positions[other])
                and np.array_equal(data.cam_xmat[other], old_matrices[other])):
            raise RuntimeError(f"Camera render changed another world-space camera pose (wrist={wrist_id})")
        if not (np.array_equal(model.cam_pos, model_positions)
                and np.array_equal(model.cam_quat, model_quats)):
            raise RuntimeError("Render changed model camera parameters")
    finally:
        data.cam_xpos[index] = old_positions[index]
        data.cam_xmat[index] = old_matrices[index]
    if not np.array_equal(physics_state(env), state_before):
        raise RuntimeError("Restoring the camera changed physics state")
    if not (np.array_equal(data.cam_xpos, old_positions)
            and np.array_equal(data.cam_xmat, old_matrices)):
        raise RuntimeError("World-space camera poses were not restored")
    return image


def replay_group(env, actions, states, cfg, camera_specs, expected_geometry=None):
    if actions.ndim != 2 or actions.shape[1] != 7 or len(actions) == 0 or len(states) == 0:
        raise ValueError("Invalid raw demonstration")
    if not np.isfinite(actions).all() or not np.isfinite(states[0]).all():
        raise ValueError("Nonfinite demonstration")
    env.seed(0)
    env.reset()
    obs = env.set_init_state(states[0])
    variants, metadata = {}, {}
    if camera_specs:
        actual = table_geometry(env)
        if expected_geometry is None or not same_geometry(expected_geometry, actual):
            raise RuntimeError("Task geometry differs from generation plan")
        for key, spec in camera_specs.items():
            pos, quat, metrics = calibrated_pose(actual, spec, cfg["camera"])
            if not metrics["geometry_valid"]:
                raise ValueError(f"Invalid planned camera pose: {key} {metrics}")
            variants[key] = (pos, quat, [])
            metadata[key] = {**metrics, "camera_pos": pos.tolist(), "camera_quat_wxyz": quat.tolist(),
                             "table_geom": actual["table_geom"],
                             "reference_distance": actual["reference_distance"]}
    data = {key: [] for key in ("image", "wrist_image", "state", "action")}
    skipped, done = 0, False
    mode = None
    size = cfg["render_size"]
    for _ in range(cfg["settle_steps"]):
        obs, _, done, _ = env.step([0, 0, 0, 0, 0, 0, -1])
    for action in actions:
        previous = data["action"][-1] if data["action"] else None
        if cfg["skip_noops"] and noop(action, previous, cfg["noop_threshold"]):
            skipped += 1
            continue
        primary = canonical_image(obs["agentview_image"])
        wrist = canonical_image(obs["robot0_eye_in_hand_image"])
        data["image"].append(primary)
        data["wrist_image"].append(wrist)
        data["state"].append(proprioception(obs).copy())
        data["action"].append(np.asarray(action, dtype=np.float32).copy())
        if variants:
            state_before = physics_state(env)
            wrist_reference = None
            if mode is None:
                mode, errors = match_transform(direct_render(env, "agentview", size), primary)
                wrist_reference = direct_render(env, "robot0_eye_in_hand", size)
                wrist_mode, wrist_errors = match_transform(wrist_reference, wrist)
                for item in metadata.values():
                    item.update({"camera_render_mode": "temporary_world_pose_no_forward",
                                 "render_transform": mode, "render_transform_mae": errors[mode],
                                 "wrist_transform": wrist_mode,
                                 "wrist_transform_mae": wrist_errors[wrist_mode]})
            for key, (pos, quat, frames) in variants.items():
                frames.append(render_variant(env, pos, quat, size, mode, state_before,
                                             wrist_reference))
        obs, _, done, _ = env.step(action.tolist())
    success = bool(env.check_success()) if hasattr(env, "check_success") else bool(done)
    success = bool(success and data["action"])
    stats = {"success": success, "raw_actions": len(actions), "skipped_noops": skipped,
             "shared_physical_replay": True}
    if not success:
        return None, {key: None for key in variants}, stats, metadata
    clean = {key: np.stack(value) for key, value in data.items()}
    results = {key: dict(clean, image=np.stack(frames)) for key, (_, _, frames) in variants.items()}
    for key, episode in results.items():
        if np.array_equal(clean["image"], episode["image"]):
            raise RuntimeError(f"Camera perturbation did not change any frame: {key}")
    return clean, results, stats, metadata


def replay(env, actions, states, cfg, perturbation=None):
    geometry = None
    if perturbation is not None:
        env.seed(0)
        env.reset()
        geometry = table_geometry(env)
    clean, changed, stats, _ = replay_group(env, actions, states, cfg,
                                            {"camera": perturbation} if perturbation else {}, geometry)
    return changed["camera"] if perturbation else clean, stats
