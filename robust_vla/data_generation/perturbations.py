import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation


def quat_rotation(quaternion):
    return Rotation.from_quat(np.asarray(quaternion, dtype=float)[[1, 2, 3, 0]])


def camera_pose(position, quaternion, spec, reference_distance):
    position = np.asarray(position, dtype=float)
    rotation = quat_rotation(quaternion)
    forward = rotation.apply([0, 0, -1])
    center = position + reference_distance * forward
    kind = spec["kind"]
    if kind == "distance":
        position = center + spec["scale"] * (position - center)
    elif kind == "orbit":
        axes = {"azimuth": [0, 0, 1], "elevation": rotation.apply([1, 0, 0])}
        delta = Rotation.from_rotvec(np.asarray(axes[spec["axis"]]) *
                                     np.deg2rad(spec["degrees"]))
        position = center + delta.apply(position - center)
        rotation = delta * rotation
    elif kind == "orientation":
        axes = {"yaw": [0, 1, 0], "pitch": [1, 0, 0], "roll": [0, 0, 1]}
        delta = Rotation.from_rotvec(np.asarray(axes[spec["axis"]]) *
                                     np.deg2rad(spec["degrees"]))
        rotation = rotation * delta
    else:
        raise ValueError(kind)
    return position, rotation.as_quat()[[3, 0, 1, 2]]


def fixed_camera_id(env):
    model = env.sim.model
    index = model.camera_name2id("agentview")
    if int(model.cam_bodyid[index]) != 0 or int(model.cam_mode[index]) != 0:
        raise RuntimeError("Expected fixed world-body agentview camera")
    return index


def table_geometry(env):
    import mujoco

    sim = env.sim
    model, data = sim.model, sim.data
    index = fixed_camera_id(env)
    pos = np.asarray(model.cam_pos[index], dtype=float)
    quat = np.asarray(model.cam_quat[index], dtype=float)
    candidates = []
    for i in range(model.ngeom):
        name = model.geom_id2name(i) or ""
        if "table" not in name.lower() or int(model.geom_type[i]) != int(mujoco.mjtGeom.mjGEOM_BOX):
            continue
        size = np.asarray(model.geom_size[i], dtype=float)
        rotation = np.asarray(data.geom_xmat[i]).reshape(3, 3)
        if min(size[:2]) < .12 or size[2] > min(size[:2]) or abs(rotation[2, 2]) < .999:
            continue
        top = np.asarray(data.geom_xpos[i], dtype=float).copy()
        top[2] += abs(rotation[2, 2]) * size[2]
        candidates.append((float(size[0] * size[1]), name, top, size[:2], rotation))
    if not candidates:
        raise RuntimeError("No horizontal tabletop geom detected")
    _, name, top, half, rotation = max(candidates, key=lambda x: x[0])
    forward = quat_rotation(quat).apply([0, 0, -1])
    if forward[2] >= -1e-8:
        raise RuntimeError("Camera is not looking down toward the tabletop")
    distance = float((top[2] - pos[2]) / forward[2])
    pivot = pos + distance * forward
    inside = rotation.T @ (pivot - top)
    if distance <= 0 or np.any(np.abs(inside[:2]) > half + .05):
        raise RuntimeError("Optical-axis/table intersection is outside the tabletop")
    return {"table_geom": name, "table_center": top.tolist(),
            "half_size_xy": half.tolist(), "table_rotation": rotation.tolist(),
            "position": pos.tolist(), "quaternion": quat.tolist(),
            "pivot": pivot.tolist(), "reference_distance": distance,
            "fovy": float(model.cam_fovy[index])}


def pose_metrics(geometry, position, quaternion):
    pos, pivot = np.asarray(position), np.asarray(geometry["pivot"])
    offset = pos - pivot
    horizontal = np.linalg.norm(offset[:2])
    elevation = float(np.degrees(np.arctan2(offset[2], horizontal)))
    center = np.asarray(geometry["table_center"])
    half = np.asarray(geometry["half_size_xy"])
    rot = np.asarray(geometry["table_rotation"])
    local = np.asarray([[x * half[0] * .7, y * half[1] * .7, 0.]
                        for x in (-1, 0, 1) for y in (-1, 0, 1)])
    grid = local @ rot.T + center
    points = quat_rotation(quaternion).inv().apply(grid - pos)
    depth = -points[:, 2]
    limit = depth * np.tan(np.deg2rad(geometry["fovy"] / 2))
    coverage = float(np.mean((depth > 0) & (np.abs(points[:, 0]) <= limit) &
                             (np.abs(points[:, 1]) <= limit)))
    original = np.asarray(geometry["position"]) - pivot
    same_side = bool(np.dot(original[:2], offset[:2]) > 0)
    return {"final_elevation_deg": elevation, "table_clearance_m": float(pos[2] - center[2]),
            "workspace_projection_coverage": coverage, "same_horizontal_side": same_side}


def calibrated_pose(geometry, spec, camera_cfg):
    pos, quat = camera_pose(geometry["position"], geometry["quaternion"], spec,
                            geometry["reference_distance"])
    metrics = pose_metrics(geometry, pos, quat)
    lo, hi = camera_cfg["physical_elevation_degrees"]
    valid = (lo - 1e-7 <= metrics["final_elevation_deg"] <= hi + 1e-7 and
             metrics["table_clearance_m"] >= camera_cfg["min_table_clearance_m"])
    if spec["kind"] == "orbit" and spec["axis"] == "elevation":
        valid = valid and metrics["same_horizontal_side"]
    metrics["geometry_valid"] = bool(valid)
    return pos, quat, metrics


def same_geometry(expected, actual):
    if expected["table_geom"] != actual["table_geom"]:
        return False
    return all(np.allclose(expected[k], actual[k], atol=1e-6, rtol=0)
               for k in ("table_center", "half_size_xy", "table_rotation", "position",
                         "quaternion", "pivot", "reference_distance", "fovy"))


def set_camera_pose(env, position, quaternion):
    index = fixed_camera_id(env)
    model = env.sim.model
    original = model.cam_pos[index].copy(), model.cam_quat[index].copy()
    try:
        model.cam_pos[index] = position
        model.cam_quat[index] = quaternion
        env.sim.forward()
    except BaseException:
        model.cam_pos[index], model.cam_quat[index] = original
        env.sim.forward()
        raise
    return index, original


def apply_camera(env, spec, reference_distance):
    model = env.sim.model
    index = fixed_camera_id(env)
    pos, quat = camera_pose(model.cam_pos[index], model.cam_quat[index], spec, reference_distance)
    return set_camera_pose(env, pos, quat)


def restore_camera(env, saved):
    index, (position, quaternion) = saved
    env.sim.model.cam_pos[index] = position
    env.sim.model.cam_quat[index] = quaternion
    env.sim.forward()


def blur_images(images, sigma):
    images = np.asarray(images)
    if images.ndim != 4 or images.shape[-1] != 3 or images.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB sequence")
    return np.stack([
        np.clip(np.rint(gaussian_filter(image.astype(np.float32),
                                      sigma=(sigma, sigma, 0), mode="reflect")), 0, 255)
        .astype(np.uint8)
        for image in images
    ])


def apply_blur(episode, spec):
    result = dict(episode)
    for view in spec["views"]:
        result[view] = blur_images(episode[view], spec["sigma"])
    return result
