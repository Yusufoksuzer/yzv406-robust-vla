import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation


def camera_pose(position, quaternion, spec, reference_distance):
    position = np.asarray(position, dtype=float)
    quaternion = np.asarray(quaternion, dtype=float)
    rotation = Rotation.from_quat(quaternion[[1, 2, 3, 0]])
    forward = rotation.apply([0, 0, -1])
    center = position + reference_distance * forward
    kind = spec["kind"]
    if kind == "distance":
        position = center + spec["scale"] * (position - center)
    elif kind == "orbit":
        axis = ([0, 0, 1] if spec["axis"] == "azimuth"
                else rotation.apply([1, 0, 0]))
        delta = Rotation.from_rotvec(np.asarray(axis) * np.deg2rad(spec["degrees"]))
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


def apply_camera(env, spec, reference_distance):
    sim = env.sim
    model = sim.model
    camera_id = model.camera_name2id("agentview")
    if int(model.cam_bodyid[camera_id]) != 0 or int(model.cam_mode[camera_id]) != 0:
        raise RuntimeError("Expected fixed world-body agentview camera")
    original = (model.cam_pos[camera_id].copy(), model.cam_quat[camera_id].copy())
    position, quaternion = camera_pose(*original, spec, reference_distance)
    model.cam_pos[camera_id] = position
    model.cam_quat[camera_id] = quaternion
    sim.forward()
    return camera_id, original


def restore_camera(env, saved):
    camera_id, (position, quaternion) = saved
    env.sim.model.cam_pos[camera_id] = position
    env.sim.model.cam_quat[camera_id] = quaternion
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
