import os
from pathlib import Path

import numpy as np

from .plan import file_hash, read_json, write_json


def validate_episode(data, size):
    expected = {"image", "wrist_image", "state", "action"}
    if set(data) != expected:
        raise ValueError(f"Unexpected episode keys: {set(data)}")
    n = data["action"].shape[0]
    if n < 1:
        raise ValueError("Empty episode")
    for key in ("image", "wrist_image"):
        if data[key].shape != (n, size, size, 3) or data[key].dtype != np.uint8:
            raise ValueError(f"Invalid {key}: {data[key].shape}, {data[key].dtype}")
    for key, width in (("state", 8), ("action", 7)):
        value = data[key]
        if value.shape != (n, width) or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"Invalid {key}")
    return n


def episode_path(root, job):
    return Path(root) / "episodes" / (job["id"] + ".npz")


def record_path(root, job):
    return Path(root) / "records" / (job["id"] + ".json")


def read_episode(root, job, size):
    with np.load(episode_path(root, job), allow_pickle=False) as f:
        data = {key: f[key] for key in f.files}
    validate_episode(data, size)
    return data


def save_result(root, job, episode, stats, size):
    path = episode_path(root, job)
    record = {**job, **stats}
    if bool(stats["success"]) != (episode is not None):
        raise ValueError("Inconsistent success status")
    if episode is not None:
        record["transitions"] = validate_episode(episode, size)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **episode)
        os.replace(tmp, path)
        record["sha256"] = file_hash(path)
    else:
        record["transitions"] = 0
        path.unlink(missing_ok=True)
    write_json(record_path(root, job), record)
    return record


def existing_result(root, job, verify_hash=True):
    record_file = record_path(root, job)
    if not record_file.exists():
        return None
    record = read_json(record_file)
    if any(record.get(k) != v for k, v in job.items()):
        raise ValueError(f"Record differs from generation plan: {record_file}")
    if record["success"]:
        path = episode_path(root, job)
        if not path.is_file() or (verify_hash and file_hash(path) != record["sha256"]):
            raise ValueError(f"Missing or corrupt episode: {path}")
    elif record["transitions"] != 0 or episode_path(root, job).exists():
        raise ValueError(f"Invalid failure record: {record_file}")
    return record


def load_complete(root, verify_hash=True):
    root = Path(root)
    plan = read_json(root / "plan.json")
    records = []
    for job in plan["jobs"]:
        record = existing_result(root, job, verify_hash)
        if record is None:
            raise ValueError(f"Generation incomplete: {job['id']}")
        records.append(record)
    return plan, records
