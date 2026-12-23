import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

ROLES = ("clean", "cam", "blur")
SPLITS = ("train", "val")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def validate_config(cfg):
    if cfg["suite"] != "libero_spatial":
        raise ValueError("Only libero_spatial is supported")
    for key in ("expected_tasks", "expected_demos_per_task", "validation_demos_per_task",
                "train_variants", "val_variants", "render_size"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(key)
    if cfg["expected_demos_per_task"] <= cfg["validation_demos_per_task"]:
        raise ValueError("Validation must leave training demonstrations")
    seeds = cfg["seeds"]
    if set(seeds) != {"train", "val", "pilot", "test"} or len(set(seeds.values())) != 4:
        raise ValueError("Four disjoint seed namespaces required")
    if any(type(s) is not int or s < 0 for s in seeds.values()):
        raise ValueError("Seeds must be nonnegative integers")
    for section, key, minimum, maximum in (
        ("camera", "distance_scale", 1.01, 2),
        ("camera", "orbit_degrees", 15, 75),
        ("camera", "orientation_degrees", 2, 10),
        ("blur", "sigma", 1, 10),
    ):
        lo, hi = cfg[section][key]
        if not minimum <= lo < hi <= maximum:
            raise ValueError(f"Invalid LIBERO-Plus range: {section}.{key}")
    if cfg["camera"]["reference_distance"] <= 0:
        raise ValueError("Invalid reference distance")
    if not cfg["blur"]["views"] or not set(cfg["blur"]["views"]) <= {"image", "wrist_image"}:
        raise ValueError("Invalid blur views")
    if type(cfg["settle_steps"]) is not int or cfg["settle_steps"] < 0 or cfg["noop_threshold"] <= 0:
        raise ValueError("Invalid replay settings")
    if not isinstance(cfg["excluded_test_configs"], list):
        raise ValueError("excluded_test_configs must be a list")
    for p in cfg["excluded_test_configs"]:
        perturbation_id(p)
    return cfg


def split_demos(keys, expected, n_val):
    if len(keys) != expected or any(not re.fullmatch(r"demo_\d+", k) for k in keys):
        raise ValueError(f"Expected {expected} numbered demonstration groups, got {len(keys)}")
    ordered = sorted(keys, key=lambda k: int(k.split("_")[-1]))
    if [int(k.split("_")[-1]) for k in ordered] != list(range(expected)):
        raise ValueError("Demonstrations must be numbered consecutively from zero")
    return {"train": ordered[:-n_val], "val": ordered[-n_val:]}


def perturbation_id(p):
    if p.get("kind") not in ("distance", "orbit", "orientation", "gaussian"):
        raise ValueError(f"Invalid perturbation: {p}")
    return fingerprint(p)


def sample_perturbation(cfg, role, rng):
    def draw(bounds):
        return round(float(rng.uniform(*bounds)), 6)

    def signed(bounds):
        return draw(bounds) * int(rng.choice([-1, 1]))

    if role == "cam":
        kind = str(rng.choice(["distance", "orbit", "orientation"]))
        c = cfg["camera"]
        if kind == "distance":
            return {"kind": kind, "scale": draw(c["distance_scale"])}
        if kind == "orbit":
            return {"kind": kind, "axis": str(rng.choice(["azimuth", "elevation"])),
                    "degrees": signed(c["orbit_degrees"])}
        return {"kind": kind, "axis": str(rng.choice(["yaw", "pitch", "roll"])),
                "degrees": signed(c["orientation_degrees"])}
    if role == "blur":
        return {"kind": "gaussian", "sigma": draw(cfg["blur"]["sigma"]),
                "views": sorted(cfg["blur"]["views"])}
    raise ValueError(role)


def build_plan(cfg, tasks, pilot=False, limit=None):
    validate_config(cfg)
    if limit is not None and (not pilot or limit < 1):
        raise ValueError("Demonstration limits are only valid for pilot runs")
    if not pilot and len(tasks) != cfg["expected_tasks"]:
        raise ValueError("Full generation requires all tasks")
    seen = {perturbation_id(p) for p in cfg["excluded_test_configs"]}
    result = []
    for task in sorted(tasks, key=lambda x: x["task_id"]):
        task_id = task["task_id"]
        splits = split_demos(task["demos"], cfg["expected_demos_per_task"],
                             cfg["validation_demos_per_task"])
        for split, demos in splits.items():
            for demo in demos[:limit]:
                source_id = f"task{task_id:02d}_{demo}"
                demo_index = int(demo.split("_")[-1])
                for role_i, role in enumerate(ROLES):
                    count = 1 if role == "clean" else cfg[f"{split}_variants"]
                    for variant in range(count):
                        p, pid, seed = None, None, None
                        if role != "clean":
                            namespace = cfg["seeds"]["pilot" if pilot else split]
                            for attempt in range(100):
                                entropy = [namespace, SPLITS.index(split), task_id,
                                           demo_index, role_i, variant, attempt]
                                rng = np.random.default_rng(np.random.SeedSequence(entropy))
                                p = sample_perturbation(cfg, role, rng)
                                pid = perturbation_id(p)
                                if pid not in seen:
                                    seen.add(pid)
                                    seed = entropy
                                    break
                            else:
                                raise RuntimeError("Cannot draw a disjoint perturbation")
                        result.append({"id": f"{source_id}_{role}_{variant:02d}",
                                       "source_id": source_id, "task_id": task_id,
                                       "demo": demo, "split": split, "role": role,
                                       "variant": variant, "perturbation": p,
                                       "perturbation_id": pid, "seed_entropy": seed,
                                       "language_instruction": task["language"]})
    return result
