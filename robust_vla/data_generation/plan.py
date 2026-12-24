import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

from .perturbations import calibrated_pose

ROLES = ("clean", "cam", "blur")
SPLITS = ("train", "val")
LIBERO_PLUS_GROUPS = ("azimuth", "azimuth_elevation", "distance", "yaw_pitch")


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
    if cfg["camera"].get("protocol") == "libero_plus":
        return validate_libero_plus(cfg)
    for section, key, minimum, maximum in (
        ("camera", "distance_scale", 1.01, 2),
        ("camera", "orbit_degrees", 15, 75),
        ("blur", "sigma", 1, 10),
    ):
        lo, hi = cfg[section][key]
        if not minimum <= lo < hi <= maximum:
            raise ValueError(f"Invalid LIBERO-Plus range: {section}.{key}")
    camera = cfg["camera"]
    if camera["pivot"] != "table_plane" or camera["reference_distance"] <= 0:
        raise ValueError("Invalid pivot or legacy diagnostic reference distance")
    axes = camera["orientation_degrees_by_axis"]
    if set(axes) != {"yaw", "pitch", "roll"}:
        raise ValueError("Expected yaw, pitch and roll ranges")
    for axis, (lo, hi) in axes.items():
        if not 2 <= lo < hi <= 10:
            raise ValueError(f"Invalid orientation range: {axis}")
    lo, hi = camera["physical_elevation_degrees"]
    if not 0 < lo < hi < 90 or not 0 < camera["min_table_clearance_m"]:
        raise ValueError("Invalid physical camera bounds")
    if not cfg["blur"]["views"] or not set(cfg["blur"]["views"]) <= {"image", "wrist_image"}:
        raise ValueError("Invalid blur views")
    return validate_common(cfg)


def validate_common(cfg):
    if type(cfg["settle_steps"]) is not int or cfg["settle_steps"] < 1 or cfg["noop_threshold"] <= 0:
        raise ValueError("Invalid replay settings")
    if not isinstance(cfg["excluded_test_configs"], list):
        raise ValueError("excluded_test_configs must be a list")
    for p in cfg["excluded_test_configs"]:
        perturbation_id(p)
    return cfg


def validate_libero_plus(cfg):
    camera, blur = cfg["camera"], cfg["blur"]
    if set(camera["group_weights"]) != set(LIBERO_PLUS_GROUPS) or \
            min(camera["group_weights"].values()) <= 0:
        raise ValueError("Expected positive weights for the four LIBERO-Plus camera groups")
    for section, key, minimum, maximum in (
        ("camera", "azimuth_degrees", 1, 75), ("camera", "distance_scale", 1.15, 2),
        ("camera", "yaw_pitch_degrees", 2, 10), ("blur", "sigma", 1, 10),
    ):
        lo, hi = cfg[section][key]
        if not minimum <= lo < hi <= maximum:
            raise ValueError(f"Invalid LIBERO-Plus range: {section}.{key}")
    if camera["elevation_degrees"] != 15:
        raise ValueError("LIBERO-Plus uses a fixed 15 degree elevation")
    if blur.get("protocol") != "libero_plus" or blur["views"] != ["image"]:
        raise ValueError("LIBERO-Plus blurs only the third-person view")
    return validate_common(cfg)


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


def sample_perturbation(cfg, role, rng, geometry=None):
    def draw(bounds):
        return round(float(rng.uniform(*bounds)), 6)

    def signed(bounds):
        return draw(bounds) * int(rng.choice([-1, 1]))

    if role == "cam":
        if geometry is None:
            raise ValueError("Camera sampling requires task geometry")
        if cfg["camera"].get("protocol") == "libero_plus":
            c = cfg["camera"]
            weights = np.array([c["group_weights"][g] for g in LIBERO_PLUS_GROUPS], dtype=float)
            group = LIBERO_PLUS_GROUPS[int(rng.choice(len(weights), p=weights / weights.sum()))]
            if group == "distance":
                return {"kind": "distance", "scale": draw(c["distance_scale"])}
            if group == "yaw_pitch":
                return {"kind": "orientation", "yaw": signed(c["yaw_pitch_degrees"]),
                        "pitch": signed(c["yaw_pitch_degrees"])}
            return {"kind": "orbit", "azimuth": signed(c["azimuth_degrees"]),
                    "elevation": c["elevation_degrees"] if group == "azimuth_elevation" else 0}
        kind = str(rng.choice(["distance", "orbit", "orientation"]))
        c = cfg["camera"]
        axis = None
        if kind == "orbit":
            axis = str(rng.choice(["azimuth", "elevation"]))
        elif kind == "orientation":
            axis = str(rng.choice(["yaw", "pitch", "roll"]))
        for _ in range(512):
            if kind == "distance":
                spec = {"kind": kind, "scale": draw(c["distance_scale"])}
            else:
                bounds = c["orbit_degrees"] if kind == "orbit" else c["orientation_degrees_by_axis"][axis]
                spec = {"kind": kind, "axis": axis, "degrees": signed(bounds)}
            if calibrated_pose(geometry, spec, c)[2]["geometry_valid"]:
                return spec
        raise ValueError(f"No physically valid {kind}/{axis} sample for task geometry")
    if role == "blur":
        spec = {"kind": "gaussian", "sigma": draw(cfg["blur"]["sigma"]),
                "views": sorted(cfg["blur"]["views"])}
        if cfg["blur"].get("protocol"):
            spec["method"] = cfg["blur"]["protocol"]
        return spec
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
                                p = sample_perturbation(cfg, role, rng, task.get("camera_geometry"))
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
