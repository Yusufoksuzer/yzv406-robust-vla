from pathlib import Path

import numpy as np

from .episodes import load_complete, read_episode, validate_episode
from .plan import ROLES, SPLITS, perturbation_id, read_json, write_json

DATASET_NAMES = {role: f"libero_spatial_{role}" for role in ROLES}


def make_builders(tfds):
    class ReplayBuilder(tfds.core.GeneratorBasedBuilder, skip_registration=True):
        VERSION = tfds.core.Version("1.0.0")

        def __init__(self, *, staging, records, size, **kwargs):
            self.staging = staging
            self.records = records
            self.size = size
            super().__init__(**kwargs)

        def _info(self):
            f = tfds.features
            image = lambda: f.Image(shape=(self.size, self.size, 3), encoding_format="png")
            return tfds.core.DatasetInfo(
                builder=self,
                description="Successful LIBERO-Spatial demonstration replays.",
                features=f.FeaturesDict({
                    "steps": f.Dataset({
                        "observation": {
                            "image": image(),
                            "wrist_image": image(),
                            "state": f.Tensor(shape=(8,), dtype=np.float32),
                        },
                        "action": f.Tensor(shape=(7,), dtype=np.float32),
                        "language_instruction": f.Text(),
                        "is_first": np.bool_, "is_last": np.bool_, "is_terminal": np.bool_,
                        "reward": np.float32, "discount": np.float32,
                    }),
                    "episode_metadata": {
                        "episode_id": f.Text(), "source_id": f.Text(),
                        "task_id": np.int32, "split": f.Text(), "role": f.Text(),
                        "variant": np.int32, "perturbation_id": f.Text(),
                    },
                }),
            )

        def _split_generators(self, dl_manager):
            return {split: self._generate_examples(split) for split in SPLITS}

        def _generate_examples(self, split):
            for job in self.records:
                if job["split"] != split or not job["success"]:
                    continue
                data = read_episode(self.staging, job, self.size)
                n = validate_episode(data, self.size)
                steps = []
                for i in range(n):
                    last = i == n - 1
                    steps.append({
                        "observation": {k: data[k][i] for k in ("image", "wrist_image", "state")},
                        "action": data["action"][i],
                        "language_instruction": job["language_instruction"],
                        "is_first": i == 0, "is_last": last, "is_terminal": last,
                        "reward": float(last), "discount": 0.0 if last else 1.0,
                    })
                meta = {k: job[k] for k in ("source_id", "task_id", "split", "role", "variant")}
                meta.update(episode_id=job["id"], perturbation_id=job["perturbation_id"] or "")
                yield job["id"], {"steps": steps, "episode_metadata": meta}

    class LiberoSpatialClean(ReplayBuilder, skip_registration=True):
        pass

    class LiberoSpatialCam(ReplayBuilder, skip_registration=True):
        pass

    class LiberoSpatialBlur(ReplayBuilder, skip_registration=True):
        pass

    return dict(zip(ROLES, (LiberoSpatialClean, LiberoSpatialCam, LiberoSpatialBlur)))


def summarize(records):
    manifest = {}
    for role in ROLES:
        manifest[role] = {"name": DATASET_NAMES[role]}
        for split in SPLITS:
            subset = [r for r in records if r["role"] == role and r["split"] == split and r["success"]]
            manifest[role][f"{split}_transitions"] = sum(r["transitions"] for r in subset)
            manifest[role][f"{split}_trajectories"] = len(subset)
            if not subset:
                raise ValueError(f"No successful {role}/{split} trajectories")
    return manifest


def verify_staged_pairs(staging, plan, records):
    size = plan["config"]["render_size"]
    parents = {r["source_id"]: r for r in records if r["role"] == "clean"}
    totals = {"paired_camera": 0, "camera_without_successful_clean": 0,
              "paired_blur": 0, "max_camera_state_difference": 0.0,
              "max_camera_wrist_pixel_difference": 0}
    for rec in records:
        if rec["role"] == "clean":
            continue
        parent = parents[rec["source_id"]]
        if rec["success"] != parent["success"]:
            raise ValueError(f"Derived episode success differs from clean parent: {rec['id']}")
        if not rec["success"]:
            continue
        if not parent["success"]:
            totals["camera_without_successful_clean"] += 1
            continue
        clean = read_episode(staging, parent, size)
        changed = read_episode(staging, rec, size)
        if not np.array_equal(clean["action"], changed["action"]):
            raise ValueError(f"Action labels changed in {rec['id']}")
        if rec["role"] == "blur":
            if not np.array_equal(clean["state"], changed["state"]):
                raise ValueError(f"Blur changed proprioception: {rec['id']}")
            views = rec["perturbation"]["views"]
            for key in ("image", "wrist_image"):
                same = np.array_equal(clean[key], changed[key])
                if key not in views and not same:
                    raise ValueError(f"Blur altered an excluded view: {rec['id']}")
            if all(np.array_equal(clean[key], changed[key]) for key in views):
                raise ValueError(f"Blur did not alter any selected image: {rec['id']}")
            totals["paired_blur"] += 1
        else:
            if np.array_equal(clean["image"], changed["image"]):
                raise ValueError(f"Camera did not alter the rendered image: {rec['id']}")
            state_diff = np.max(np.abs(clean["state"] - changed["state"]))
            wrist_diff = np.max(np.abs(clean["wrist_image"].astype(np.int16)
                                       - changed["wrist_image"].astype(np.int16)))
            totals["max_camera_state_difference"] = max(
                totals["max_camera_state_difference"], float(state_diff))
            totals["max_camera_wrist_pixel_difference"] = max(
                totals["max_camera_wrist_pixel_difference"], int(wrist_diff))
            if state_diff != 0 or wrist_diff != 0:
                raise ValueError(f"Shared replay camera labels or wrist changed: {rec['id']}")
            totals["paired_camera"] += 1
    return totals


def export(staging, output):
    import tensorflow as tf
    import tensorflow_datasets as tfds

    tf.config.set_visible_devices([], "GPU")
    plan, records = load_complete(staging, verify_hash=True)
    staging, output = Path(staging).resolve(), Path(output).resolve()
    if staging == output:
        raise ValueError("Use distinct staging and RLDS output directories")
    expected = summarize(records)
    diagnostics = verify_staged_pairs(staging, plan, records)
    identity = {"plan_id": plan["plan_id"], "pilot": plan["pilot"],
                "manifest": expected}
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "export_plan.json"
    if marker.exists() and read_json(marker) != identity:
        raise ValueError("Existing export belongs to a different generation plan")
    if not marker.exists() and any(output.iterdir()):
        raise ValueError("Export output directory is not empty")
    write_json(marker, identity)
    for role, cls in make_builders(tfds).items():
        builder = cls(staging=staging, records=[r for r in records if r["role"] == role],
                      size=plan["config"]["render_size"], data_dir=str(output))
        if builder.name != DATASET_NAMES[role]:
            raise RuntimeError(f"Unexpected TFDS builder name {builder.name}")
        builder.download_and_prepare()
    write_json(output / "generation_manifest.json", expected)
    write_json(output / "generation_plan.json", plan)
    write_json(output / "replay_records.json", records)
    write_json(output / "paired_replay_diagnostics.json", diagnostics)
    print(expected, flush=True)


def verify_export(output, full=True):
    import tensorflow as tf
    import tensorflow_datasets as tfds

    tf.config.set_visible_devices([], "GPU")
    output = Path(output).resolve()
    plan = read_json(output / "generation_plan.json")
    records = read_json(output / "replay_records.json")
    expected = summarize(records)
    if expected != read_json(output / "generation_manifest.json"):
        raise ValueError("Manifest counts disagree with replay records")
    expected_jobs = {r["id"]: r for r in plan["jobs"]}
    actual_jobs = {r["id"]: r for r in records}
    if len(actual_jobs) != len(records) or set(expected_jobs) != set(actual_jobs):
        raise ValueError("Replay records do not match planned episode IDs")
    for key, job in expected_jobs.items():
        if any(actual_jobs[key].get(k) != v for k, v in job.items()):
            raise ValueError(f"Record differs from plan: {key}")
    source_splits = {}
    perturbation_ids = set()
    excluded = {perturbation_id(p) for p in plan["config"]["excluded_test_configs"]}
    for job in plan["jobs"]:
        previous = source_splits.setdefault(job["source_id"], job["split"])
        if previous != job["split"]:
            raise ValueError("Train/val demonstration leakage")
        pid = job["perturbation_id"]
        if pid is not None:
            if pid in perturbation_ids or pid in excluded or pid != perturbation_id(job["perturbation"]):
                raise ValueError("Duplicate perturbation configuration")
            perturbation_ids.add(pid)
    results = {}
    size = plan["config"]["render_size"]
    for role in ROLES:
        name = DATASET_NAMES[role]
        direct = tfds.builder_from_directory(str(output / name / "1.0.0"))
        builder = tfds.builder(name, data_dir=str(output))
        if str(builder.data_dir) != str(direct.data_dir):
            raise ValueError(f"TFDS name lookup failed for {name}")
        for split in SPLITS:
            subset = {r["id"]: r for r in records
                      if r["role"] == role and r["split"] == split and r["success"]}
            if builder.info.splits[split].num_examples != len(subset):
                raise ValueError(f"TFDS split count mismatch: {name}/{split}")
            n_steps = 0
            seen = set()
            for ep in builder.as_dataset(split=split, shuffle_files=False):
                eid = ep["episode_metadata"]["episode_id"].numpy().decode()
                if eid not in subset or eid in seen:
                    raise ValueError(f"Unexpected episode {eid}")
                seen.add(eid)
                rec = subset[eid]
                for field in ("source_id", "split", "role"):
                    if ep["episode_metadata"][field].numpy().decode() != rec[field]:
                        raise ValueError(f"Metadata mismatch {eid}/{field}")
                count = 0
                for step in ep["steps"]:
                    obs = step["observation"]
                    action = step["action"].numpy()
                    state = obs["state"].numpy()
                    if (action.shape != (7,) or state.shape != (8,)
                            or not np.isfinite(action).all() or not np.isfinite(state).all()):
                        raise ValueError(f"Invalid step {eid}/{count}")
                    for k in ("image", "wrist_image"):
                        if tuple(obs[k].shape) != (size, size, 3) or obs[k].dtype != tf.uint8:
                            raise ValueError(f"Invalid image {eid}/{count}/{k}")
                    if step["language_instruction"].numpy().decode() != rec["language_instruction"]:
                        raise ValueError(f"Instruction mismatch {eid}/{count}")
                    last = count == rec["transitions"] - 1
                    if (bool(step["is_first"].numpy()) != (count == 0)
                            or bool(step["is_last"].numpy()) != last
                            or bool(step["is_terminal"].numpy()) != last):
                        raise ValueError(f"Invalid episode flags {eid}/{count}")
                    count += 1
                if count != rec["transitions"]:
                    raise ValueError(f"Transition count mismatch {eid}")
                n_steps += count
                if not full:
                    break
            if full and (seen != set(subset)
                         or n_steps != expected[role][f"{split}_transitions"]):
                raise ValueError(f"Full coverage mismatch {name}/{split}")
            results[f"{role}/{split}"] = {"checked_trajectories": len(seen),
                                         "checked_transitions": n_steps}
    report = {"plan_id": plan["plan_id"], "pilot": plan["pilot"],
              "full_scan": full, "checks": results,
              "test_exclusions_supplied": bool(plan["config"]["excluded_test_configs"])}
    write_json(output / "data_validation_report.json", report)
    print(report, flush=True)
    return report
