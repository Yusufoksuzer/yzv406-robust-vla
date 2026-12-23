import importlib.metadata
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .episodes import existing_result, read_episode, save_result, record_path
from .perturbations import apply_blur, table_geometry
from .plan import build_plan, file_hash, fingerprint, read_json, validate_config, write_json
from .replay import create_env, replay_group


def describe_geometry(task, cfg):
    env = create_env(task, cfg)
    try:
        env.seed(0)
        env.reset()
        return table_geometry(env)
    finally:
        env.close()


def prepare(raw_dir, root, config, pilot=False, limit=None, task_ids=None):
    import h5py
    from libero.libero import benchmark

    cfg = validate_config(read_json(config))
    raw_dir, root = Path(raw_dir), Path(root)
    suite = benchmark.get_benchmark_dict()[cfg["suite"]]()
    if suite.n_tasks != cfg["expected_tasks"]:
        raise ValueError(f"Unexpected number of tasks: {suite.n_tasks}")
    ids = list(range(suite.n_tasks)) if task_ids is None else sorted(set(task_ids))
    if not ids or any(i not in range(suite.n_tasks) for i in ids):
        raise ValueError("Invalid task ids")
    if not pilot and len(ids) != suite.n_tasks:
        raise ValueError("Full generation requires all ten tasks")
    tasks, descriptors = {}, []
    for i in ids:
        task = suite.get_task(i)
        filename = f"{task.name}_demo.hdf5"
        path = raw_dir / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        with h5py.File(path, "r") as f:
            demos = list(f["data"].keys())
        geometry = describe_geometry(task, cfg)
        descriptors.append({"task_id": i, "name": task.name, "language": task.language,
                            "filename": filename, "sha256": file_hash(path), "demos": sorted(demos),
                            "camera_geometry": geometry})
        tasks[i] = task
        print(f"Task {i}: {geometry['table_geom']}, pivot distance "
              f"{geometry['reference_distance']:.4f} m", flush=True)
    jobs = build_plan(cfg, descriptors, pilot=pilot, limit=limit)
    versions = {}
    for name in ("libero", "robosuite", "mujoco", "numpy", "scipy", "h5py"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not-installed-as-distribution"
    code_dir = Path(__file__).parent
    plan = {"schema_version": 2, "config": cfg, "pilot": pilot, "limit": limit,
            "tasks": descriptors, "jobs": jobs, "versions": versions,
            "code_sha256": {p.name: file_hash(p) for p in sorted(code_dir.glob("*.py"))}}
    plan["plan_id"] = fingerprint(plan)
    plan_path = root / "plan.json"
    if plan_path.exists():
        if read_json(plan_path) != plan:
            raise ValueError("Existing generation plan differs. Use a new output directory.")
    else:
        if root.exists() and any(root.iterdir()):
            raise ValueError(f"Output directory is not empty: {root}")
        write_json(plan_path, plan)
    return plan, tasks


def check_existing_episode(root, job, record, data, size):
    if record["success"] != (data is not None):
        raise RuntimeError(f"Replayed outcome differs from saved record: {job['id']}")
    if data is None:
        return
    saved = read_episode(root, job, size)
    if any(not np.array_equal(saved[key], data[key]) for key in saved):
        raise RuntimeError(f"Partial replay differs from saved episode: {job['id']}. "
                           "Keep existing data; use a fresh run if the backend changed.")


def generate(raw_dir, root, config, pilot=False, limit=None, task_ids=None, plan_only=False):
    import h5py

    plan, tasks = prepare(raw_dir, root, config, pilot, limit, task_ids)
    jobs, cfg = plan["jobs"], plan["config"]
    print(f"Plan {plan['plan_id']}: {len(jobs)} episodes "
          f"{dict(Counter(j['role'] + '/' + j['split'] for j in jobs))}", flush=True)
    if plan_only:
        return
    root, raw_dir = Path(root), Path(raw_dir)
    size = cfg["render_size"]
    summary = Counter()
    n_replays = 0
    started = time.monotonic()
    for descriptor in plan["tasks"]:
        task_id = descriptor["task_id"]
        groups = defaultdict(list)
        for job in jobs:
            if job["task_id"] == task_id:
                groups[job["source_id"]].append(job)
        env = None
        try:
            with h5py.File(raw_dir / descriptor["filename"], "r") as f:
                for source_jobs in groups.values():
                    records = {j["id"]: existing_result(root, j) for j in source_jobs}
                    physical = [j for j in source_jobs if j["role"] in ("clean", "cam")]
                    cameras = [j for j in physical if j["role"] == "cam"]
                    clean_job = next(j for j in physical if j["role"] == "clean")
                    clean = None
                    if any(records[j["id"]] is None for j in physical):
                        if any(record is not None for record in records.values()):
                            print(f"Replaying incomplete group: {clean_job['source_id']}", flush=True)
                            for j in source_jobs:
                                record_path(root, j).unlink(missing_ok=True)
                            records = {j["id"]: None for j in source_jobs}
                        if env is None:
                            env = create_env(tasks[task_id], cfg)
                        demo = f["data"][clean_job["demo"]]
                        clean, camera_data, stats, metadata = replay_group(
                            env, np.asarray(demo["actions"]), np.asarray(demo["states"]), cfg,
                            {j["id"]: j["perturbation"] for j in cameras},
                            descriptor["camera_geometry"])
                        n_replays += 1
                        datasets = {clean_job["id"]: clean, **camera_data}
                        for j in physical:
                            if records[j["id"]] is not None:
                                check_existing_episode(root, j, records[j["id"]], datasets[j["id"]], size)
                        for j in physical:
                            jid = j["id"]
                            if records[jid] is None:
                                info = {**stats, "shared_source": clean_job["id"]}
                                if j["role"] == "cam":
                                    info["camera_geometry"] = metadata[jid]
                                records[jid] = save_result(root, j, datasets[jid], info, size)
                        del camera_data, datasets
                    parent = records[clean_job["id"]]
                    for j in source_jobs:
                        jid = j["id"]
                        if j["role"] == "blur" and records[jid] is None:
                            episode = None
                            if parent["success"]:
                                if clean is None:
                                    clean = read_episode(root, clean_job, size)
                                episode = apply_blur(clean, j["perturbation"])
                            info = {"success": parent["success"],
                                    "raw_actions": parent["raw_actions"],
                                    "skipped_noops": parent["skipped_noops"],
                                    "derived_from": clean_job["id"]}
                            records[jid] = save_result(root, j, episode, info, size)
                            del episode
                        record = records[jid]
                        summary[(j["role"], j["split"], str(record["success"]))] += 1
                        print(f"{sum(summary.values())}/{len(jobs)} {jid} "
                              f"success={record['success']} steps={record['transitions']}", flush=True)
                    del clean
        finally:
            if env is not None:
                env.close()
    report = {"/".join(k): v for k, v in sorted(summary.items())}
    write_json(root / "replay_summary.json", report)
    write_json(root / "shared_replay_report.json",
               {"physical_replays_this_execution": n_replays, "planned_sources":
                len({j["source_id"] for j in jobs}), "seconds_this_execution": time.monotonic()-started})
    print(report, flush=True)
