import importlib.metadata
from collections import Counter
from pathlib import Path

import numpy as np

from .episodes import existing_result, read_episode, save_result
from .perturbations import apply_blur
from .plan import build_plan, file_hash, fingerprint, read_json, validate_config, write_json
from .replay import create_env, replay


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
        raise ValueError("Full generation must include all ten tasks")
    tasks = {}
    descriptors = []
    for i in ids:
        task = suite.get_task(i)
        filename = f"{task.name}_demo.hdf5"
        path = raw_dir / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        with h5py.File(path, "r") as f:
            demos = list(f["data"].keys())
        descriptors.append({"task_id": i, "name": task.name, "language": task.language,
                            "filename": filename, "sha256": file_hash(path), "demos": sorted(demos)})
        tasks[i] = task
    jobs = build_plan(cfg, descriptors, pilot=pilot, limit=limit)
    versions = {}
    for name in ("libero", "robosuite", "mujoco", "numpy", "scipy", "h5py"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not-installed-as-distribution"
    code_dir = Path(__file__).parent
    plan = {"schema_version": 1, "config": cfg, "pilot": pilot, "limit": limit,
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


def generate(raw_dir, root, config, pilot=False, limit=None, task_ids=None, plan_only=False):
    import h5py

    plan, tasks = prepare(raw_dir, root, config, pilot, limit, task_ids)
    jobs, cfg = plan["jobs"], plan["config"]
    print(f"Plan {plan['plan_id']}: {len(jobs)} episodes "
          f"{dict(Counter(j['role'] + '/' + j['split'] for j in jobs))}", flush=True)
    if plan_only:
        return
    root, raw_dir = Path(root), Path(raw_dir)
    summary = Counter()
    for descriptor in plan["tasks"]:
        task_id = descriptor["task_id"]
        task_jobs = [j for j in jobs if j["task_id"] == task_id]
        env = None
        clean_jobs = {j["source_id"]: j for j in task_jobs if j["role"] == "clean"}
        try:
            with h5py.File(raw_dir / descriptor["filename"], "r") as f:
                for job in task_jobs:
                    record = existing_result(root, job)
                    if record is None:
                        if job["role"] == "blur":
                            clean = clean_jobs[job["source_id"]]
                            parent = existing_result(root, clean)
                            if parent is None:
                                raise RuntimeError("Clean replay must precede blur")
                            episode = None
                            if parent["success"]:
                                episode = apply_blur(read_episode(root, clean, cfg["render_size"]),
                                                     job["perturbation"])
                            stats = {"success": parent["success"],
                                     "raw_actions": parent["raw_actions"],
                                     "skipped_noops": parent["skipped_noops"],
                                     "derived_from": clean["id"]}
                        else:
                            if env is None:
                                env = create_env(tasks[task_id], cfg)
                            demo = f["data"][job["demo"]]
                            episode, stats = replay(env, np.asarray(demo["actions"]),
                                                    np.asarray(demo["states"]), cfg,
                                                    job["perturbation"])
                        record = save_result(root, job, episode, stats, cfg["render_size"])
                    summary[(job["role"], job["split"], str(record["success"]))] += 1
                    print(f"{sum(summary.values())}/{len(jobs)} {job['id']} "
                          f"success={record['success']} steps={record['transitions']}", flush=True)
        finally:
            if env is not None:
                env.close()
    report = {"/".join(k): v for k, v in sorted(summary.items())}
    write_json(root / "replay_summary.json", report)
    print(report, flush=True)
