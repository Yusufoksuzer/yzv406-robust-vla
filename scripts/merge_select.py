"""Shortlist merged candidates from offline scores, roll them out on validation scenes, select one per rule.

Offline scores come from notebooks/screen_candidates.ipynb. Re-running resumes: finished rollouts are
skipped by the harness and each merged model is deleted after its rollouts to save disk.
Run with the simulator environment (same environment variables as rollout_eval.py).
"""
import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robust_vla.checkpoints import read_json  # noqa: E402


def cli(*args):
    subprocess.run([sys.executable, "-m", "robust_vla", *map(str, args)], check=True, cwd=ROOT)


def finished(rollouts, model, conditions, trials):
    if not rollouts.exists():
        return False
    with rollouts.open(newline="") as fp:
        n = sum(r["model"] == model and r["condition"] in conditions for r in csv.DictReader(fp))
    return n >= 10 * trials * len(conditions)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "cam-adapter", "blur-adapter", "offline", "work"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--grid-config", default=str(ROOT / "configs/merging.pilot.json"))
    p.add_argument("--config", default=str(ROOT / "configs/perturbations.blur_main.json"))
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--trials", type=int, default=10, help="Validation scenes per task and condition")
    p.add_argument("--dry-run", action="store_true", help="Stop after listing the shortlist")
    a = p.parse_args()
    base, work = Path(a.base).resolve(), Path(a.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    for role, adapter in (("cam", a.cam_adapter), ("blur", a.blur_adapter)):
        if not (work / f"{role}.npz").exists():
            cli("extract", "--base", base, "--adapter", Path(adapter).resolve(), "--output", work / f"{role}.npz")
    cli("grid", "--config", Path(a.grid_config).resolve(), "--output", work / "grid.json")
    cli("shortlist", "--grid", work / "grid.json", "--offline", Path(a.offline).resolve(),
        "--output", work / "shortlist.json", "--top-k", a.top_k)
    shortlist = read_json(work / "shortlist.json")
    rollouts = work / "validation_rollouts.csv"
    print(f"{len(shortlist)} candidates, {len(shortlist) * 20 * a.trials} validation episodes:",
          ", ".join(c["id"] for c in shortlist), flush=True)
    if a.dry_run:
        return
    for c in shortlist:
        cid = c["id"]
        if finished(rollouts, cid, ("cam", "blur"), a.trials):
            continue
        model, delta = work / "models" / cid, work / "deltas" / f"{cid}.npz"
        if not (model / "merge_manifest.json").exists():
            shutil.rmtree(model, ignore_errors=True)
            cli("merge", "--cam", work / "cam.npz", "--blur", work / "blur.npz",
                "--candidates", work / "shortlist.json", "--candidate-id", cid, "--output", delta)
            cli("export", "--base", base, "--delta", delta, "--output", model)
        # The harness names its CSV rollouts.csv; one directory collects every candidate.
        subprocess.run([sys.executable, str(ROOT / "scripts/rollout_eval.py"), "--checkpoint", str(model),
                        "--model", cid, "--split", "validation", "--conditions", "cam", "blur",
                        "--trials", str(a.trials), "--config", a.config, "--out", str(work / "rollouts")],
                       check=True)
        shutil.copyfile(work / "rollouts" / "rollouts.csv", rollouts)
        shutil.rmtree(model)
        delta.unlink()
    cli("validation-scores", "--rollouts", rollouts, "--output", work / "validation_scores.csv")
    cli("select", "--shortlist", work / "shortlist.json", "--rollouts", work / "validation_scores.csv",
        "--output", work / "selected.json")
    print((work / "selected.json").read_text())


if __name__ == "__main__":
    main()
