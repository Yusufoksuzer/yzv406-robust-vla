import argparse, csv, io, time
from pathlib import Path

import imageio
import numpy as np
import tensorflow as tf
tf.config.set_visible_devices([], "GPU")
from libero.libero import benchmark

import experiments.robot.libero.run_libero_eval as ev

FIELDS = ["model", "split", "condition", "task_id", "trial_id", "seed", "initial_state_id", "success", "steps", "seconds"]

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True)
p.add_argument("--out", required=True)
p.add_argument("--tasks", type=int, nargs="+", default=list(range(10)))
p.add_argument("--trials", type=int, default=10)
p.add_argument("--first-state", type=int, default=40)
args = p.parse_args()
assert args.first_state + args.trials <= 50

out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
results = out / "rollouts.csv"
rows = list(csv.DictReader(results.open())) if results.exists() else []
done = {(int(r["task_id"]), int(r["trial_id"])) for r in rows}

cfg = ev.GenerateConfig(pretrained_checkpoint=args.checkpoint, task_suite_name="libero_spatial",
                        use_pro_version=False, num_trials_per_task=args.trials, seed=7)
ev.set_seed_everywhere(cfg.seed)
model, head, projector, noisy, processor = ev.initialize_model(cfg)
size = ev.get_image_resize_size(cfg)
suite = ev.benchmark.get_benchmark_dict()["libero_spatial"]()

for task_id in args.tasks:
    todo = [i for i in range(args.trials) if (task_id, i) not in done]
    if not todo:
        continue
    states = suite.get_task_init_states(task_id)
    env, text = ev.get_libero_env(suite.get_task(task_id), cfg.model_family, resolution=cfg.env_img_res)
    for trial in todo:
        state_id = args.first_state + trial
        log = io.StringIO()
        start = time.time()
        success, frames = ev.run_episode(cfg, env, text, model, size, processor, head, projector, noisy,
                                         states[state_id], log)
        # run_episode hataları yutup "başarısız" sayıyor; burada durduruyoruz.
        if "Episode error" in log.getvalue():
            raise RuntimeError(log.getvalue())
        seconds = time.time() - start
        row = dict(model="B1", split="pilot", condition="clean", task_id=task_id, trial_id=trial,
                   seed=cfg.seed, initial_state_id=state_id, success=int(success),
                   steps=len(frames), seconds=round(seconds, 1))
        new = not results.exists()
        with results.open("a", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
        rows.append(row)
        if trial == 0:
            imageio.mimsave(out / f"task{task_id:02d}_success{int(success)}.mp4",
                            [np.ascontiguousarray(f) for f in frames], fps=30)
        print(f"task {task_id} trial {trial}: success={success} steps={len(frames)} {seconds:.1f}s", flush=True)
    env.close()

selected = [r for r in rows if int(r["task_id"]) in args.tasks and int(r["trial_id"]) < args.trials]
print()
for t in args.tasks:
    s = [int(r["success"]) for r in selected if int(r["task_id"]) == t]
    print(f"task {t}: {sum(s)}/{len(s)}")
total = sum(int(r["success"]) for r in selected)
mean = np.mean([float(r["seconds"]) for r in selected])
print(f"TOPLAM: {total}/{len(selected)} = {100 * total / len(selected):.1f}%  (episode başına ort. {mean:.1f}s)")
