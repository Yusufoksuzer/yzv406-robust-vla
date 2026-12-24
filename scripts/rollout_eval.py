"""clean / cam / blur / cam+blur rollout harness.

Perturbation'lar veri üretimiyle aynı fonksiyonlardan gelir (robust_vla.data_generation).
Aynı (split, task, trial) için initial state ve perturbation bütün modellerde aynıdır;
cam+blur, cam ve blur koşullarındaki ayarların ikisini birlikte uygular.
Resmi LIBERO-Plus test konfigürasyonlarını KULLANMAZ.
"""
import argparse, csv, fcntl, io, json, time
from pathlib import Path

import imageio
import numpy as np
import tensorflow as tf
tf.config.set_visible_devices([], "GPU")

import experiments.robot.libero.run_libero_eval as ev
from robust_vla.data_generation.perturbations import blur_images, calibrated_pose, table_geometry
from robust_vla.data_generation.plan import read_json, sample_perturbation, validate_config
from robust_vla.data_generation.replay import (canonical_image, direct_render, match_transform,
                                               physics_state, render_variant)

CONDITIONS = ("clean", "cam", "blur", "cam+blur")
# split -> (ilk initial state, en fazla deneme, seed adı). Aralıklar çakışmaz.
SPLITS = {"test": (0, 20, "test"), "validation": (20, 20, "val"), "pilot": (40, 10, "pilot")}
EVAL_STREAM = 1000  # eğitim verisinin seed dizilerinden ayırır
FIELDS = ["model", "split", "condition", "task_id", "trial_id", "seed", "initial_state_id",
          "success", "steps", "seconds", "camera", "blur_sigma"]


def draw_specs(cfg, split, task_id, trial, geometry):
    namespace = cfg["seeds"][SPLITS[split][2]]
    result = {}
    for index, role in enumerate(("cam", "blur")):
        rng = np.random.default_rng(np.random.SeedSequence([namespace, EVAL_STREAM, task_id, trial, index]))
        result[role] = sample_perturbation(cfg, role, rng, geometry)
    return result


class PerturbedEnv:
    """Gözlem görüntülerini değiştirir; fizik ve başarı kontrolü aynı kalır."""

    def __init__(self, env, cfg):
        self.env, self.cfg = env, cfg
        self.pose = self.blur = self.mode = self.geometry = None

    def prepare(self):
        self.reset()
        self.geometry = table_geometry(self.env)

    def configure(self, camera=None, blur=None):
        self.blur = blur
        self.pose = None
        if camera is not None:
            position, quaternion, metrics = calibrated_pose(self.geometry, camera, self.cfg["camera"])
            assert metrics["geometry_valid"], camera
            self.pose = position, quaternion

    def _apply(self, obs):
        if self.pose is not None:
            size = self.cfg["render_size"]
            if self.mode is None:
                self.mode, _ = match_transform(direct_render(self.env, "agentview", size),
                                               canonical_image(obs["agentview_image"]))
            image = render_variant(self.env, *self.pose, size, self.mode, physics_state(self.env))
            obs["agentview_image"] = canonical_image(image)  # evaluator tekrar 180° çevirir
        if self.blur is not None:
            for view in self.blur["views"]:
                key = {"image": "agentview_image", "wrist_image": "robot0_eye_in_hand_image"}[view]
                obs[key] = blur_images(obs[key][None], self.blur["sigma"], self.blur.get("method"))[0]
        return obs

    def reset(self):
        # Sabit nesnelerin yeri reset sırasındaki RNG'ye bağlı ve initial state'te yok.
        # Her episode'dan önce seed: sahne sıradan ve resume'dan bağımsız, replay ile aynı.
        self.env.seed(0)
        return self.env.reset()

    def set_init_state(self, state):
        return self._apply(dict(self.env.set_init_state(state)))

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        return self._apply(dict(obs)), reward, done, info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--model", required=True, help="CSV'deki model adı: B1, B2-Camera, B3, aday ID...")
    p.add_argument("--split", choices=SPLITS, required=True)
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS, required=True)
    p.add_argument("--trials", type=int, required=True)
    p.add_argument("--tasks", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs/perturbations.json"))
    p.add_argument("--out", required=True)
    args = p.parse_args()
    first, limit, _ = SPLITS[args.split]
    if not 1 <= args.trials <= limit:
        p.error(f"{args.split} için deneme sayısı 1-{limit}")
    cfg_p = validate_config(read_json(args.config))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lock = open(out / ".lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # aynı klasöre iki yazar olmasın
    results = out / "rollouts.csv"
    rows = list(csv.DictReader(results.open())) if results.exists() else []
    done = {(r["model"], r["split"], r["condition"], int(r["task_id"]), int(r["trial_id"])) for r in rows}

    cfg = ev.GenerateConfig(pretrained_checkpoint=args.checkpoint, task_suite_name="libero_spatial",
                            use_pro_version=False, seed=7)
    ev.set_seed_everywhere(cfg.seed)
    model, head, projector, _, processor = ev.initialize_model(cfg)
    size = ev.get_image_resize_size(cfg)
    suite = ev.benchmark.get_benchmark_dict()["libero_spatial"]()

    for task_id in args.tasks:
        todo = [(c, t) for t in range(args.trials) for c in args.conditions
                if (args.model, args.split, c, task_id, t) not in done]
        if not todo:
            continue
        states = suite.get_task_init_states(task_id)
        raw, text = ev.get_libero_env(suite.get_task(task_id), cfg.model_family, resolution=cfg_p["render_size"])
        env = PerturbedEnv(raw, cfg_p)
        env.prepare()
        for condition, trial in todo:
            specs = draw_specs(cfg_p, args.split, task_id, trial, env.geometry)
            camera = specs["cam"] if "cam" in condition else None
            blur = specs["blur"] if "blur" in condition else None
            env.configure(camera, blur)
            state_id = first + trial
            log = io.StringIO()
            start = time.time()
            success, frames = ev.run_episode(cfg, env, text, model, size, processor, head, projector,
                                             None, states[state_id], log)
            if "Episode error" in log.getvalue():  # run_episode hatayı yutuyor
                raise RuntimeError(log.getvalue())
            row = dict(model=args.model, split=args.split, condition=condition, task_id=task_id,
                       trial_id=trial, seed=cfg.seed, initial_state_id=state_id, success=int(success),
                       steps=len(frames), seconds=round(time.time() - start, 1),
                       camera=json.dumps(camera) if camera else "",
                       blur_sigma=blur["sigma"] if blur else "")
            new = not results.exists()
            with results.open("a", newline="") as fp:
                writer = csv.DictWriter(fp, fieldnames=FIELDS)
                if new:
                    writer.writeheader()
                writer.writerow(row)
            if trial == 0 and task_id == args.tasks[0]:
                imageio.mimsave(out / f"{args.model}_{condition}_task{task_id:02d}_success{int(success)}.mp4",
                                [np.ascontiguousarray(f) for f in frames], fps=30)
            print(f"{args.model} {condition} task {task_id} trial {trial}: success={success} "
                  f"steps={len(frames)} {row['seconds']}s", flush=True)
        raw.close()


if __name__ == "__main__":
    main()
