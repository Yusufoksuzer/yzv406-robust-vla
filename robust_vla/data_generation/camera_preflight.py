import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from .perturbations import calibrated_pose, pose_metrics, table_geometry
from .plan import read_json, sample_perturbation, validate_config, write_json
from .replay import canonical_image, create_env, direct_render, image_difference, match_transform, physics_state, render_variant, same_render


def candidate_specs(camera):
    lo, hi = camera["distance_scale"]
    yield {"kind": "distance", "scale": lo}
    yield {"kind": "distance", "scale": hi}
    for degree in (-75, 75):
        yield {"kind": "orbit", "axis": "azimuth", "degrees": degree}
    for degree in (-75, -60, -45, -30, -15, 15, 30, 45, 60, 75):
        yield {"kind": "orbit", "axis": "elevation", "degrees": degree}
    for axis, bounds in camera["orientation_degrees_by_axis"].items():
        for degree in (-bounds[1], bounds[1]):
            yield {"kind": "orientation", "axis": axis, "degrees": degree}


def label(spec):
    if spec["kind"] == "distance":
        return "distance_" + str(spec["scale"])
    return spec["kind"] + "_" + spec["axis"] + "_" + str(spec["degrees"])


def check(config, output, task_ids):
    from libero.libero import benchmark

    cfg = validate_config(read_json(config))
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    suite = benchmark.get_benchmark_dict()[cfg["suite"]]()
    if suite.n_tasks != cfg["expected_tasks"]:
        raise ValueError("Unexpected suite size")
    all_tasks = []
    for task_id in task_ids:
        env = create_env(suite.get_task(task_id), cfg)
        try:
            env.seed(cfg["seeds"]["pilot"])
            env.reset()
            obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
            geometry = table_geometry(env)
            baseline = pose_metrics(geometry, geometry["position"], geometry["quaternion"])
            size = cfg["render_size"]
            primary = canonical_image(obs["agentview_image"])
            wrist = canonical_image(obs["robot0_eye_in_hand_image"])
            mode, errors = match_transform(direct_render(env, "agentview", size), primary)
            wrist_raw = direct_render(env, "robot0_eye_in_hand", size)
            wrist_mode, wrist_errors = match_transform(wrist_raw, wrist)
            state = physics_state(env)
            repeated_wrist = direct_render(env, "robot0_eye_in_hand", size)
            if not same_render(wrist_raw, repeated_wrist):
                raise RuntimeError(f"Baseline wrist render is not repeatable on task {task_id}: "
                                   f"{image_difference(wrist_raw, repeated_wrist)}")
            folder = root / f"task{task_id:02d}"
            folder.mkdir(exist_ok=True)
            Image.fromarray(primary).save(folder / "baseline.png")
            Image.fromarray(wrist).save(folder / "wrist.png")
            views = []
            for spec in candidate_specs(cfg["camera"]):
                pos, quat, metrics = calibrated_pose(geometry, spec, cfg["camera"])
                row = {"spec": spec, **metrics}
                if metrics["geometry_valid"]:
                    image = render_variant(env, pos, quat, size, mode, state, wrist_raw)
                    if np.array_equal(primary, image):
                        raise RuntimeError(f"Camera view unchanged for task {task_id}: {spec}")
                    name = label(spec) + ".png"
                    Image.fromarray(image).save(folder / name)
                    row["file"] = str(Path(folder.name) / name)
                    row["primary_mae"] = float(np.abs(image.astype(np.int16) -
                                                      primary.astype(np.int16)).mean())
                views.append(row)
            rng = np.random.default_rng(np.random.SeedSequence([cfg["seeds"]["pilot"], task_id]))
            for _ in range(64):
                spec = sample_perturbation(cfg, "cam", rng, geometry)
                assert calibrated_pose(geometry, spec, cfg["camera"])[2]["geometry_valid"]
            families = {(r["spec"]["kind"], r["spec"].get("axis")) for r in views if r["geometry_valid"]}
            if families != {("distance", None), ("orbit", "azimuth"), ("orbit", "elevation"),
                            ("orientation", "yaw"), ("orientation", "pitch"), ("orientation", "roll")}:
                raise RuntimeError(f"Missing valid preflight camera family for task {task_id}: {families}")
            wrist_index = env.sim.model.camera_name2id("robot0_eye_in_hand")
            before_world = np.asarray(env.sim.data.cam_xpos[wrist_index]).copy()
            before_matrix = np.asarray(env.sim.data.cam_xmat[wrist_index]).copy()
            env.sim.forward()
            refreshed_wrist = direct_render(env, "robot0_eye_in_hand", size)
            forward_diagnostic = {
                "wrist_difference": image_difference(wrist_raw, refreshed_wrist),
                "world_position_max_difference": float(np.max(np.abs(
                    env.sim.data.cam_xpos[wrist_index] - before_world))),
                "world_matrix_max_difference": float(np.max(np.abs(
                    env.sim.data.cam_xmat[wrist_index] - before_matrix))),
                "state_max_difference": float(np.max(np.abs(physics_state(env) - state))),
            }
            print(f"Task {task_id}: isolated forward diagnostic: {forward_diagnostic}", flush=True)
            all_tasks.append({"task_id": task_id, "camera_geometry": geometry,
                              "baseline_metrics": baseline, "primary_transform": mode,
                              "primary_transform_mae": errors[mode], "wrist_transform": wrist_mode,
                              "wrist_transform_mae": wrist_errors[wrist_mode],
                              "views": views, "random_valid_samples_checked": 64,
                              "isolated_forward_diagnostic": forward_diagnostic,
                              "camera_render_mode": "temporary_world_pose_no_forward"})
            print(f"Task {task_id}: {sum(v['geometry_valid'] for v in views)}/{len(views)} "
                  f"candidate poses valid, reference={geometry['reference_distance']:.4f} m", flush=True)
            write_json(root / "camera_preflight.json", {"complete": False, "tasks": all_tasks})
        finally:
            env.close()
    report = {"complete": True, "task_ids": list(task_ids), "tasks": all_tasks,
              "purpose": "Reset-state geometry and fixed-state rendering; not policy evaluation."}
    write_json(root / "camera_preflight.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--task-ids", nargs="+", type=int, default=list(range(10)))
    args = parser.parse_args()
    check(args.config, args.output, args.task_ids)
