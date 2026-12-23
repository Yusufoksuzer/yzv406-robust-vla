import tempfile
import unittest
import sys
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from robust_vla.data_generation.episodes import (
    episode_path, record_path, existing_result, read_episode, save_result, validate_episode,
)
from robust_vla.data_generation.export_rlds import summarize, verify_staged_pairs
from robust_vla.data_generation.perturbations import (
    apply_blur, apply_camera, calibrated_pose, camera_pose, restore_camera, table_geometry,
)
from robust_vla.data_generation.plan import (
    build_plan, perturbation_id, read_json, split_demos, validate_config,
)
from robust_vla.data_generation.replay import match_transform, noop, replay, replay_group, render_variant

ROOT = Path(__file__).resolve().parents[1]


def config():
    return read_json(ROOT / "configs" / "perturbations.json")


def geometry():
    position = np.array([.6586131746834771, 0., 1.6103500240372424])
    quat = np.array([.6380177212293417, .30484971880648903, .30484983801576876, .6380177212293417])
    forward = Rotation.from_quat(quat[[1, 2, 3, 0]]).apply([0, 0, -1])
    distance = (.9 - position[2]) / forward[2]
    pivot = position + distance * forward
    return {"table_geom": "table_collision", "table_center": [0., 0., .9],
            "half_size_xy": [.5, .5], "table_rotation": np.eye(3).tolist(),
            "position": position.tolist(), "quaternion": quat.tolist(),
            "pivot": pivot.tolist(), "reference_distance": float(distance), "fovy": 45.}


def tasks():
    return [{"task_id": i, "language": f"task {i}", "camera_geometry": geometry(),
             "demos": [f"demo_{j}" for j in range(50)]} for i in range(10)]


def sample_episode(n=3, size=16):
    rng = np.random.default_rng(42)
    return {"image": rng.integers(0, 256, (n, size, size, 3), dtype=np.uint8),
            "wrist_image": rng.integers(0, 256, (n, size, size, 3), dtype=np.uint8),
            "state": rng.normal(size=(n, 8)).astype(np.float32),
            "action": rng.normal(size=(n, 7)).astype(np.float32)}


class TestDataGeneration(unittest.TestCase):
    def test_numeric_split(self):
        parts = split_demos(sorted(tasks()[0]["demos"]), 50, 5)
        self.assertEqual(parts["val"], [f"demo_{i}" for i in range(45, 50)])
        self.assertEqual(len(parts["train"]), 45)
        with self.assertRaises(ValueError):
            split_demos(tasks()[0]["demos"][:-1], 50, 5)

    def test_full_plan_and_disjointness(self):
        cfg = config()
        jobs = build_plan(cfg, tasks())
        self.assertEqual(len(jobs), 2500)
        self.assertEqual(jobs, build_plan(cfg, tasks()))
        for role, train_n, val_n in (("clean", 450, 50), ("cam", 900, 100), ("blur", 900, 100)):
            self.assertEqual(sum(j["role"] == role and j["split"] == "train" for j in jobs), train_n)
            self.assertEqual(sum(j["role"] == role and j["split"] == "val" for j in jobs), val_n)
        train = {j["source_id"] for j in jobs if j["split"] == "train"}
        val = {j["source_id"] for j in jobs if j["split"] == "val"}
        self.assertFalse(train & val)
        ids = [j["perturbation_id"] for j in jobs if j["perturbation_id"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(set(j["id"] for j in jobs)), len(jobs))

    def test_pilot_and_excluded_config(self):
        cfg = config()
        full = build_plan(cfg, tasks())
        pilot = build_plan(cfg, tasks()[:1], pilot=True, limit=1)
        self.assertEqual(len(pilot), 10)
        self.assertTrue(all(j["seed_entropy"][0] == cfg["seeds"]["pilot"]
                            for j in pilot if j["seed_entropy"]))
        excluded = next(j["perturbation"] for j in full if j["role"] == "cam")
        cfg["excluded_test_configs"] = [excluded]
        rebuilt = build_plan(cfg, tasks())
        self.assertNotIn(perturbation_id(excluded), {j["perturbation_id"] for j in rebuilt})
        with self.assertRaises(ValueError):
            build_plan(cfg, tasks(), limit=1)

    def test_invalid_seed_and_range(self):
        cfg = config()
        cfg["seeds"]["val"] = cfg["seeds"]["train"]
        with self.assertRaises(ValueError):
            validate_config(cfg)
        cfg = config()
        cfg["blur"]["sigma"] = [0, 10]
        with self.assertRaises(ValueError):
            validate_config(cfg)

    def test_camera_distance_and_orbit(self):
        p, q = np.array([0., 0., 1.]), np.array([1., 0., 0., 0.])
        moved, rotated = camera_pose(p, q, {"kind": "distance", "scale": 1.5}, 1.)
        np.testing.assert_allclose(moved, [0, 0, 1.5])
        np.testing.assert_allclose(rotated, q)
        moved, rotated = camera_pose(p, q, {"kind": "orbit", "axis": "elevation", "degrees": 45}, 1.)
        r = Rotation.from_quat(rotated[[1, 2, 3, 0]])
        np.testing.assert_allclose(moved + r.apply([0, 0, -1]), [0, 0, 0], atol=1e-7)
        moved, rotated = camera_pose(p, q, {"kind": "orientation", "axis": "yaw", "degrees": 5}, 1.)
        np.testing.assert_allclose(moved, p)
        self.assertFalse(np.allclose(rotated, q))

    def test_camera_restore(self):
        class Model:
            cam_bodyid = np.array([0])
            cam_mode = np.array([0])
            cam_pos = np.array([[0., 0., 1.]])
            cam_quat = np.array([[1., 0., 0., 0.]])
            def camera_name2id(self, name):
                return 0

        class Sim:
            model = Model()
            def forward(self):
                pass

        class Env:
            sim = Sim()

        env = Env()
        saved = apply_camera(env, {"kind": "distance", "scale": 1.5}, 1.)
        np.testing.assert_allclose(env.sim.model.cam_pos[0], [0, 0, 1.5])
        restore_camera(env, saved)
        np.testing.assert_allclose(env.sim.model.cam_pos[0], [0, 0, 1])

    def test_blur_preserves_labels(self):
        data = sample_episode()
        blurred = apply_blur(data, {"kind": "gaussian", "sigma": 3, "views": ["image", "wrist_image"]})
        for key in ("state", "action"):
            np.testing.assert_array_equal(data[key], blurred[key])
        for key in ("image", "wrist_image"):
            self.assertEqual(data[key].shape, blurred[key].shape)
            self.assertEqual(blurred[key].dtype, np.uint8)
            self.assertLess(blurred[key].std(), data[key].std())
        one = apply_blur(data, {"kind": "gaussian", "sigma": 3, "views": ["image"]})
        np.testing.assert_array_equal(one["wrist_image"], data["wrist_image"])

    def test_noop_keeps_gripper_change(self):
        open_action = np.array([0., 0., 0., 0., 0., 0., -1.])
        close_action = open_action.copy()
        close_action[-1] = 1
        self.assertTrue(noop(open_action, None, 1e-4))
        self.assertFalse(noop(close_action, open_action, 1e-4))

    def test_record_and_resume_integrity(self):
        data = sample_episode()
        job = build_plan(config(), tasks()[:1], pilot=True, limit=1)[0]
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(existing_result(d, job))
            rec = save_result(d, job, data, {"success": True}, 16)
            self.assertEqual(rec["transitions"], 3)
            self.assertEqual(existing_result(d, job), rec)
            np.testing.assert_array_equal(read_episode(d, job, 16)["action"], data["action"])
            path = Path(d) / "episodes" / (job["id"] + ".npz")
            path.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                existing_result(d, job)
            rec = save_result(d, job, None, {"success": False}, 16)
            self.assertEqual(existing_result(d, job), rec)
            self.assertFalse(path.exists())

    def test_episode_schema_and_counts(self):
        data = sample_episode()
        self.assertEqual(validate_episode(data, 16), 3)
        bad = dict(data, state=np.zeros((3, 7), dtype=np.float32))
        with self.assertRaises(ValueError):
            validate_episode(bad, 16)
        jobs = build_plan(config(), tasks()[:1], pilot=True, limit=1)
        records = [dict(j, success=True, transitions=3) for j in jobs]
        manifest = summarize(records)
        self.assertEqual(manifest["clean"]["train_transitions"], 3)
        self.assertEqual(manifest["cam"]["val_trajectories"], 2)
        self.assertEqual(manifest["blur"]["train_transitions"], 6)

    def test_replay_observation_action_alignment_and_failure(self):
        class Env:
            def __init__(self, success):
                self.t = 0
                self.success = success
            def seed(self, seed):
                pass
            def reset(self):
                self.t = 0
            def obs(self):
                return {"agentview_image": np.full((4, 4, 3), self.t, dtype=np.uint8),
                        "robot0_eye_in_hand_image": np.full((4, 4, 3), self.t, dtype=np.uint8)}
            def set_init_state(self, state):
                return self.obs()
            def step(self, action):
                self.t += 1
                return self.obs(), 0, self.success, {}
            def check_success(self):
                return self.success

        cfg = config()
        cfg["settle_steps"] = 1
        actions = np.ones((2, 7), dtype=np.float32)
        with patch("robust_vla.data_generation.replay.proprioception",
                   return_value=np.zeros(8, dtype=np.float32)):
            ep, stats = replay(Env(True), actions, np.ones((2, 5)), cfg)
            np.testing.assert_array_equal(ep["image"][:, 0, 0, 0], [1, 2])
            np.testing.assert_array_equal(ep["action"], actions)
            self.assertTrue(stats["success"])
            ep, stats = replay(Env(False), actions, np.ones((2, 5)), cfg)
            self.assertIsNone(ep)
            self.assertFalse(stats["success"])


    def test_sampled_camera_geometry_and_axis_ranges(self):
        cfg = config()
        jobs = build_plan(cfg, tasks())
        for job in jobs:
            if job["role"] != "cam":
                continue
            spec = job["perturbation"]
            _, _, result = calibrated_pose(geometry(), spec, cfg["camera"])
            self.assertTrue(result["geometry_valid"])
            if spec["kind"] == "orientation":
                lo, hi = cfg["camera"]["orientation_degrees_by_axis"][spec["axis"]]
                self.assertLessEqual(lo, abs(spec["degrees"]))
                self.assertLessEqual(abs(spec["degrees"]), hi)
            if spec["kind"] == "orbit" and spec["axis"] == "elevation":
                self.assertTrue(result["same_horizontal_side"])

    def test_elevation_wraparound_and_below_table(self):
        c = config()["camera"]
        g = geometry()
        for degree in (-30, -15, 15):
            self.assertTrue(calibrated_pose(g, {"kind": "orbit", "axis": "elevation",
                                                "degrees": degree}, c)[2]["geometry_valid"])
        for degree in (-75, -60, -45, 30, 45, 60, 75):
            self.assertFalse(calibrated_pose(g, {"kind": "orbit", "axis": "elevation",
                                                 "degrees": degree}, c)[2]["geometry_valid"])
        pos, quat, metrics = calibrated_pose(g, {"kind": "orbit", "axis": "elevation",
                                               "degrees": -75}, c)
        self.assertGreater(metrics["final_elevation_deg"], 20)
        self.assertLess(metrics["final_elevation_deg"], 75)
        self.assertFalse(metrics["same_horizontal_side"])

    def test_transform_detection(self):
        target = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
        mode, errors = match_transform(target[::-1], target)
        self.assertEqual(mode, "flip_v")
        self.assertEqual(errors[mode], 0.)
        with self.assertRaises(RuntimeError):
            match_transform(np.zeros_like(target), target)

    def test_shared_replay_camera_only_renders_and_restores(self):
        g = geometry()
        pattern = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)

        class Model:
            cam_bodyid = np.array([0, 1])
            cam_mode = np.array([0, 0])
            cam_pos = np.array([g["position"], [0., 0., .1]])
            cam_quat = np.array([g["quaternion"], [1., 0., 0., 0.]])

            def camera_name2id(self, name):
                return {"agentview": 0, "robot0_eye_in_hand": 1}[name]

        class Sim:
            def __init__(self):
                self.model = Model()
                self.t = 0
                self.forward_calls = 0
                self.data = SimpleNamespace(cam_xpos=self.model.cam_pos.copy(),
                                            cam_xmat=np.stack([
                                                Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix().reshape(9)
                                                for q in self.model.cam_quat]))
                self.initial_positions = self.data.cam_xpos.copy()
                self.initial_matrices = self.data.cam_xmat.copy()

            def forward(self):
                self.forward_calls += 1
                self.data.cam_xpos[1, 0] += .01

            def get_state(self):
                return np.array([self.t, 12.])

            def render(self, camera_name, width, height):
                offset = int(not np.array_equal(self.data.cam_xpos[0], self.initial_positions[0]))
                offset += int(not np.array_equal(self.data.cam_xmat[0], self.initial_matrices[0]))
                if camera_name == "robot0_eye_in_hand":
                    offset = 4 + self.forward_calls
                return pattern + self.t + offset

        class Env:
            def __init__(self):
                self.sim = Sim()
                self.steps = 0
            def seed(self, seed):
                pass
            def reset(self):
                self.sim.t = 0
            def obs(self):
                return {"agentview_image": self.sim.render("agentview", 4, 4),
                        "robot0_eye_in_hand_image": self.sim.render("robot0_eye_in_hand", 4, 4)}
            def set_init_state(self, state):
                return self.obs()
            def step(self, action):
                self.sim.t += 1
                self.steps += 1
                return self.obs(), 0, True, {}
            def check_success(self):
                return True

        env = Env()
        cfg = config()
        cfg.update(settle_steps=1, render_size=4)
        actions = np.ones((3, 7), dtype=np.float32)
        with patch("robust_vla.data_generation.replay.table_geometry", return_value=g), patch(
                "robust_vla.data_generation.replay.proprioception",
                side_effect=lambda obs: np.ones(8, dtype=np.float32) * env.sim.t):
            clean, changed, stats, meta = replay_group(env, actions, np.zeros((3, 5)), cfg, {
                "dist": {"kind": "distance", "scale": 1.3},
                "yaw": {"kind": "orientation", "axis": "yaw", "degrees": 3}}, g)
        self.assertTrue(stats["success"])
        self.assertEqual(env.steps, 4)
        self.assertEqual(env.sim.forward_calls, 0)
        np.testing.assert_array_equal(env.sim.data.cam_xpos, env.sim.initial_positions)
        np.testing.assert_array_equal(env.sim.data.cam_xmat, env.sim.initial_matrices)
        np.testing.assert_array_equal(clean["action"], actions)
        np.testing.assert_array_equal(env.sim.model.cam_pos[0], g["position"])
        np.testing.assert_array_equal(env.sim.model.cam_quat[0], g["quaternion"])
        for key, episode in changed.items():
            self.assertTrue(meta[key]["geometry_valid"])
            for field in ("action", "state", "wrist_image"):
                np.testing.assert_array_equal(clean[field], episode[field])
            self.assertFalse(np.array_equal(clean["image"], episode["image"]))

    def test_camera_pair_rejects_changed_wrist(self):
        cfg = config()
        cfg["render_size"] = 16
        jobs = build_plan(cfg, tasks()[:1], pilot=True, limit=1)
        clean_job = jobs[0]
        camera_job = next(j for j in jobs if j["role"] == "cam")
        clean = sample_episode()
        camera = dict(clean, image=np.roll(clean["image"], 1, axis=2))
        with tempfile.TemporaryDirectory() as d:
            c = save_result(d, clean_job, clean, {"success": True}, 16)
            r = save_result(d, camera_job, camera, {"success": True}, 16)
            result = verify_staged_pairs(d, {"config": cfg}, [c, r])
            self.assertEqual(result["max_camera_wrist_pixel_difference"], 0)
            camera["wrist_image"] = np.roll(clean["wrist_image"], 1, axis=2)
            r = save_result(d, camera_job, camera, {"success": True}, 16)
            with self.assertRaises(ValueError):
                verify_staged_pairs(d, {"config": cfg}, [c, r])


    def test_detect_tabletop_and_ray_intersection(self):
        g = geometry()
        model = SimpleNamespace(cam_pos=np.array([g["position"]]),
                                cam_quat=np.array([g["quaternion"]]),
                                cam_fovy=np.array([45.]), cam_bodyid=np.array([0]),
                                cam_mode=np.array([0]), ngeom=2,
                                geom_type=np.array([6, 6]),
                                geom_size=np.array([[.4, .4, .025], [.04, .04, .3]]),
                                camera_name2id=lambda name: 0,
                                geom_id2name=lambda i: ["table_collision", "table_leg"][i])
        data = SimpleNamespace(geom_xpos=np.array([[0., 0., .875], [0., 0., .3]]),
                               geom_xmat=np.array([np.eye(3).flatten()] * 2))
        env = SimpleNamespace(sim=SimpleNamespace(model=model, data=data))
        fake_mujoco = SimpleNamespace(mjtGeom=SimpleNamespace(mjGEOM_BOX=6))
        with patch.dict(sys.modules, {"mujoco": fake_mujoco}):
            actual = table_geometry(env)
        self.assertEqual(actual["table_geom"], "table_collision")
        self.assertAlmostEqual(actual["reference_distance"], 1.130650894334485)
        self.assertAlmostEqual(actual["pivot"][2], .9)

    def test_generator_resumes_partial_group_without_replaying_complete_groups(self):
        from robust_vla.data_generation.generate import generate

        cfg = config()
        cfg["render_size"] = 16
        task = dict(tasks()[0], filename="fake.hdf5")
        jobs = build_plan(cfg, [task], pilot=True, limit=1)
        plan = {"jobs": jobs, "tasks": [task], "config": cfg, "plan_id": "fake"}
        clean = sample_episode()
        demo = {"actions": clean["action"], "states": np.zeros((3, 5))}
        groups = {"data": {f"demo_{i}": demo for i in (0, 45)}}

        class FakeFile:
            def __enter__(self):
                return groups
            def __exit__(self, *_):
                pass

        def fake_replay(env, actions, states, cfg, specs, geometry):
            data = {key: dict(clean, image=np.roll(clean["image"], i + 1, axis=2))
                    for i, key in enumerate(specs)}
            return clean, data, {"success": True, "raw_actions": 3, "skipped_noops": 0}, {
                key: {"geometry_valid": True} for key in specs}

        with tempfile.TemporaryDirectory() as d, patch.dict(sys.modules, {
                "h5py": SimpleNamespace(File=lambda *args, **kwargs: FakeFile())
                }), patch("robust_vla.data_generation.generate.prepare", return_value=(plan, {0: task})), patch(
                "robust_vla.data_generation.generate.create_env", return_value=SimpleNamespace(close=lambda: None)), patch(
                "robust_vla.data_generation.generate.replay_group", side_effect=fake_replay) as call:
            generate(d, d, "unused", pilot=True)
            self.assertEqual(call.call_count, 2)
            self.assertEqual(read_json(Path(d) / "shared_replay_report.json")["planned_sources"], 2)
            generate(d, d, "unused", pilot=True)
            self.assertEqual(call.call_count, 2)
            camera = next(j for j in jobs if j["role"] == "cam" and j["split"] == "train")
            episode_path(d, camera).unlink()
            record_path(d, camera).unlink()
            generate(d, d, "unused", pilot=True)
            self.assertEqual(call.call_count, 3)
            for job in jobs:
                self.assertTrue(existing_result(d, job)["success"])


    def test_render_variant_restores_camera_when_wrist_check_fails(self):
        g = geometry()
        model = SimpleNamespace(cam_bodyid=np.array([0, 1]), cam_mode=np.array([0, 0]),
                                cam_pos=np.array([g["position"], [0., 0., .1]]),
                                cam_quat=np.array([g["quaternion"], [1., 0., 0., 0.]]),
                                camera_name2id=lambda name: 0 if name == "agentview" else 1)
        pos = model.cam_pos.copy()
        mat = np.stack([Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix().reshape(9)
                        for q in model.cam_quat])
        data = SimpleNamespace(cam_xpos=pos.copy(), cam_xmat=mat.copy())
        sim = SimpleNamespace(model=model, data=data, get_state=lambda: np.array([1., 2.]),
                              render=lambda **kw: np.ones((4, 4, 3), dtype=np.uint8))
        env = SimpleNamespace(sim=sim)
        with self.assertRaisesRegex(RuntimeError, "changed wrist pixels"):
            render_variant(env, np.array([0., 0., 2.]), np.array([1., 0., 0., 0.]),
                           4, "identity", np.array([1., 2.]), np.zeros((4,4,3), dtype=np.uint8))
        np.testing.assert_array_equal(data.cam_xpos, pos)
        np.testing.assert_array_equal(data.cam_xmat, mat)


if __name__ == "__main__":
    unittest.main()
