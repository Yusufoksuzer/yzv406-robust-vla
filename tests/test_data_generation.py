import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from robust_vla.data_generation.episodes import (
    existing_result, read_episode, save_result, validate_episode,
)
from robust_vla.data_generation.export_rlds import summarize
from robust_vla.data_generation.perturbations import (
    apply_blur, apply_camera, camera_pose, restore_camera,
)
from robust_vla.data_generation.plan import (
    build_plan, perturbation_id, read_json, split_demos, validate_config,
)
from robust_vla.data_generation.replay import noop, replay

ROOT = Path(__file__).resolve().parents[1]


def config():
    return read_json(ROOT / "configs" / "perturbations.json")


def tasks():
    return [{"task_id": i, "language": f"task {i}",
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


if __name__ == "__main__":
    unittest.main()
