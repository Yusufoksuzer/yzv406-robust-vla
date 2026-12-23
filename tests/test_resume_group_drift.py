import tempfile
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from test_data_generation import config, tasks, sample_episode
from robust_vla.data_generation.plan import build_plan
from robust_vla.data_generation.generate import generate
from robust_vla.data_generation.episodes import episode_path, record_path, existing_result
from robust_vla.data_generation.export_rlds import verify_staged_pairs


class TestResumeDrift(unittest.TestCase):
    def test_incomplete_group_and_blur(self):
        cfg = config()
        cfg["render_size"] = 16
        task = dict(tasks()[0], filename="fake.hdf5")
        jobs = build_plan(cfg, [task], pilot=True, limit=1)
        plan = {"jobs": jobs, "tasks": [task], "config": cfg, "plan_id": "fake"}
        clean = sample_episode()
        demo = {"actions": clean["action"], "states": np.zeros((3, 5))}
        groups = {"data": {f"demo_{i}": demo for i in (0, 45)}}
        drift = False

        class FakeFile:
            def __enter__(self):
                return groups
            def __exit__(self, *_):
                pass

        def fake_replay(env, actions, states, cfg, specs, geometry):
            current = {k: v.copy() for k, v in clean.items()}
            if drift:
                px = int(current["wrist_image"][0, 0, 0, 0])
                current["wrist_image"][0, 0, 0, 0] = px + 1 if px < 255 else px - 1
            cameras = {key: dict(current, image=np.roll(current["image"], i + 1, axis=2))
                       for i, key in enumerate(specs)}
            return current, cameras, {"success": True, "raw_actions": 3, "skipped_noops": 0}, {
                key: {"geometry_valid": True} for key in specs}

        with tempfile.TemporaryDirectory() as d, patch.dict(sys.modules, {
            "h5py": SimpleNamespace(File=lambda *a, **kw: FakeFile())
        }), patch("robust_vla.data_generation.generate.prepare", return_value=(plan, {0: task})), patch(
            "robust_vla.data_generation.generate.create_env", return_value=SimpleNamespace(close=lambda: None)), patch(
            "robust_vla.data_generation.generate.replay_group", side_effect=fake_replay) as calls:
            generate(d, d, "unused", pilot=True)
            self.assertEqual(calls.call_count, 2)
            val_records = {j["id"]: record_path(d, j).read_bytes() for j in jobs if j["split"] == "val"}
            camera = next(j for j in jobs if j["role"] == "cam" and j["split"] == "train")
            episode_path(d, camera).unlink()
            record_path(d, camera).unlink()
            drift = True
            generate(d, d, "unused", pilot=True)
            self.assertEqual(calls.call_count, 3)
            records = [existing_result(d, j) for j in jobs]
            self.assertEqual(verify_staged_pairs(d, plan, records)["max_camera_wrist_pixel_difference"], 0)
            self.assertTrue(all(record_path(d, j).read_bytes() == val_records[j["id"]]
                                for j in jobs if j["split"] == "val"))
            blur = next(j for j in jobs if j["role"] == "blur" and j["split"] == "train")
            episode_path(d, blur).unlink()
            record_path(d, blur).unlink()
            generate(d, d, "unused", pilot=True)
            self.assertEqual(calls.call_count, 3)
            self.assertEqual(verify_staged_pairs(d, plan, [existing_result(d, j) for j in jobs])
                             ["max_camera_wrist_pixel_difference"], 0)
