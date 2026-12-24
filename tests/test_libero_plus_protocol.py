import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from robust_vla.data_generation.perturbations import blur_images, libero_plus_pose
from robust_vla.data_generation.plan import read_json, sample_perturbation, validate_config

CONFIG = Path(__file__).resolve().parents[1] / "configs/perturbations.libero_plus.json"
POSITION = [0.6586131746834771, 0.0, 1.6103500240372423]
QUATERNION = [0.6380177736282349, 0.3048497438430786, 0.30484986305236816, 0.6380177736282349]


class LiberoPlusProtocolTest(unittest.TestCase):
    def setUp(self):
        self.cfg = validate_config(read_json(CONFIG))

    def test_camera_samples_stay_in_official_ranges(self):
        rng = np.random.default_rng(0)
        kinds = Counter()
        for _ in range(2000):
            spec = sample_perturbation(self.cfg, "cam", rng, geometry={})
            kinds[spec["kind"]] += 1
            if spec["kind"] == "orbit":
                self.assertTrue(1 <= abs(spec["azimuth"]) <= 75)
                self.assertIn(spec["elevation"], (0, 15))
            elif spec["kind"] == "distance":
                self.assertTrue(1.15 <= spec["scale"] <= 2)
            else:
                self.assertTrue(all(2 <= abs(spec[k]) <= 10 for k in ("yaw", "pitch")))
        self.assertEqual(set(kinds), {"orbit", "distance", "orientation"})

    def test_distance_scales_about_official_pivot(self):
        position, quaternion = libero_plus_pose(POSITION, QUATERNION, {"kind": "distance", "scale": 2})
        pivot = np.array([0, 0, .8])
        np.testing.assert_allclose(position - pivot, 2 * (np.array(POSITION) - pivot))
        np.testing.assert_allclose(quaternion, QUATERNION, atol=1e-6)

    def test_blur_is_third_person_only(self):
        spec = sample_perturbation(self.cfg, "blur", np.random.default_rng(0))
        self.assertEqual((spec["views"], spec["method"]), (["image"], "libero_plus"))
        image = np.random.default_rng(1).integers(0, 256, (1, 32, 32, 3), dtype=np.uint8)
        self.assertFalse(np.array_equal(blur_images(image, spec["sigma"], spec["method"]), image))


if __name__ == "__main__":
    unittest.main()
