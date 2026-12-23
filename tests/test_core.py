import unittest
import numpy as np

from robust_vla.core import (lora_delta, task_arithmetic, uniform_average, trim,
                             ties_merge, ownership_masks, union_mask,
                             random_matched_mask, merge, diagnostics, validate_vectors)


class TestMerging(unittest.TestCase):
    def setUp(self):
        self.cam = {"w": np.array([.8,.4,-.6,.1], dtype=np.float32)}
        self.blur = {"w": np.array([.1,-.1,.5,1.], dtype=np.float32)}
        self.vectors = [self.cam, self.blur]

    def test_lora(self):
        a = np.array([[1,2],[0,1]])
        b = np.array([[1,1],[2,0]])
        np.testing.assert_allclose(lora_delta(a,b,4,2), 2*b@a)
        with self.assertRaises(ValueError):
            lora_delta(a,b,4,3)

    def test_sum_average(self):
        np.testing.assert_allclose(task_arithmetic(self.vectors)["w"], [.9,.3,-.1,1.1], atol=1e-6)
        np.testing.assert_allclose(uniform_average(self.vectors)["w"], [.45,.15,-.05,.55], atol=1e-6)

    def test_trim_global(self):
        v = {"b": np.array([3.,4.]), "a": np.array([1.,2.])}
        result = trim(v, .5)
        np.testing.assert_array_equal(result["a"], [0,0])
        np.testing.assert_array_equal(result["b"], [3,4])

    def test_trim_ties_deterministic(self):
        result = trim({"a":np.ones(4), "b":np.ones(4)}, .25)
        np.testing.assert_array_equal(result["a"], [1,1,0,0])
        self.assertEqual(np.count_nonzero(result["b"]), 0)

    def test_ties(self):
        np.testing.assert_allclose(ties_merge(self.vectors,.5)["w"], [.8,0,-.6,1], atol=1e-6)
        vector = [{"w": np.array([2.,4.])},{"w": np.array([1.,-5.])}]
        np.testing.assert_allclose(ties_merge(vector,1)["w"], [1.5,-5])

    def test_mask(self):
        ta = task_arithmetic(self.vectors)
        masks = ownership_masks(self.vectors,ta,1.5)
        np.testing.assert_array_equal(masks[0]["w"], [True,True,False,False])
        np.testing.assert_array_equal(masks[1]["w"], [False,False,False,True])
        np.testing.assert_array_equal(union_mask(masks)["w"], [True,True,False,True])
        result, mask, _ = merge(self.vectors,"masked_ta",1,.5,1.5)
        np.testing.assert_allclose(result["w"], [.9,.3,0,1.1], atol=1e-6)
        np.testing.assert_array_equal(random_matched_mask(mask,42)["w"].sum(), mask["w"].sum())

    def test_alpha_zero_and_random_density(self):
        result, mask, _ = merge(self.vectors,"masked_ties",0,.5,1.5)
        self.assertFalse(result["w"].any())
        rng = random_matched_mask({"a":np.array([True,False,True]),"b":np.zeros(2,dtype=bool)},1)
        self.assertEqual(rng["a"].sum(),2)
        self.assertEqual(rng["b"].sum(),0)

    def test_diagnostics(self):
        self.assertAlmostEqual(diagnostics(self.vectors)["global"]["sign_conflict_rate"], .5)
        with self.assertRaises(ValueError):
            validate_vectors([self.cam,{"other":np.ones(4)}])
        with self.assertRaises(ValueError):
            validate_vectors([{"w":np.array([np.nan])}])


if __name__ == "__main__":
    unittest.main()
