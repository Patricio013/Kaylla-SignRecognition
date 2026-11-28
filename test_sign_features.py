import unittest

import numpy as np

from sign_features import make_features, swap_slots


class FeatureTests(unittest.TestCase):
    def sample(self):
        rng = np.random.default_rng(1)
        return rng.uniform(.2, .8, (4, 2, 21, 3)).astype(np.float32)

    def test_absent_hands_stay_zero_after_centering(self):
        points = self.sample()
        mask = np.array([[True, False], [False, False], [True, True], [False, True]])
        x, _ = make_features(points, mask, np.zeros(4, bool), 16 / 9)
        self.assertTrue((x[1] == 0).all())
        self.assertTrue((x[0, 67:134] == 0).all())
        np.testing.assert_array_equal(x[:, 134:136], mask)

    def test_all_missing_has_finite_zero_features(self):
        x, _ = make_features(np.zeros((4, 2, 21, 3)), np.zeros((4, 2), bool), np.zeros(4, bool), 1)
        self.assertTrue((x == 0).all())

    def test_translation_and_scale_preserve_shape_and_relative_motion(self):
        points = self.sample()
        mask = np.ones((4, 2), bool)
        x, _ = make_features(points, mask, np.zeros(4, bool), 1)
        shifted = points * 2
        shifted[..., :2] += .5
        y, _ = make_features(shifted, mask, np.zeros(4, bool), 1)
        np.testing.assert_allclose(x[:, :65], y[:, :65], atol=2e-6)
        np.testing.assert_allclose(x[:, 67:132], y[:, 67:132], atol=2e-6)
        self.assertFalse(np.allclose(x[:, 65:67], y[:, 65:67]))

    def test_slot_swap_is_involution_and_keeps_ambiguity(self):
        x, _ = make_features(self.sample(), np.ones((4, 2), bool), np.ones(4, bool), 1)
        np.testing.assert_array_equal(swap_slots(swap_slots(x)), x)
        np.testing.assert_array_equal(swap_slots(x)[:, 136], x[:, 136])


if __name__ == '__main__':
    unittest.main()
