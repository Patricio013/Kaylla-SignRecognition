import unittest

import numpy as np

from prepare_dataset import development_rows, make_sequence


class PreparationTests(unittest.TestCase):
    def test_missing_hand_stays_masked_without_interpolation(self):
        points = np.ones((3, 2, 21, 3), dtype=np.float32)
        present = np.array([[True, False], [False, False], [True, True]])
        points[~present] = np.nan
        values, mask, indices = make_sequence(points, present, np.array([0, 50, 100]))
        self.assertEqual(values.shape, (64, 2, 21, 3))
        np.testing.assert_array_equal(mask, present[indices])
        self.assertTrue((values[~mask] == 0).all())
        np.testing.assert_array_equal(values[mask], points[indices][mask])
        self.assertTrue(np.any(indices == 1))

    def test_all_missing_clip_is_retained(self):
        points = np.full((2, 2, 21, 3), np.nan, dtype=np.float32)
        values, mask, indices = make_sequence(points, np.zeros((2, 2), bool), np.array([0, 40]))
        self.assertFalse(mask.any())
        self.assertTrue((values == 0).all())
        self.assertEqual(set(indices), {0, 1})

    def test_selection_is_nearest_in_time_and_keeps_endpoints(self):
        points = np.zeros((3, 2, 21, 3), dtype=np.float32)
        values, _, indices = make_sequence(points, np.ones((3, 2), bool), np.array([0, 10, 100]))
        self.assertEqual(indices[0], 0)
        self.assertEqual(indices[-1], 2)
        self.assertTrue((np.diff(indices) >= 0).all())
        self.assertEqual(indices[32], 1)

    def test_invalid_missing_coordinates_are_rejected(self):
        with self.assertRaises(ValueError):
            make_sequence(np.zeros((2, 2, 21, 3)), np.zeros((2, 2), bool), np.array([0, 10]))

    def test_manifests_exclude_test_and_pilot_is_new_repetition(self):
        pilot = development_rows(True)
        self.assertEqual(len(pilot), 32)
        self.assertEqual({int(r['repetition']) for r in pilot}, {2})
        full = development_rows(False)
        self.assertEqual(len(full), 2560)
        self.assertTrue(all(int(r['signer_id']) <= 8 for r in full))


if __name__ == '__main__':
    unittest.main()
