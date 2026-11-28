import unittest

import numpy as np

from hand_tracking import HandTracker


def hand(x, y=0.5):
    points = np.zeros((21, 3), dtype=np.float32)
    points[:, :2] = [x, y]
    return points


class TrackerTests(unittest.TestCase):
    def test_duplicate_labels_do_not_discard_a_hand(self):
        points, source, ambiguous, _ = HandTracker().update([hand(.2), hand(.8)], ['Left', 'Left'], 0)
        self.assertEqual(sorted(source.tolist()), [0, 1])
        self.assertTrue(np.isfinite(points).all())
        self.assertTrue(ambiguous)
        self.assertIsInstance(ambiguous, bool)

    def test_order_and_label_changes_do_not_override_motion(self):
        tracker = HandTracker()
        tracker.update([hand(.2), hand(.8)], ['Left', 'Right'], 0)
        points, source, _, _ = tracker.update([hand(.78), hand(.22)], ['Left', 'Right'], 33)
        np.testing.assert_array_equal(source, [1, 0])
        self.assertAlmostEqual(points[0, 0, 0], .22, places=5)

    def test_crossing_uses_velocity(self):
        tracker = HandTracker()
        for t, x in [(0, .2), (33, .3), (66, .4)]:
            tracker.update([hand(x), hand(1 - x)], ['Left', 'Right'], t)
        points, _, ambiguous, _ = tracker.update([hand(.45), hand(.55)], ['Right', 'Left'], 99)
        self.assertAlmostEqual(points[0, 0, 0], .55, places=5)
        self.assertFalse(ambiguous)

    def test_absent_hands_are_not_interpolated(self):
        tracker = HandTracker()
        tracker.update([hand(.2)], ['Left'], 0)
        points, source, _, _ = tracker.update([], [], 33)
        self.assertTrue(np.isnan(points).all())
        np.testing.assert_array_equal(source, [-1, -1])

    def test_expired_track_does_not_keep_old_identity(self):
        tracker = HandTracker()
        tracker.update([hand(.2)], ['Left'], 0)
        points, source, _, _ = tracker.update([hand(.2)], ['Right'], 600)
        self.assertEqual(source[1], 0)
        self.assertTrue(np.isnan(points[0]).all())

    def test_repeated_timestamp_is_rejected(self):
        tracker = HandTracker()
        tracker.update([], [], 10)
        with self.assertRaises(ValueError):
            tracker.update([], [], 10)


if __name__ == '__main__':
    unittest.main()
