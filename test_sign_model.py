import unittest

import numpy as np
import torch

from sign_model import SignGRU
from train_baseline import evaluate, metrics


class ModelTests(unittest.TestCase):
    def test_abstention_counts_as_false_negative(self):
        scores = metrics(np.array([0, 1]), np.array([0, -1]), np.array([True, False]))
        self.assertEqual(scores['accuracy'], .5)
        self.assertEqual(scores['abstentions_no_detection'], 1)
        self.assertEqual(scores['confusion_matrix'][1][64], 1)
        self.assertEqual(scores['per_class'][1]['recall'], 0.)

    def test_empty_clip_rejected_and_kept_in_denominator(self):
        model = SignGRU()
        x = torch.zeros(2, 64, 137)
        observed = torch.zeros(2, 64, dtype=torch.bool)
        observed[0] = True
        scores, predictions, probabilities = evaluate(model, x, observed, np.array([0, 1]))
        self.assertEqual(predictions[1], -1)
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertEqual(scores['abstentions_no_detection'], 1)
        self.assertEqual(sum(sum(row) for row in scores['confusion_matrix']), 2)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
