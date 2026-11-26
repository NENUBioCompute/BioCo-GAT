import unittest

import numpy as np

from rhbio.metrics import binary_link_metrics, effective_rank, grouped_ranking_metrics


class MetricTests(unittest.TestCase):
    def test_perfect_binary_and_ranking_metrics(self):
        labels = np.asarray([1, 0, 0, 1, 0, 0])
        scores = np.asarray([0.9, 0.2, 0.1, 0.8, 0.3, 0.2])
        groups = np.asarray([0, 0, 0, 1, 1, 1])
        self.assertEqual(binary_link_metrics(labels, scores)["roc_auc"], 1.0)
        self.assertEqual(grouped_ranking_metrics(labels, scores, groups)["mrr"], 1.0)

    def test_effective_rank(self):
        rng = np.random.default_rng(4)
        rank, fraction = effective_rank(rng.normal(size=(200, 10)))
        self.assertGreater(rank, 5)
        self.assertGreater(fraction, 0.5)


if __name__ == "__main__":
    unittest.main()
