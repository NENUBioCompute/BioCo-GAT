import unittest

import numpy as np

from rhbio.split import make_grouped_negatives, split_by_hyperedge


class SplitTests(unittest.TestCase):
    def test_split_is_disjoint_and_complete(self):
        pairs = np.vstack([np.arange(24) % 12, np.repeat(np.arange(3), 8)])
        split = split_by_hyperedge(
            pairs,
            {"message": 0.5, "train": 0.2, "val": 0.15, "test": 0.15},
            2,
            np.random.default_rng(3),
        )
        recovered = np.concatenate(
            [split.message, split.train, split.val, split.test], axis=1
        )
        self.assertEqual(recovered.shape[1], pairs.shape[1])
        original = set(map(tuple, pairs.T.tolist()))
        self.assertEqual(set(map(tuple, recovered.T.tolist())), original)
        for edge in range(3):
            self.assertGreaterEqual(int((split.message[1] == edge).sum()), 2)

    def test_negative_sampler_avoids_known_pairs(self):
        positives = np.asarray([[0, 1], [0, 1]], dtype=np.int64)
        full = np.asarray([[0, 2, 1, 3], [0, 0, 1, 1]], dtype=np.int64)
        result = make_grouped_negatives(
            positives,
            full,
            np.asarray([1, 1, 1, 1]),
            2,
            2,
            np.random.default_rng(5),
        )
        known = set(map(tuple, full.T.tolist()))
        for pair, label in zip(result.edge_index.T, result.labels):
            if label == 0:
                self.assertNotIn(tuple(pair.tolist()), known)


if __name__ == "__main__":
    unittest.main()
