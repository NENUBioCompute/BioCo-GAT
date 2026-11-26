import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from rhbio.graph import _build_hyperedge_features, _indexed_hyperedge_mapping


class GraphFeatureTests(unittest.TestCase):
    def test_hyperedge_features_remain_float32(self):
        cpg = np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        hyperedges = pd.DataFrame({"relation": ["r"]})
        splits = {"r": SimpleNamespace(message=np.asarray([[0, 1], [0, 0]]))}
        features, degree = _build_hyperedge_features(cpg, 1, ["r"], hyperedges, splits)
        self.assertEqual(features.dtype, np.float32)
        np.testing.assert_array_equal(degree, np.asarray([2]))

    def test_existing_v1_hyperedge_index_is_reused(self):
        source = pd.DataFrame(
            {
                "hyperedge_index": [0, 1],
                "hyperedge_id": ["e0", "e1"],
                "relation": ["r", "r"],
            }
        )
        mapping = _indexed_hyperedge_mapping(source)
        self.assertEqual(mapping.columns.tolist().count("hyperedge_index"), 1)
        self.assertEqual(mapping["hyperedge_index"].tolist(), [0, 1])

    def test_nonmatching_source_index_is_retained_as_provenance(self):
        source = pd.DataFrame(
            {
                "hyperedge_index": [10, 20],
                "hyperedge_id": ["e0", "e1"],
                "relation": ["r", "r"],
            }
        )
        mapping = _indexed_hyperedge_mapping(source)
        self.assertEqual(mapping["hyperedge_index"].tolist(), [0, 1])
        self.assertEqual(mapping["source_hyperedge_index"].tolist(), [10, 20])


if __name__ == "__main__":
    unittest.main()
