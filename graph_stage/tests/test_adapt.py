import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from rhbio.adapt import (
    RealDataAdapterError,
    _build_biological_pairs,
    _validate_source_graph,
    prepare_real_data,
)


class RealDataAdapterTests(unittest.TestCase):
    def test_cross_relation_pairs_only_use_shared_external_ids(self):
        hyperedges = pd.DataFrame(
            {
                "hyperedge_id": [
                    "gene_eqtm::G1",
                    "gene_eqtm::G2",
                    "gene_positional::G1",
                    "pathway_eqtm::P1",
                    "pathway_positional::P1",
                ],
                "relation": [
                    "gene_eqtm",
                    "gene_eqtm",
                    "gene_positional",
                    "pathway_eqtm",
                    "pathway_positional",
                ],
                "external_id": ["G1", "G2", "G1", "P1", "P1"],
            }
        )
        pairs = _build_biological_pairs(hyperedges)
        self.assertEqual(len(pairs), 2)
        self.assertEqual(
            set(pairs["pair_type"]),
            {"same_gene_cross_relation", "same_pathway_cross_relation"},
        )

    def test_source_manifest_detects_truncated_artifacts(self):
        nodes = pd.DataFrame({"cpg_id": ["cg1"], "node_index": [0]})
        hyperedges = pd.DataFrame(
            {
                "hyperedge_id": ["gene_eqtm::G1"],
                "relation_type": ["gene_eqtm"],
                "external_id": ["G1"],
            }
        )
        incidence = pd.DataFrame(
            {
                "cpg_id": ["cg1"],
                "hyperedge_id": ["gene_eqtm::G1"],
                "relation_type": ["gene_eqtm"],
            }
        )
        with self.assertRaises(RealDataAdapterError):
            _validate_source_graph(
                nodes,
                hyperedges,
                incidence,
                {"n_nodes": 1, "n_hyperedges": 1, "n_memberships": 2},
            )

    def test_end_to_end_adapter_excludes_miami_features(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "work" / "hypergraph_v1"
            kb = root / "knowledge_base" / "integrated_v1"
            output = root / "work" / "v3_data"
            source.mkdir(parents=True)
            kb.mkdir(parents=True)
            nodes = pd.DataFrame({"cpg_id": ["cg1", "cg2"], "node_index": [0, 1]})
            edges = pd.DataFrame(
                {
                    "hyperedge_id": [
                        "gene_eqtm::G1",
                        "gene_positional::G1",
                        "pathway_eqtm::P1",
                        "pathway_positional::P1",
                    ],
                    "relation_type": [
                        "gene_eqtm",
                        "gene_positional",
                        "pathway_eqtm",
                        "pathway_positional",
                    ],
                    "external_id": ["G1", "G1", "P1", "P1"],
                }
            )
            incidence = pd.DataFrame(
                {
                    "cpg_id": ["cg1", "cg1", "cg2", "cg2"],
                    "hyperedge_id": edges["hyperedge_id"],
                    "relation_type": edges["relation_type"],
                    "membership_weight": 1.0,
                }
            )
            nodes.to_csv(source / "cpg_node_index.tsv", sep="\t", index=False)
            edges.to_csv(source / "hyperedges.tsv", sep="\t", index=False)
            incidence.to_csv(source / "incidence.tsv", sep="\t", index=False)
            (source / "hypergraph_manifest.json").write_text(
                json.dumps(
                    {
                        "n_nodes": 2,
                        "n_hyperedges": 4,
                        "n_memberships": 4,
                        "pathway_scope": "leaf",
                    }
                ),
                encoding="utf-8",
            )
            (kb / "prior_feature_columns.json").write_text(
                json.dumps(["miami_signal", "n_eqtm_genes"]), encoding="utf-8"
            )
            pd.DataFrame(
                {
                    "cpg_id": ["cg1", "cg2"],
                    "miami_signal": [9.0, 8.0],
                    "n_eqtm_genes": [1.0, 2.0],
                }
            ).to_csv(kb / "cpg_prior_features_global.tsv", sep="\t", index=False)
            pd.DataFrame({"ensembl_id": ["G1"], "reactome_pathway_id": ["P1"]}).to_csv(
                kb / "edges_gene_pathway_leaf.tsv", sep="\t", index=False
            )
            cfg = {
                "_project_root": str(root),
                "adapter": {
                    "enabled": True,
                    "source_hypergraph_dir": "work/hypergraph_v1",
                    "knowledgebase_dir": "knowledge_base/integrated_v1",
                    "feature_policy": "external_only",
                    "exclude_feature_prefixes": ["miami_"],
                },
                "data": {
                    "root": str(output),
                    "cpg_features": "cpg_features.npz",
                    "hyperedges": "hyperedges.tsv",
                    "incidence": "incidence.tsv",
                    "hierarchy": "hierarchy.tsv",
                    "biological_pairs": "biological_pairs.tsv",
                    "relations": [
                        "gene_eqtm",
                        "gene_positional",
                        "pathway_eqtm",
                        "pathway_positional",
                    ],
                    "require_all_relations": True,
                    "strict_external_prior": True,
                },
            }
            report = prepare_real_data(cfg)
            self.assertEqual(report["feature_names"], ["n_eqtm_genes"])
            self.assertEqual(report["n_hierarchy_pairs"], 2)
            self.assertEqual(report["n_biological_pairs"], 2)
            with np.load(output / "cpg_features.npz", allow_pickle=False) as payload:
                self.assertEqual(payload["features"].shape, (2, 1))
                self.assertEqual(payload["feature_names"].tolist(), ["n_eqtm_genes"])


if __name__ == "__main__":
    unittest.main()
