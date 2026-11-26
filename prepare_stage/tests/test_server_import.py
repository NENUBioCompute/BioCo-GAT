import importlib.util
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from graph_stage.common import ROOT, RELATIONS

spec=importlib.util.spec_from_file_location('server_import',ROOT/'scripts/import_server_graph.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_server_import_reports_duplicates_without_changing_trained_pairs():
    def pair(edges,labels):
        return SimpleNamespace(edge_index=np.asarray(edges,dtype=np.int64),labels=np.asarray(labels,dtype=np.float32))
    bundle={'data':None,'pair_sets':{}}
    for r in RELATIONS:
        bundle['pair_sets'][r]={
            'train':pair([[0,1,1],[0,0,0]],[1,0,0]),
            'val':pair([[2,1],[0,0]],[1,0]),
            'test':pair([[3,4],[0,0]],[1,0]),
        }
    # A legacy fixture has no graph data; isolate the detailed duplicate audit.
    import graph_stage.verify
    original=graph_stage.verify.verify_splits
    graph_stage.verify.verify_splits=lambda b:(_ for _ in ()).throw(ValueError('Repeated supervised pair'))
    try:report=module.split_audit(bundle)
    finally:graph_stage.verify.verify_splits=original
    assert not report['strict_pass']
    for r in RELATIONS:
        row=report['relations'][r]
        assert row['splits']['train']['duplicate_labeled_pairs']==1
        assert row['cross_split_negative_overlaps']=={'train/val':1,'train/test':0,'val/test':0}
        assert bundle['pair_sets'][r]['train'].edge_index.shape[1]==3
