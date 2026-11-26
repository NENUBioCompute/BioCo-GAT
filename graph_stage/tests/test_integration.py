import json
from pathlib import Path
import numpy as np
import pytest
from rhbio.split import make_grouped_negatives
from graph_stage.common import run_root
from graph_stage.knowledge import synthetic_inputs,build_knowledge,build_hypergraph

def test_train_validation_test_negatives_are_disjoint():
    positives=np.array([[0,1,2],[0,0,0]]);all_nodes=np.ones(50,dtype=int);used=set();sets=[]
    for i in range(3):
        p=make_grouped_negatives(positives[:,i:i+1],positives,all_nodes,5,2,np.random.default_rng(i),used_negatives=used)
        sets.append(set(map(tuple,p.edge_index[:,p.labels==0].T.tolist())))
    assert len(set.union(*sets))==15
    assert all(not sets[i]&sets[j] for i in range(3) for j in range(i))

def test_run_ids_cannot_escape_project():
    for value in ['..','../other','x/y','D:/bad','']:
        with pytest.raises(ValueError):run_root(value)

def test_knowledge_and_hypergraph_are_rebuilt_without_patient_labels(tmp_path):
    raw=tmp_path/'raw';synthetic_inputs(raw);build_knowledge(tmp_path,raw)
    build_hypergraph(tmp_path,{'knowledge':dict(gene_min_members=2,gene_max_members=200,pathway_min_members=3,pathway_max_members=200)})
    m=json.loads((tmp_path/'knowledgebase/knowledgebase_manifest.json').read_text())
    assert m['patient_labels_used'] is False and m['miami_evidence_used'] is False
    assert not any(v.startswith('miami_') for v in m['model_features'])
    h=json.loads((tmp_path/'hypergraph/hypergraph_manifest.json').read_text());assert h['n_nodes']==160 and h['n_hyperedges']==32
    import pandas as pd
    nodes=pd.read_csv(tmp_path/'hypergraph/cpg_node_index.tsv',sep='\t')
    np.testing.assert_array_equal(nodes.node_index,np.arange(160))
    incidence=pd.read_csv(tmp_path/'hypergraph/incidence.tsv',sep='\t')
    np.testing.assert_array_equal(nodes.set_index('node_index').loc[incidence.cpg_node_index].cpg_id,incidence.cpg_id)

def test_smoke_cannot_be_published(tmp_path):
    from graph_stage.release import publish
    with pytest.raises(ValueError,match='cannot be published'):publish('fake',tmp_path,{'profile':'smoke'},{})

def test_linked_downstream_runner_uses_new_graph_packages(monkeypatch,tmp_path):
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'server'))
    import main_pipeline as pipeline
    release=tmp_path/'release';pack=release/'bioco_portable';pack.mkdir(parents=True)
    (release/'manifest.json').write_text('{}');(pack/'manifest.json').write_text('{"files":{}}')
    monkeypatch.setattr(pipeline,'verify_release',lambda p:{'packages':{'bioco_portable':'bioco_portable'}})
    monkeypatch.setattr(pipeline.engine,'load_data',lambda p:(None,None,None,{}))
    monkeypatch.setattr(pipeline,'run_root',lambda n:tmp_path/'run')
    from types import SimpleNamespace
    pipeline.initialize(SimpleNamespace(run_id='linked',data=None,graph_release=release,profile='smoke',device='cpu',seeds=[17],features=None,epochs=None))
    c=pipeline.read(tmp_path/'run/run.json')
    assert Path(c['data'])==pack and c['graph_release_sha256']==pipeline.sha(release/'manifest.json')

def test_linked_input_fingerprint_excludes_old_graph_manifests(monkeypatch,tmp_path):
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'server'))
    import main_pipeline as pipeline
    release=tmp_path/'pack';release.mkdir();(release/'manifest.json').write_text('{"files":{"regions.npy":"old"}}');(release/'regions.npy').write_bytes(b'new')
    result=pipeline.input_hashes(release)
    assert result['regions.npy']==pipeline.sha(release/'regions.npy')
    assert not any('datasets/adni_labels' in name for name in result)
