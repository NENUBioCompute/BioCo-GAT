from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import torch
from graph_stage.common import RELATIONS,write,read,sha
from graph_stage.verify import verify_splits,accept_before_export,require_export_acceptance


def bundle_fixture():
    b={'data':{},'pair_sets':{},'cpg_ids':np.arange(30),'hyperedge_ids':np.arange(4)}
    for i,r in enumerate(RELATIONS):
        msg=torch.tensor([[0],[i]])
        b['data'][('cpg',r,'hyperedge')]=SimpleNamespace(edge_index=msg)
        b['data'][('hyperedge','rev_'+r,'cpg')]=SimpleNamespace(edge_index=msg.flip(0))
        b['pair_sets'][r]={s:SimpleNamespace(edge_index=np.array([[j,j+3],[i,i]]),labels=np.array([1.,0.]),group_ids=np.array([0,0]))
                               for s,j in [('train',1),('val',2),('test',3)]}
    return b


@pytest.mark.parametrize('corruption,match',[('duplicate','Repeated supervised pair'),('cross_split','Negative pair shared'),('known_positive','Known positive'),('bounds','outside graph')])
def test_strict_gate_rejects_legacy_split_defects(corruption,match):
    b=bundle_fixture();r=RELATIONS[0];p=b['pair_sets'][r]['train']
    assert verify_splits(b)[r]['negative_pairs']==3
    if corruption=='duplicate':
        p.edge_index=np.column_stack([p.edge_index,p.edge_index[:,1]])
        p.labels=np.append(p.labels,0);p.group_ids=np.append(p.group_ids,0)
    elif corruption=='cross_split':b['pair_sets'][r]['val'].edge_index[0,1]=4
    elif corruption=='known_positive':p.edge_index[0,1]=2
    else:p.edge_index[0,1]=-1
    with pytest.raises(ValueError,match=match):verify_splits(b)


def test_gate_persists_failure_and_blocks_export(tmp_path,monkeypatch):
    import graph_stage.verify as verifier
    monkeypatch.setattr(verifier,'accept',lambda *a,**kw:(_ for _ in ()).throw(ValueError('Repeated supervised pair')))
    with pytest.raises(ValueError,match='Repeated supervised pair'):accept_before_export(tmp_path,{'profile':'formal'},{})
    report=read(tmp_path/'evaluation/graph_acceptance.json')
    assert not report['technical_pass'] and not report['ready_for_export']
    with pytest.raises(ValueError,match='Strict graph acceptance'):require_export_acceptance(tmp_path,{'profile':'formal'},{})


def test_pretrain_never_fits_a_rejected_split(tmp_path,monkeypatch):
    import graph_stage.verify as verifier
    import rhbio.graph as graph
    import rhbio.trainer as trainer
    from graph_stage.tasks import execute
    monkeypatch.setattr(graph,'load_graph_bundle',lambda *args:bundle_fixture())
    monkeypatch.setattr(verifier,'accept',lambda *a,**kw:(_ for _ in ()).throw(ValueError('Negative pair shared')))
    monkeypatch.setattr(trainer,'train_model',lambda *args:pytest.fail('Training must not start'))
    with pytest.raises(ValueError,match='Negative pair shared'):execute('pretrain',tmp_path,{'profile':'formal'},{'paths':{'graph_bundle':'unused'}})


@pytest.mark.parametrize('science',[True,False])
def test_gate_requires_both_strict_checks_and_scientific_gate(tmp_path,monkeypatch,science):
    import graph_stage.verify as verifier
    import rhbio.gate as gate
    cfg={'paths':{key:str(tmp_path/key) for key in ['graph_bundle','checkpoint','structure_metrics','diagnostics','biology_validation','gate_report']}}
    for path in cfg['paths'].values():write(path,{'fixture':True})
    pd.DataFrame({'auprc':[0.8],'roc_auc':[0.9]}).to_csv(cfg['paths']['structure_metrics'],index=False)
    expected={'ready_for_patient_stage':science};write(cfg['paths']['gate_report'],expected)
    monkeypatch.setattr(verifier,'accept',lambda *args,**kw:{'splits':{'fixture':'passed'}})
    monkeypatch.setattr(gate,'build_gate_report',lambda cfg:expected)
    report=accept_before_export(tmp_path,{'profile':'formal'},cfg)
    assert report['strict_split_pass'] and report['ready_for_export']==science
    if science:
        require_export_acceptance(tmp_path,{'profile':'formal'},cfg)
        write(cfg['paths']['checkpoint'],{'changed':True})
        with pytest.raises(ValueError,match='Changed accepted graph artifact'):require_export_acceptance(tmp_path,{'profile':'formal'},cfg)
    else:
        with pytest.raises(ValueError,match='Scientific graph acceptance'):require_export_acceptance(tmp_path,{'profile':'formal'},cfg)
        assert not require_export_acceptance(tmp_path,{'profile':'formal'},cfg,technical=True)['ready_for_export']


def test_export_without_gate_receipt_is_rejected(tmp_path):
    with pytest.raises(ValueError,match='before exporting'):require_export_acceptance(tmp_path,{'profile':'formal'},{})
