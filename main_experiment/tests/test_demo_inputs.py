"""Class-balanced selection, matrix alignment, and smoke-only scope checks."""
import hashlib,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from main_experiment.tests.test_workflow import fixture_input
from main_experiment import engine
from scripts.prepare_demo_inputs import create
from server import main_pipeline as pipeline

def test_demo_selection_is_reproducible_and_preserves_values(tmp_path):
    regional=tmp_path/'regional';fixture_input(regional,include_adni=False)
    full=pd.read_csv(regional/'patients.csv');raw=tmp_path/'raw';raw.mkdir()
    (raw/'common_probes.tsv').write_text('cpg_id\n'+'\n'.join(f'cg{i}' for i in range(13))+'\n')
    for co in ['GSE153712','GSE144858']:
        folder=raw/co;folder.mkdir();f=full[full.cohort.eq(co)].copy().reset_index(drop=True)
        f.insert(0,'matrix_index',np.arange(len(f)));f.to_csv(folder/'pheno.csv',index=False)
        np.save(folder/'beta_common.npy',np.arange(len(f)*13,dtype=np.float32).reshape(len(f),13))
    before={p.relative_to(raw).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in raw.rglob('*') if p.is_file()}
    a,b=create(raw,regional,tmp_path/'raw_demo',tmp_path/'regional_demo')
    a2,b2=create(raw,regional,tmp_path/'raw_demo2',tmp_path/'regional_demo2')
    assert a['sampling']==a2['sampling'] and a['files']==a2['files'] and b['files']==b2['files']
    assert b['demo_only'] and b['patients']==40
    for co in ['GSE153712','GSE144858']:
        assert a['cohorts'][co]['diagnosis_counts']=={'CN':10,'AD':10}
        rows=a['cohorts'][co]['source_rows']
        np.testing.assert_array_equal(np.load(tmp_path/'raw_demo'/co/'beta_common.npy'),np.load(raw/co/'beta_common.npy')[rows])
        assert pd.read_csv(tmp_path/'raw_demo'/co/'pheno.csv').matrix_index.tolist()==list(range(20))
    f,x,names,m=engine.load_data(tmp_path/'regional_demo')
    original=full.set_index(['cohort','sample_id']);indices=[original.index.get_loc((r.cohort,r.sample_id)) for r in f.itertuples()]
    np.testing.assert_array_equal(x,np.load(regional/'regions.npy')[indices])
    assert before=={p.relative_to(raw).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in raw.rglob('*') if p.is_file()}
    with pytest.raises(FileExistsError):create(raw,regional,tmp_path/'raw_demo',tmp_path/'regional_demo')

def test_demo_is_rejected_in_formal_mode_and_used_by_smoke_default(tmp_path,monkeypatch):
    root=Path(__file__).resolve().parents[2];demo=root/'datasets/geo_class_balanced_demo_v1/bioco_portable'
    if not demo.exists():pytest.skip('Demo package is not installed')
    monkeypatch.setattr(pipeline,'run_root',lambda name:tmp_path/name)
    args=SimpleNamespace(run_id='demo_formal',data=demo,graph_release=None,profile='formal',device='cpu',seeds=[17],features=None,epochs=None)
    with pytest.raises(ValueError,match='demo datasets'):pipeline.initialize(args)
    assert not (tmp_path/'demo_formal').exists()
    args.data=None;args.profile='smoke';args.run_id='demo_smoke';pipeline.initialize(args)
    c=pipeline.read(tmp_path/'demo_smoke/run.json')
    assert Path(c['data'])==demo and c['formal'] is False
    assert c['graph_prior']['name']=='prior_server_20261106_v1'
