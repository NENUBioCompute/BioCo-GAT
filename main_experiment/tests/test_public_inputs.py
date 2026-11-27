"""Export privacy, exact canonical row selection and declared-scope rejection."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from main_experiment import engine
from main_experiment.tests.test_workflow import fixture_input
from scripts.export_geo_inputs import export,PATIENT_COLUMNS

def test_export_contains_only_geo_rows_and_allowlisted_resources(tmp_path):
    source=tmp_path/'source';fixture_input(source)
    secret=source/'latest_visit_audit.csv';secret.write_text('ADNI_RESTRICTED_SENTINEL',encoding='utf-8')
    mp=source/'manifest.json';manifest=json.loads(mp.read_text());manifest['files'][secret.name]=hashlib.sha256(secret.read_bytes()).hexdigest();mp.write_text(json.dumps(manifest))
    manifest['graph_release']={'name':'synthetic_graph','checkpoint_sha256':'synthetic_checkpoint'};mp.write_text(json.dumps(manifest))
    before={p.relative_to(source).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()}
    out=tmp_path/'public';m=export(source,out)
    f,x,names,_=engine.load_data(out)
    original=pd.read_csv(source/'patients.csv');mask=original.cohort.ne('ADNI').to_numpy()
    np.testing.assert_array_equal(x,np.load(source/'regions.npy')[mask])
    assert len(f)==543 and set(f.cohort)=={'GSE153712','GSE144858'}
    assert set(f.columns)==set(PATIENT_COLUMNS)|{'matrix_index'}
    assert not (out/'latest_visit_audit.csv').exists()
    assert 'ADNI' not in (out/'patients.csv').read_text()
    assert 'ADNI_RESTRICTED_SENTINEL' not in (out/'manifest.json').read_text()
    assert m['synthetic_fixture'] is True
    assert m['inherited_graph_prior']['name']=='synthetic_graph'
    assert m['inherited_graph_prior']['embedding_sha256']==m['files']['results/relational_multiscale_complete/graph/hyperedge_embeddings.npz']
    assert before=={p.relative_to(source).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()}
    with pytest.raises(FileExistsError):export(source,out)

def test_public_scope_rejects_adni_rows_even_with_updated_hashes(tmp_path):
    source=tmp_path/'source';fixture_input(source,include_adni=False)
    p=source/'patients.csv';f=pd.read_csv(p);f.loc[0,'cohort']='ADNI';f.to_csv(p,index=False)
    m=source/'manifest.json';manifest=json.loads(m.read_text());manifest['files']['patients.csv']=hashlib.sha256(p.read_bytes()).hexdigest();m.write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='declared scope'):engine.load_data(source)

def test_default_package_uses_selected_graph_prior(tmp_path,monkeypatch):
    from server import main_pipeline as pipeline
    from graph_stage.release import canonical_template
    from types import SimpleNamespace
    root=Path(__file__).resolve().parents[2]
    expected=root/'datasets/geo_public_prior_server_20261106_v1/bioco_portable'
    if not expected.exists():pytest.skip('Distributed input package is not installed')
    monkeypatch.setattr(pipeline,'run_root',lambda name:tmp_path/'run')
    pipeline.initialize(SimpleNamespace(run_id='selected_graph',data=None,graph_release=None,profile='formal',device='cpu',seeds=[17],features=None,epochs=None))
    c=pipeline.read(tmp_path/'run/run.json')
    assert Path(c['data'])==expected
    assert c['graph_prior']['name']=='prior_server_20261106_v1'
    assert c['graph_prior']['embedding_sha256']=='9878fb6ccd595010b3332e5bfe4e553add61f4931529d0750d791b693f2fc53d'
    assert canonical_template()==expected
