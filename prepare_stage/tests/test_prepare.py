import json
import uuid
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import yaml
from prepare_stage import run as prep
from graph_stage.knowledge import synthetic_inputs, build_knowledge


def fixture_config(tmp_path):
    raw=tmp_path/'raw';synthetic_inputs(raw)
    kbroot=tmp_path/'kb_source';build_knowledge(kbroot,raw)
    kb=kbroot/'knowledgebase'
    # The original Prepare contract includes fold-specific priors and direct
    # evidence provenance, even though graph adaptation excludes MIAMI columns.
    for cohort in ['ADNI']:
        (kb/f'cpg_prior_features_outer_{cohort}.tsv').write_bytes((kb/'cpg_prior_features_global.tsv').read_bytes())
    (kb/'edges_cpg_ad_direct.tsv').write_text('cpg_id\n',encoding='utf-8')
    data=tmp_path/'input';(data/'ADNI').mkdir(parents=True)
    pd.read_csv(raw/'cpg_universe.tsv',sep='\t').to_csv(data/'common_probes.tsv',sep='\t',index=False)
    pd.DataFrame({'sample_id':['200223270014_R03C01','same_rid_other_visit','ad'],
                  'participant_id':['4566','4566','other'],'diagnosis':['CN','CN','AD']}).to_csv(data/'ADNI/pheno.csv',index=False)
    np.save(data/'ADNI/beta_common.npy',np.arange(480,dtype=np.float32).reshape(3,160)/480)
    cfg=yaml.safe_load((prep.ROOT/'config/pipeline.yaml').read_text(encoding='utf-8'))
    cfg['integration']['run_id']='prepare_smoke_'+uuid.uuid4().hex[:12]
    cfg['workspace'].update(prepared_input_dir=str(data),source_knowledgebase_dir=str(kb),cohorts={'ADNI':{}})
    config=tmp_path/'pipeline.yaml';config.write_text(yaml.safe_dump(cfg),encoding='utf-8')
    return config


def test_sample_correction_does_not_spread_to_rid():
    f=pd.DataFrame({'sample_id':['200240850056_R03C01','200298840088_R01C01','other_visit'],
                    'participant_id':['106']*3,'diagnosis':['CN']*3})
    result,keep=prep.corrected_pheno(f,'ADNI')
    assert keep.tolist()==[False,False,True]
    assert result.sample_id.tolist()==['other_visit']
    assert result.diagnosis_revision.eq(prep.REVISION).all()


def test_missing_sample_identifier_rejected():
    with pytest.raises(ValueError,match='Missing or duplicate'):
        prep.corrected_pheno(pd.DataFrame({'sample_id':[np.nan],'diagnosis':['CN']}),'ADNI')


def test_source_matrix_index_must_match_row_order(tmp_path):
    config=fixture_config(tmp_path)
    path=tmp_path/'input/ADNI/pheno.csv';f=pd.read_csv(path);f['matrix_index']=[1,0,2];f.to_csv(path,index=False)
    with pytest.raises(ValueError,match='matrix_index is not ordered'):prep.prepare(config,'export')


def test_prepare_end_to_end_and_tamper_detection(tmp_path):
    config=fixture_config(tmp_path)
    base=prep.prepare(config)
    assert prep.verify(base)['ok']
    f=pd.read_csv(base/'inputs/ADNI/pheno.csv')
    assert f.sample_id.tolist()==['same_rid_other_visit','ad']
    x=np.load(base/'inputs/ADNI/beta_common.npy')
    np.testing.assert_array_equal(x,np.load(tmp_path/'input/ADNI/beta_common.npy')[1:])
    h=json.loads((base/'hypergraph/hypergraph_manifest.json').read_text())
    assert len(h['relation_types'])==4 and h['n_nodes']==160
    prep.prepare(config)  # unchanged files are verified and skipped
    (base/'inputs/ADNI/pheno.csv').write_text('tampered',encoding='utf-8')
    with pytest.raises(ValueError,match='Changed Prepare artifact'):prep.verify(base)


def test_rebuild_blocked_after_graph_initialization(tmp_path):
    config=fixture_config(tmp_path);base=prep.prepare(config)
    (base.parent/'00_graph').mkdir()
    with pytest.raises(ValueError,match='frozen by a graph'):prep.prepare(config,'export',True)


def test_changed_source_requires_new_run(tmp_path):
    config=fixture_config(tmp_path);prep.prepare(config,'export')
    with (tmp_path/'input/ADNI/pheno.csv').open('a') as f:f.write('\n')
    with pytest.raises(ValueError,match='Changed inputs'):prep.prepare(config,'export')


def test_external_config_change_cannot_resume_old_graph(tmp_path):
    config=fixture_config(tmp_path);prep.prepare(config,'export')
    cfg=yaml.safe_load(config.read_text());cfg['seed']+=1;config.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError,match='Changed Prepare configuration'):prep.context(config)


def test_compatibility_core_graph_smoke(tmp_path):
    import subprocess
    import sys
    config=fixture_config(tmp_path);base=prep.prepare(config)
    completed=subprocess.run([sys.executable,str(prep.ROOT/'scripts/run_experiments.py'),
        '--config',str(config),'--suite','core','--pipeline-stage','graph','--profile','smoke'],
        cwd=prep.ROOT,text=True,capture_output=True)
    assert completed.returncode==0,completed.stdout+completed.stderr
    graph=base.parent/'00_graph'
    assert json.loads((graph/'checks/technical_acceptance.json').read_text())['checkpoint_export_replay']
    assert json.loads((graph/'export_policy.json').read_text())['debug_only']
    gate=json.loads((graph/'evaluation/graph_acceptance.json').read_text())
    assert gate['technical_pass'] and gate['strict_split_pass'] and not gate['ready_for_export']
    assert (graph/'checks/pretrain_acceptance.json').exists()
    completion=json.loads((graph/'completion.json').read_text())
    assert completion['independent_acceptance_pass'] and not completion['ready_for_bioco']
    assert (graph/'hypergraph/hyperedges.tsv').read_bytes()==(base/'hypergraph/hyperedges.tsv').read_bytes()
