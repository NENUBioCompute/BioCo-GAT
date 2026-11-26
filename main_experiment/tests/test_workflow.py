"""Main-only dispatch, provenance and a synthetic end-to-end training check."""
import hashlib, json, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from main_experiment import engine
from server import main_pipeline as pipeline

def test_only_main_model_is_available():
    assert engine.METHODS==['bioco_gat']
    with pytest.raises(SystemExit):engine.parser().parse_args(['train','--output','unused','--methods','elastic_net'])
    for value in ['..','../old','x/y','D:/other','']:
        with pytest.raises(ValueError):pipeline.run_root(value)

def test_core_numerics_are_unchanged():
    source=ROOT.parent/'actual-config/bioco_comparison/vendor'
    if not source.exists():pytest.skip('Original distribution is not installed beside this package')
    for name in ['train.py','bioco_model.py','backbone.py','gat.py','clinical_gat_data.py','calibration.py','topology.py']:
        assert (ROOT/'bioco_comparison/vendor'/name).read_bytes()==(source/name).read_bytes()

def fixture_input(folder,include_adni=True):
    folder.mkdir();rng=np.random.default_rng(721);rows=[];values=[]
    names=np.array([f'G{i}|{kind}' for i in range(8) for kind in ['body','promoter']])
    for cohort,cn,ad in [('GSE153712',247,124),('GSE144858',89,83),('ADNI',204,52)]:
        if cohort=='ADNI' and not include_adni:continue
        for i,label in enumerate([0]*cn+[1]*ad):
            age=float(rng.normal(70+label,6));cells=rng.dirichlet(np.ones(6)*5)
            row=dict(cohort=cohort,sample_id=f'SYNTHETIC_{i}',sample_key=f'{cohort}::SYNTHETIC_{i}',entity_id=f'{cohort}::SYNTHETIC_{i}',participant_id=f'SYNTHETIC_{i}',label=label,diagnosis='AD' if label else 'CN',diagnosis_revision='adni_labels_20261102',age=age,age_observed=age,age_source='synthetic',sex='F' if i%2 else 'M')
            row.update(dict(zip(['B','NK','CD4T','CD8T','Mono','Neutro'],cells)));rows.append(row)
            values.append(np.clip(rng.normal(.45,.08,len(names))+(label-.5)*np.linspace(0,.1,len(names)),0,1))
    pd.DataFrame(rows).to_csv(folder/'patients.csv',index=False)
    np.save(folder/'regions.npy',np.array(values,dtype=np.float32));np.save(folder/'region_names.npy',names)
    kb=folder/'work/relational_multiscale_complete/knowledge_base/integrated_v1';kb.mkdir(parents=True)
    pd.DataFrame(dict(gene_symbol=[f'G{i}' for i in range(8)],ensembl_gene_id=[f'ENSG{i}' for i in range(8)])).to_csv(kb/'gene_xref.tsv',sep='\t',index=False)
    pd.DataFrame([dict(ensembl_id=f'ENSG{i}',reactome_pathway_id=f'R{i%2}',pathway_name=f'Synthetic {i%2}',species='Homo sapiens') for i in range(8)]).to_csv(kb/'edges_gene_pathway_leaf.tsv',sep='\t',index=False)
    g=folder/'results/relational_multiscale_complete/graph';g.mkdir(parents=True)
    ids=[f'gene_{r}::ENSG{i}' for r in ['eqtm','positional'] for i in range(8)]+[f'pathway_{r}::R{i}' for r in ['eqtm','positional'] for i in range(2)]
    np.savez(g/'hyperedge_embeddings.npz',hyperedge_ids=np.array(ids),embeddings=rng.normal(size=(len(ids),4)).astype(np.float32))
    files={p.relative_to(folder).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.rglob('*') if p.is_file()}
    version=dict(diagnosis_revision='adni_labels_20261102') if include_adni else dict(data_revision='geo_public_v1',input_scope='geo_public')
    (folder/'manifest.json').write_text(json.dumps(dict(**version,synthetic_fixture=True,warning='SYNTHETIC SMOKE ONLY; no real patient data',files=files)),encoding='utf-8')

@pytest.mark.parametrize('include_adni',[False,True])
def test_complete_synthetic_main_flow_and_tamper_detection(tmp_path,monkeypatch,include_adni):
    data=tmp_path/'synthetic_input';fixture_input(data,include_adni)
    run=tmp_path/'run'
    monkeypatch.setattr(pipeline,'run_root',lambda name:run)
    args=type('Args',(),dict(run_id='synthetic_main_smoke',data=data,graph_release=None,profile='formal',device='cpu',seeds=[17],features=None,epochs=None))()
    with pytest.raises(ValueError,match='Synthetic fixtures'):pipeline.initialize(args)
    args.profile='smoke';pipeline.initialize(args)
    config=pipeline.read(run/'run.json')
    for stage in ['train','evaluate','report']:
        command=list(map(str,pipeline.model_command(config,stage)))
        result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
        assert result.returncode==0,result.stdout+result.stderr
    pipeline.accept(run,config)
    assert pipeline.read(run/'completion.json')['formal'] is False
    assert (run/'01_main/report/index.html').exists()
    assert set(pd.read_csv(run/'01_main/bioco_gat/seed_17/predictions.csv').method)=={'bioco_gat'}
    predictions=pd.read_csv(run/'01_main/bioco_gat/seed_17/predictions.csv')
    assert len(predictions)==(799 if include_adni else 543)
    assert len(pd.read_csv(run/'01_main/bioco_gat/seed_17/metrics.csv'))==(8 if include_adni else 6)
    if not include_adni:assert 'ADNI' not in (run/'01_main/report/index.html').read_text(encoding='utf-8')
    assert not any((run/name).exists() for name in ['04_ablation_cv','05_published','01_benchmark'])
    pred=run/'01_main/bioco_gat/seed_17/predictions.csv';pred.write_text('tampered',encoding='utf-8')
    result=subprocess.run([sys.executable,str(ROOT/'server/accept_outputs.py'),'main','--run',str(run/'01_main')],capture_output=True,text=True)
    assert result.returncode!=0 and 'Artifact changed' in result.stderr
