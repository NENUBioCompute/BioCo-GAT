"""Build NEW class-balanced GEO demo inputs without changing source inputs."""
import argparse,hashlib,json,shutil,sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'bioco_comparison/vendor'))
from data_io import load_data
from scripts.export_geo_inputs import PATIENT_COLUMNS,STRUCTURE

RAW=ROOT/'work/inputs/fixed_preprocessing_v1'
REGIONAL=ROOT/'datasets/geo_public_prior_server_20261106_v1/bioco_portable'
DEMO_RAW=ROOT/'work/inputs/class_balanced_demo_v1'
DEMO_REGIONAL=ROOT/'datasets/geo_class_balanced_demo_v1/bioco_portable'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def create(raw=RAW,regional=REGIONAL,output_raw=DEMO_RAW,output_regional=DEMO_REGIONAL,per_class=10,seed=17):
    raw=Path(raw).resolve();regional=Path(regional).resolve()
    output_raw=Path(output_raw).resolve();output_regional=Path(output_regional).resolve()
    if output_raw.exists() or output_regional.exists():raise FileExistsError('Use NEW demo output directories')
    if per_class<10:raise ValueError('At least 10 samples per class are required for source calibration')
    frame,x,names,parent=load_data(regional);rng=np.random.default_rng(seed)
    chosen={};source_hashes={};raw_inputs={};selected_keys=[]
    for co in ['GSE153712','GSE144858']:
        path=raw/co/'pheno.csv';f=pd.read_csv(path,dtype={'sample_id':str,'participant_id':str})
        if f.sample_id.duplicated().any():raise ValueError('Duplicate sample IDs: '+co)
        if f.matrix_index.tolist()!=list(range(len(f))):raise ValueError('Source row indexing is not aligned: '+co)
        beta=np.load(raw/co/'beta_common.npy',mmap_mode='r',allow_pickle=False)
        if beta.shape[0]!=len(f):raise ValueError('CpG matrix/phenotype row mismatch: '+co)
        rows=[]
        for diagnosis in ['CN','AD']:
            eligible=np.flatnonzero(f.diagnosis.eq(diagnosis))
            if len(eligible)<per_class:raise ValueError('Insufficient '+diagnosis+' samples in '+co)
            rows.extend(rng.choice(eligible,per_class,replace=False).tolist())
        rows=np.sort(rows);demo=f.iloc[rows][[c for c in PATIENT_COLUMNS if c in f]].copy().reset_index(drop=True)
        demo.insert(0,'matrix_index',np.arange(len(demo)))
        selected_keys.extend((co,sid) for sid in demo.sample_id)
        chosen[co]=dict(source_rows=rows.tolist(),sample_ids=demo.sample_id.tolist(),diagnosis_counts=demo.diagnosis.value_counts().to_dict(),n_cpgs=beta.shape[1])
        source_hashes[co+'/pheno.csv']=sha(path);source_hashes[co+'/beta_common.npy']=sha(raw/co/'beta_common.npy')
        raw_inputs[co]=(demo,beta,rows)
    lookup=frame.set_index(['cohort','sample_id'])
    if not lookup.index.is_unique:raise ValueError('Duplicate regional sample keys')
    for co,(demo,_,_) in raw_inputs.items():
        aligned=lookup.loc[[(co,sid) for sid in demo.sample_id]]
        if not np.array_equal(aligned.diagnosis.to_numpy(),demo.diagnosis.to_numpy()):raise ValueError('CpG/regional diagnosis mismatch')
    selected=set(selected_keys);indices=np.array([i for i,r in enumerate(frame[['cohort','sample_id']].itertuples(index=False)) if (r.cohort,str(r.sample_id)) in selected])
    if len(indices)!=4*per_class:raise ValueError('Regional demo sample coverage mismatch')
    output_raw.mkdir(parents=True);output_regional.mkdir(parents=True)
    shutil.copyfile(raw/'common_probes.tsv',output_raw/'common_probes.tsv')
    for co,(demo,beta,rows) in raw_inputs.items():
        target=output_raw/co;target.mkdir();demo.to_csv(target/'pheno.csv',index=False)
        np.save(target/'beta_common.npy',np.asarray(beta[rows]),allow_pickle=False)
    sampling=dict(seed=seed,per_class_per_cohort=per_class,classes=['CN','AD'],selection='Without replacement; original row order retained; all CpGs/regions retained')
    raw_manifest=dict(schema_version=1,demo_only=True,profile='smoke',sampling=sampling,cohorts=chosen,
        source_sha256={**source_hashes,'common_probes.tsv':sha(raw/'common_probes.tsv')},
        files={p.relative_to(output_raw).as_posix():sha(p) for p in sorted(output_raw.rglob('*')) if p.is_file()})
    if parent.get('synthetic_fixture'):raw_manifest['synthetic_fixture']=True
    (output_raw/'demo_manifest.json').write_text(json.dumps(raw_manifest,indent=2),encoding='utf-8')
    subset=frame.iloc[indices][[c for c in PATIENT_COLUMNS if c in frame]].copy().reset_index(drop=True)
    subset.insert(0,'matrix_index',np.arange(len(subset)));subset.to_csv(output_regional/'patients.csv',index=False)
    np.save(output_regional/'regions.npy',np.asarray(x[indices]),allow_pickle=False)
    for rel in STRUCTURE:
        dest=output_regional/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(regional/rel,dest)
    manifest=dict(schema_version=1,data_revision='geo_public_v1',input_scope='geo_public',demo_only=True,profile='smoke',
        patients=len(subset),regions=len(names),sampling=sampling,
        cohort_counts={co:{str(k):int(v) for k,v in group.label.value_counts().sort_index().items()} for co,group in subset.groupby('cohort')},
        inherited_graph_prior=parent.get('inherited_graph_prior'),
        provenance=dict(operation='Exact class-balanced row subset for demonstration only; no refitting',source_manifest_sha256=sha(regional/'manifest.json')),
        files={p.relative_to(output_regional).as_posix():sha(p) for p in sorted(output_regional.rglob('*')) if p.is_file()})
    if parent.get('synthetic_fixture'):manifest['synthetic_fixture']=True
    (output_regional/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    load_data(output_regional)
    print('Created smoke-only GEO demo:',len(subset),'participants; seed:',seed)
    for co in chosen:print(co,chosen[co]['diagnosis_counts'],'CpGs:',chosen[co]['n_cpgs'])
    return raw_manifest,manifest

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--raw',type=Path,default=RAW);p.add_argument('--regional',type=Path,default=REGIONAL)
    p.add_argument('--output-raw',type=Path,default=DEMO_RAW);p.add_argument('--output-regional',type=Path,default=DEMO_REGIONAL)
    p.add_argument('--per-class',type=int,default=10);p.add_argument('--seed',type=int,default=17);a=p.parse_args()
    create(a.raw,a.regional,a.output_raw,a.output_regional,a.per_class,a.seed)
