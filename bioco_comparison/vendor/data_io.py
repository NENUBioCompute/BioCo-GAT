"""Portable inputs; pre-aligned regions, no dependency on the original project."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from utils import digest_file
import json
from input_policy import check_cohorts, cohorts_for

def load_data(path):
    root=Path(path);manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    cohorts_for(manifest)
    for rel,expected in manifest['files'].items():
        if digest_file(root/rel)!=expected:raise ValueError('Input changed: '+rel)
    f=pd.read_csv(root/'patients.csv');x=np.load(root/'regions.npy',mmap_mode='r',allow_pickle=False)
    check_cohorts(f,manifest)
    adni=f.cohort.eq('ADNI')
    if adni.any() and not f.loc[adni,'diagnosis_revision'].eq('adni_labels_20261102').all():
        raise ValueError('Missing ADNI row revision')
    rules=json.loads(Path(__file__).with_name('adni_diagnosis_corrections.json').read_text(encoding='utf-8'))
    for rule in rules:
        mask=adni & f.sample_id.astype(str).isin([rule['sample_id'], *rule.get('technical_replicate_sample_ids',[])])
        if mask.any():
            if rule['corrected_diagnosis']=='MCI' or not f.loc[mask,'diagnosis'].eq(rule['corrected_diagnosis']).all():
                raise ValueError('Uncorrected ADNI sample: '+rule['sample_id'])
            if not pd.to_numeric(f.loc[mask,'participant_id'],errors='raise').eq(rule['RID']).all():
                raise ValueError('ADNI correction RID mismatch')
    if not f.loc[adni,'diagnosis'].map({'CN':0,'AD':1}).eq(f.loc[adni,'label']).all():
        raise ValueError('ADNI diagnosis/label mismatch')
    names=np.load(root/'region_names.npy',allow_pickle=False)
    required={'patients.csv','regions.npy','region_names.npy',
        'work/relational_multiscale_complete/knowledge_base/integrated_v1/gene_xref.tsv',
        'work/relational_multiscale_complete/knowledge_base/integrated_v1/edges_gene_pathway_leaf.tsv',
        'results/relational_multiscale_complete/graph/hyperedge_embeddings.npz'}
    if not required.issubset(manifest['files']):raise ValueError('Incomplete input hash manifest')
    if len(set(names))!=len(names):raise ValueError('Duplicate region names')
    if x.shape!=(len(f),len(names)) or not np.isfinite(x).all():raise ValueError('Input shape/values')
    if f.sample_key.duplicated().any() or f.entity_id.duplicated().any():raise ValueError('Duplicate patients')
    obs=pd.to_numeric(f.age_observed,errors='coerce');missing=obs.isna()
    if not f.loc[missing,'age_source'].astype(str).str.contains('PerSEClock').all():raise ValueError('Missing-age provenance')
    f.loc[~missing,'age']=obs[~missing];f.loc[~missing,'age_source']='observed'
    if not set(f.label.unique())=={0,1}:raise ValueError('Expected CN=0,AD=1')
    return f,x,names,manifest

def plan(frame,seed):
    source=np.flatnonzero(frame.cohort.eq('GSE153712'))
    tr,va=train_test_split(source,test_size=.2,random_state=seed,stratify=frame.iloc[source].label.to_numpy())
    external=np.concatenate([np.flatnonzero(frame.cohort.eq(c)) for c in ['GSE144858','ADNI']])
    return np.sort(tr),np.sort(va),external
