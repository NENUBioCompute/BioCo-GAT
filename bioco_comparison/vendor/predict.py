"""Unlabelled NEW patients with the same full regional feature schema."""
import argparse
from pathlib import Path
import numpy as np,pandas as pd,joblib,torch
from evaluate import restore
from bioco_model import predict,MODEL_ID

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--patients',required=True);p.add_argument('--regions',required=True);p.add_argument('--names',required=True);p.add_argument('--output',required=True);p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');a=p.parse_args()
    f=pd.read_csv(a.patients);x=np.load(a.regions,allow_pickle=False);names=np.load(a.names,allow_pickle=False);b=joblib.load(a.model)
    np.testing.assert_array_equal(names,b['region_names'])
    if len(x)!=len(f) or not np.isfinite(x).all():raise ValueError('Patient/input mismatch')
    if 'age_observed' not in f:raise ValueError('Supply age_observed (NaN only if unavailable), age and age_source')
    observed=pd.to_numeric(f.age_observed,errors='coerce');missing=observed.isna();f.loc[~missing,'age']=observed[~missing]
    if missing.any() and not f.loc[missing,'age_source'].astype(str).str.contains('PerSEClock').all():raise ValueError('Missing ages require documented predictions')
    device=('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
    c=b['clinical']['pre'].transform(f);m=restore(b,device);prob,delta=predict(m,b['pre'].transform(x,c),c,device)
    result=pd.DataFrame(dict(method=MODEL_ID,probability_ad=prob,predicted_ad=(prob>=b['threshold']).astype(int),threshold=b['threshold'],methylation_increment=delta))
    if 'sample_key' in f:result.insert(0,'sample_key',f.sample_key)
    Path(a.output).parent.mkdir(parents=True,exist_ok=True);result.to_csv(a.output,index=False)
