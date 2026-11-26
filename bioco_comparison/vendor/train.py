"""Train BioCo-GAT only; lock all source selections before evaluate.py."""
import argparse,copy,json,time
from pathlib import Path
import joblib,numpy as np,pandas as pd,torch
from threadpoolctl import threadpool_limits
from clinical_gat_data import fit_clinical,ConditionalRegions
from bioco_model import fit,MODEL_ID,DISPLAY_NAME,FULL_NAME,LEGACY_METHOD
from calibration import fit_oof_calibration
from topology import topology
from data_io import load_data,plan
from utils import write_json,digest_file,validation_selection

def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    f,x,names,manifest=load_data(a.data);y=f.label.to_numpy()
    sources={p.name:digest_file(p) for pattern in ['*.py','*.json'] for p in Path(__file__).parent.glob(pattern)}
    settings={k:v for k,v in vars(a).items() if k not in ['resume','resolved_device']}
    if a.resume:
        old=json.loads((out/'experiment.json').read_text(encoding='utf-8'))
        if old.get('origin')=='imported_selected_checkpoints':raise ValueError('Imported runs are evaluation-only; train in a new output')
        if old['settings']!=settings or old['source_sha256']!=sources or old['input_manifest']!=manifest:raise ValueError('Resume configuration/code/data mismatch')
    else:
        if any(out.iterdir()):raise FileExistsError('Use a new output or --resume')
        write_json(out/'experiment.json',dict(method=MODEL_ID,display_name=DISPLAY_NAME,full_name=FULL_NAME,legacy_method=LEGACY_METHOD,
            origin='native_training',settings=settings,source_sha256=sources,input_manifest=manifest,historical_external_use=False,
            bioco_provenance_basis='Project author clarification 2026-11-05; supersedes erroneous legacy input-manifest exposure assertions.'))
        snap=out/'source_snapshot';snap.mkdir()
        for name in sources:(snap/name).write_bytes((Path(__file__).parent/name).read_bytes())
    a.resolved_device=('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
    if a.resolved_device=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA unavailable; use --device cpu')
    torch.set_num_threads(a.cpu_threads);f.to_csv(out/'patient_inventory.csv',index=False);start=time.perf_counter()
    for seed in a.seeds:
        folder=out/f'seed_{seed}';folder.mkdir(exist_ok=True)
        if (folder/'selection_lock.json').exists():
            lock=json.loads((folder/'selection_lock.json').read_text(encoding='utf-8'))
            if digest_file(folder/'model.joblib')!=lock['model_sha256']:raise ValueError('Changed checkpoint')
            continue
        tr,va,ext=plan(f,seed)
        clinical,trials=fit_clinical(f.iloc[tr],y[tr],f.iloc[va],y[va]);selected=clinical['selected']
        c=selected['pre'].transform(f.iloc[tr]);vc=selected['pre'].transform(f.iloc[va]);best=None;hist=[]
        calibration=fit_oof_calibration(f.iloc[tr],y[tr],selected,seed)
        pd.DataFrame(dict(sample_key=f.iloc[tr].sample_key.to_numpy(),label=y[tr],clinical_oof_logit=calibration['oof_logits'])).to_csv(folder/'clinical_oof.csv',index=False)
        calibration={k:v for k,v in calibration.items() if k not in ['oof_logits','oof_labels']}
        write_json(folder/'clinical_calibration.json',calibration)
        for view in a.views:
            pre=ConditionalRegions(x[tr],c,y[tr],names,view,a.features)
            graph=topology(a.data,pre.names,a.pathways)
            model,vp,q,h=fit(graph,pre,selected['model'],calibration,pre.transform(x[tr],c),c,y[tr],pre.transform(x[va],vc),vc,y[va],a,seed)
            hist.extend([dict(view=view,**row) for row in h])
            if best is None or q['validation_auc']>best[0]:
                best=(q['validation_auc'],dict(schema_version=1,method=MODEL_ID,display_name=DISPLAY_NAME,legacy_method=LEGACY_METHOD,
                    clinical=selected,pre=pre,graph=graph,region_names=names,
                    config=dict(calibration=calibration,width=a.width,heads=a.heads),state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}),vp.copy(),dict(**q,view=view))
            print(f'seed={seed} view={view} val_auc={q["validation_auc"]:.4f} epoch={q["epoch"]}',flush=True)
            del model
        _,bundle,vp,q=best;cut,_,quality=validation_selection(y[va],vp,np.zeros(len(va),int),.1)
        bundle['threshold']=cut;joblib.dump(bundle,folder/'model.joblib')
        write_json(folder/'selection_lock.json',dict(method=MODEL_ID,**q,**quality,threshold=cut,model_sha256=digest_file(folder/'model.joblib'),
            train_keys=f.iloc[tr].sample_key.tolist(),validation_keys=f.iloc[va].sample_key.tolist(),external_used_for_selection=False))
        pd.DataFrame(hist).to_csv(folder/'history.csv',index=False);pd.DataFrame(trials).to_csv(folder/'clinical_candidates.csv',index=False)
    write_json(out/'selection_complete.json',dict(complete=True,method=MODEL_ID,seeds=a.seeds,seconds=time.perf_counter()-start))
    print(f'Training locked. Run: python evaluate.py --data {a.data} --run {a.output} --device {a.device}',flush=True)

def parser():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',required=True);p.add_argument('--resume',action='store_true')
    p.add_argument('--seeds',nargs='+',type=int,default=[0,17,42,123,666]);p.add_argument('--features',type=int,default=512)
    p.add_argument('--pathways',type=int,default=48);p.add_argument('--width',type=int,default=16);p.add_argument('--heads',type=int,default=2)
    p.add_argument('--epochs',type=int,default=50);p.add_argument('--eval-every',type=int,default=5);p.add_argument('--patience',type=int,default=4)
    p.add_argument('--lr',type=float,default=.001);p.add_argument('--batch-size',type=int,default=64);p.add_argument('--cpu-threads',type=int,default=4)
    p.add_argument('--views',nargs='+',choices=['raw','relative'],default=['raw','relative']);p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--noise-style',type=float,default=.15);p.add_argument('--noise-independent',type=float,default=.05)
    p.add_argument('--noise-context',type=float,default=.03);p.add_argument('--consistency-weight',type=float,default=.2)
    return p


if __name__=='__main__':
    p=parser()
    a=p.parse_args()
    if min(a.features,a.pathways,a.width,a.heads,a.eval_every,a.patience,a.batch_size,a.cpu_threads)<1 or a.batch_size<2 or a.epochs<0 or a.lr<=0 or a.batch_size%2 or a.width%a.heads or len(set(a.seeds))!=len(a.seeds) or min(a.noise_style,a.noise_independent,a.noise_context,a.consistency_weight)<0:p.error('Invalid configuration')
    with threadpool_limits(limits=a.cpu_threads):run(a)
