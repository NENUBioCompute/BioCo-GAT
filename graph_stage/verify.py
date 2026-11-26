"""Independent graph contracts and gate recomputation; no model fitting."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .common import RELATIONS,STEPS,check,sha,verify_step,write,read

def verify_splits(bundle):
    data=bundle['data'];counts={}
    for relation in RELATIONS:
        splits=bundle['splits'][relation] if 'splits' in bundle else None
        message=data[('cpg',relation,'hyperedge')].edge_index.cpu().numpy()
        positives=[set(map(tuple,message.T.tolist()))];all_supervised=[];negative_sets=[]
        for name in ['train','val','test']:
            p=bundle['pair_sets'][relation][name]
            check(p.edge_index.ndim==2 and p.edge_index.shape[0]==2 and np.issubdtype(p.edge_index.dtype,np.integer),'Invalid pair indices: '+relation+'/'+name)
            check(p.labels.ndim==1 and p.group_ids.ndim==1 and p.edge_index.shape[1]==len(p.labels)==len(p.group_ids),'Pair/label/group length mismatch: '+relation+'/'+name)
            check(np.all(p.edge_index>=0) and np.all(p.edge_index[0]<len(bundle['cpg_ids'])) and np.all(p.edge_index[1]<len(bundle['hyperedge_ids'])),'Pair index outside graph: '+relation+'/'+name)
            pairs=list(map(tuple,p.edge_index.T.tolist()))
            check(len(pairs)==len(set(pairs)),'Repeated supervised pair: '+relation+'/'+name)
            check(np.isfinite(p.labels).all() and set(np.unique(p.labels))=={0.,1.},'Empty/one-class link split: '+relation+'/'+name)
            positives.append({pair for pair,label in zip(pairs,p.labels) if label==1})
            negative_sets.append({pair for pair,label in zip(pairs,p.labels) if label==0})
            all_supervised.append(set(pairs))
            check(len(p.group_ids)==len(p.labels),'Link ranking groups missing')
            order=np.argsort(p.group_ids,kind='stable');_,starts=np.unique(p.group_ids[order],return_index=True)
            check(np.all(np.add.reduceat(p.labels[order],starts)==1),'Invalid ranking group positive count')
            targets=p.edge_index[1,order]
            check(np.array_equal(np.minimum.reduceat(targets,starts),np.maximum.reduceat(targets,starts)),'Ranking group mixes hyperedges')
        for i in range(4):
            for j in range(i):check(not positives[i]&positives[j],'Held-out positives leaked into message/train/validation/test')
        known=set().union(*positives)
        for i,negative in enumerate(negative_sets):
            check(not negative&known,'Known positive sampled as a negative')
            for j in range(i):check(not negative&negative_sets[j],'Negative pair shared across supervised splits')
        reverse=data[('hyperedge','rev_'+relation,'cpg')].edge_index.cpu().numpy()
        np.testing.assert_array_equal(reverse,message[::-1])
        check(message.shape[1]==len(positives[0]),'Repeated message membership')
        counts[relation]=dict(message=len(positives[0]),train=len(positives[1]),val=len(positives[2]),test=len(positives[3]),negative_pairs=sum(map(len,negative_sets)))
    return counts

def accept_before_export(root,c,cfg):
    """Run the downstream contracts at the graph gate, before any export."""
    report=dict(profile=c['profile'],technical_pass=False,strict_split_pass=False,
                scientific_gate_pass=False,ready_for_export=False,debug_only=c['profile']=='smoke')
    try:
        checked=accept(root,c,cfg,through='biology',technical=True)
        report.update(technical_pass=True,strict_split_pass=True,splits=checked['splits'])
        from rhbio.gate import build_gate_report
        audit_cfg=json.loads(json.dumps(cfg));audit_cfg['paths']['gate_report']=str(root/'checks/pre_export_recomputed_gate.json')
        rebuilt=build_gate_report(audit_cfg)
        check(rebuilt==read(cfg['paths']['gate_report']),'Gate does not match frozen metrics/thresholds')
        metrics=pd.read_csv(cfg['paths']['structure_metrics'])
        check(np.isfinite(metrics[['auprc','roc_auc']]).all().all(),'Non-finite graph structure metrics')
        report['scientific_gate_pass']=bool(rebuilt['ready_for_patient_stage'])
        report['ready_for_export']=bool(c['profile']=='formal' and report['scientific_gate_pass'])
        report['files']={key:sha(cfg['paths'][key]) for key in ['graph_bundle','checkpoint','structure_metrics','diagnostics','biology_validation','gate_report']}
    except Exception as exc:
        report.update(technical_pass=False,ready_for_export=False,error=str(exc))
        write(root/'evaluation/graph_acceptance.json',report)
        raise
    write(root/'evaluation/graph_acceptance.json',report)
    return report


def require_export_acceptance(root,c,cfg,technical=False):
    path=root/'evaluation/graph_acceptance.json'
    check(path.exists(),'Run the graph gate with strict acceptance before exporting')
    report=read(path)
    check(report['profile']==c['profile'] and report['technical_pass'] and report['strict_split_pass'],'Strict graph acceptance failed')
    check(c['profile'] in ['formal','smoke'],'Unrecognized graph profile')
    if c['profile']=='formal' and not technical:check(report['ready_for_export'] and report['scientific_gate_pass'] and not report['debug_only'],'Scientific graph acceptance failed')
    for key,digest in report['files'].items():check(sha(cfg['paths'][key])==digest,'Changed accepted graph artifact: '+key)
    return report


def accept(root,c,cfg,through='controls',technical=False,replay=False):
    from rhbio.io import load_raw_graph
    from rhbio.graph import load_graph_bundle
    level=STEPS.index(through)
    check(technical or level>=STEPS.index('gate'),'Partial checks before the graph gate require --technical')
    replay=replay or (not technical and level>=STEPS.index('export'))
    for step in STEPS[:level+1]:verify_step(root,step)
    result=dict(technical_pass=True,profile=c['profile'],through=through,patient_labels_used=False)
    if level>=STEPS.index('hypergraph'):
        from scipy.sparse import load_npz
        nodes=pd.read_csv(root/'hypergraph/cpg_node_index.tsv',sep='\t');edges=pd.read_csv(root/'hypergraph/hyperedges.tsv',sep='\t');inc=pd.read_csv(root/'hypergraph/incidence.tsv',sep='\t')
        check(nodes.cpg_id.is_unique and edges.hyperedge_id.is_unique and not inc.duplicated(['cpg_id','hyperedge_id']).any(),'Duplicate graph IDs/memberships')
        np.testing.assert_array_equal(nodes.node_index,np.arange(len(nodes)))
        np.testing.assert_array_equal(edges.hyperedge_index,np.arange(len(edges)))
        np.testing.assert_array_equal(inc.groupby('hyperedge_index').size().reindex(edges.hyperedge_index),edges.n_members)
        check((nodes.set_index('node_index').loc[inc.cpg_node_index].cpg_id.to_numpy()==inc.cpg_id.to_numpy()).all(),'Wrong CpG index mapping')
        check((edges.set_index('hyperedge_index').loc[inc.hyperedge_index].hyperedge_id.to_numpy()==inc.hyperedge_id.to_numpy()).all(),'Wrong hyperedge index mapping')
        matrix=load_npz(root/'hypergraph/incidence_binary.npz');check(matrix.shape==(len(nodes),len(edges)) and matrix.nnz==len(inc),'Sparse incidence mismatch')
        check(np.all(np.asarray(matrix[inc.cpg_node_index.to_numpy(),inc.hyperedge_index.to_numpy()]).ravel()==1),'Sparse membership values mismatch')
    if level>=STEPS.index('prepare'):
        raw=load_raw_graph(root/'data/cpg_features.npz',root/'data/hyperedges.tsv',root/'data/incidence.tsv',RELATIONS,root/'data/hierarchy.tsv',root/'data/biological_pairs.tsv')
        check(not any(str(v).startswith('miami_') for v in raw.feature_names),'Target-derived features in graph encoder')
        result.update(n_cpg=len(raw.cpg_ids),n_hyperedges=len(raw.hyperedges),n_incidence=len(raw.incidence))
    if level>=STEPS.index('split'):
        bundle=load_graph_bundle(cfg['paths']['graph_bundle']);result['splits']=verify_splits(bundle)
        data=bundle['data'];np.testing.assert_array_equal(bundle['cpg_ids'].astype(str),raw.cpg_ids.astype(str))
        np.testing.assert_array_equal(bundle['hyperedge_ids'].astype(str),raw.hyperedges.hyperedge_id.astype(str))
        from rhbio.graph import _build_hyperedge_features,_standardize
        expected_x,mean,std=_standardize(raw.cpg_features)
        np.testing.assert_allclose(data['cpg'].x.numpy(),expected_x,atol=1e-6,rtol=1e-6)
        np.testing.assert_array_equal(bundle['feature_names'].astype(str),raw.feature_names.astype(str))
        np.testing.assert_allclose(bundle['feature_mean'],mean,atol=1e-6,rtol=1e-6)
        np.testing.assert_allclose(bundle['feature_std'],std,atol=1e-6,rtol=1e-6)
        cpg_lookup={name:i for i,name in enumerate(raw.cpg_ids.astype(str))};edge_lookup={name:i for i,name in enumerate(bundle['hyperedge_ids'].astype(str))}
        for relation in RELATIONS:
            expected={(cpg_lookup[str(row.cpg_id)],edge_lookup[str(row.hyperedge_id)]) for row in raw.incidence[raw.incidence.relation.eq(relation)].itertuples()}
            actual=set(map(tuple,data[('cpg',relation,'hyperedge')].edge_index.numpy().T.tolist()))
            for split in ['train','val','test']:
                p=bundle['pair_sets'][relation][split];actual.update(map(tuple,p.edge_index[:,p.labels==1].T.tolist()))
                _,group_counts=np.unique(p.group_ids,return_counts=True)
                check(np.all(group_counts==1+cfg['split']['negatives_per_positive']),'Wrong negative/positive ranking ratio')
            check(actual==expected,'Split does not exactly partition raw incidence: '+relation)
        from types import SimpleNamespace
        msg={r:SimpleNamespace(message=data[('cpg',r,'hyperedge')].edge_index.numpy()) for r in RELATIONS}
        features,degrees=_build_hyperedge_features(data['cpg'].x.numpy(),len(raw.hyperedges),RELATIONS,raw.hyperedges,msg)
        np.testing.assert_allclose(data['hyperedge'].x.numpy(),features,atol=1e-6,rtol=1e-6)
        np.testing.assert_array_equal(bundle['hyperedge_message_degree'],degrees)
    if level>=STEPS.index('pretrain'):
        checkpoint=torch.load(cfg['paths']['checkpoint'],map_location='cpu',weights_only=False)
        history=pd.read_csv(root/'artifacts/training_history.csv')
        check(len(history)>0 and np.isfinite(history.select_dtypes('number')).all().all(),'Non-finite pretraining history')
        check(checkpoint['seed']==cfg['seed'] and checkpoint['model_config']==cfg['model'] and checkpoint['relations']==RELATIONS,'Checkpoint configuration mismatch')
        chosen=history[history.epoch.eq(checkpoint['best_epoch'])]
        check(len(chosen)==1 and np.isclose(chosen.val_macro_auprc.iloc[0],checkpoint['best_val_auprc'],atol=1e-10),'Checkpoint validation record missing')
        check(history.val_macro_auprc.max()-checkpoint['best_val_auprc']<=1e-6+1e-10,'Checkpoint not chosen from validation history')
    if level>=STEPS.index('gate'):
        from rhbio.gate import build_gate_report
        audit_cfg=json.loads(json.dumps(cfg));audit_cfg['paths']['gate_report']=str(root/'checks/recomputed_gate.json')
        rebuilt=build_gate_report(audit_cfg);saved=read(root/'evaluation/gate_report.json')
        check(rebuilt==saved,'Gate does not match frozen metrics/thresholds')
        metrics=pd.read_csv(cfg['paths']['structure_metrics']);check(np.isfinite(metrics[['auprc','roc_auc']]).all().all(),'Non-finite graph structure metrics')
        result['scientific_gate_pass']=bool(saved['ready_for_patient_stage'])
        receipt=require_export_acceptance(root,c,cfg,technical=technical)
        result['strict_split_pass']=receipt['strict_split_pass']
        result['ready_for_export']=bool(c['profile']=='formal' and result['scientific_gate_pass'] and receipt['ready_for_export'])
        result['ready_for_bioco']=bool(c['profile']=='formal' and result['scientific_gate_pass'] and level>=STEPS.index('controls'))
        if not technical:check(result['ready_for_export'],'Graph acceptance failed: inspect graph_acceptance.json; smoke cannot be published')
    if level>=STEPS.index('export'):
        with np.load(cfg['paths']['embeddings'],allow_pickle=False) as z:
            check(np.isfinite(z['embeddings']).all() and z['embeddings'].shape==(len(raw.hyperedges),cfg['model']['output_dim']),'Export shape/values')
            np.testing.assert_array_equal(z['hyperedge_ids'].astype(str),bundle['hyperedge_ids'].astype(str))
            if replay:
                from rhbio.trainer import load_trained_model,compute_embeddings
                model,data,_,_=load_trained_model(bundle,cfg);actual=compute_embeddings(model,data)['hyperedge']
                np.testing.assert_allclose(z['embeddings'],actual,atol=2e-5,rtol=1e-4)
                result['checkpoint_export_replay']=True
    if level>=STEPS.index('controls'):
        expected={'svd.npz'}|{f'{kind}_{seed}.npz' for seed in cfg['baselines']['random_seeds'] for kind in ['permuted','random_matched']}
        check({p.name for p in (root/'controls').glob('*.npz')}==expected,'Missing or unexpected embedding controls')
        for file in (root/'controls').glob('*.npz'):
            with np.load(file,allow_pickle=False) as z:
                np.testing.assert_array_equal(z['hyperedge_ids'].astype(str),bundle['hyperedge_ids'].astype(str))
                check(z['embeddings'].shape==(len(raw.hyperedges),cfg['model']['output_dim']) and np.isfinite(z['embeddings']).all(),'Bad embedding control: '+file.name)
    write(root/'checks'/('technical_acceptance.json' if technical else 'acceptance.json'),result)
    print('PASS graph',through,'technical:',True,'ready_for_bioco:',result.get('ready_for_bioco',False),flush=True)
    return result
