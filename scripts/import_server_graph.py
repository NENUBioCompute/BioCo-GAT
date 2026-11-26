"""Archive and independently audit a user-supplied server graph, without fitting."""
import argparse
import datetime
import itertools
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from graph_stage.common import ROOT, RELATIONS, check, read, write, sha, run_root, graph_cfg, code_hashes


def split_audit(bundle):
    """Count duplicates explicitly; never deduplicate a trained run after the fact."""
    import numpy as np
    from graph_stage.verify import verify_splits
    result={'strict_pass':True,'relations':{}}
    try:verify_splits(bundle)
    except ValueError as exc:result.update(strict_pass=False,strict_error=str(exc))
    for relation in RELATIONS:
        negatives={};rows={}
        for name,p in bundle['pair_sets'][relation].items():
            pairs=p.edge_index.T
            all_pairs=set(map(tuple,pairs.tolist()))
            neg=pairs[p.labels==0];negset=set(map(tuple,neg.tolist()))
            negatives[name]=negset
            rows[name]={'labeled_pairs':len(pairs),'duplicate_labeled_pairs':len(pairs)-len(all_pairs),
                        'negative_pairs':len(neg),'duplicate_negative_pairs':len(neg)-len(negset)}
        result['relations'][relation]={'splits':rows,'cross_split_negative_overlaps':{
            a+'/'+b:len(negatives[a]&negatives[b]) for a,b in itertools.combinations(['train','val','test'],2)}}
    return result


def copy_file(source,dest,manifest):
    digest=sha(source);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)
    check(sha(dest)==digest,'Copy mismatch: '+str(source))
    manifest[str(source.resolve())]={'target':dest.relative_to(ROOT).as_posix(),'sha256':digest}


def main():
    import numpy as np
    import pandas as pd
    import torch
    import yaml
    from threadpoolctl import threadpool_limits
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-results',type=Path,required=True)
    p.add_argument('--source-work',type=Path,required=True)
    p.add_argument('--config',type=Path,default=ROOT/'config/pipeline.yaml')
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--run-id',required=True);a=p.parse_args()
    src=a.source_results.resolve();work=a.source_work.resolve();root=run_root(a.run_id)
    check(not root.parent.exists(),'Use a NEW import run ID')
    required=[src/'graph/gate_report.json',src/'graph/hyperedge_embeddings.npz',
              work/'artifacts/best_checkpoint.pt',work/'artifacts/graph_bundle.pt',work/'artifacts/training_history.csv']
    for path in required:check(path.is_file(),'Missing server output: '+str(path))
    root.mkdir(parents=True);manifest={}
    for folder,dest in [('data','data'),('artifacts','artifacts'),('hypergraph_v1','hypergraph'),('knowledge_base/integrated_v1','knowledgebase')]:
        for source in sorted((work/folder).rglob('*')):
            if source.is_file():copy_file(source,root/dest/source.relative_to(work/folder),manifest)
    for source in sorted((src/'graph').glob('*')):
        if source.is_file():
            folder='export' if source.name in ['hyperedge_embeddings.npz','hyperedge_mapping.tsv'] else 'evaluation'
            copy_file(source,root/folder/source.name,manifest)
    for source in sorted((src/'graph/embedding_controls').glob('*')):
        if source.is_file():copy_file(source,root/'controls'/source.name,manifest)
    if (src/'workspace_validation.json').exists():copy_file(src/'workspace_validation.json',root/'source_workspace_validation.json',manifest)
    config=yaml.safe_load(a.config.read_text(encoding='utf-8'))
    device=('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
    cfg=graph_cfg(root,config);cfg['_profile']='external_server';cfg['training']['device']=device
    cfg['knowledge']=config['workspace']['hypergraph']
    write(root/'config.json',cfg)
    own_sources=code_hashes();own_sources[Path(__file__).relative_to(ROOT).as_posix()]=sha(Path(__file__))
    for name in own_sources:
        dest=root/'source_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
    write(root/'experiment.json',{'schema_version':1,'profile':'external_server','source_results':str(src),'source_work':str(work),
        'source_claim':'User states this graph was just trained and validated on the server.',
        'imported_existing_graph_checkpoint':True,'graph_retrained_locally':False,'patient_labels_used':False,
        'diagnosis_revision_for_downstream':'adni_labels_20261102','code_sha256':own_sources,
        'config_origin':'Local Complete_1 compatibility YAML; original server runtime configuration not independently supplied.',
        'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
    write(root/'import_manifest.json',manifest)
    print('Copied server artifacts with SHA256 verification:',root,flush=True)
    checks=root/'checks';checks.mkdir()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        from rhbio.trainer import load_trained_model,compute_embeddings,evaluate_model
        from rhbio.gate import build_gate_report
        bundle=torch.load(root/'artifacts/graph_bundle.pt',map_location='cpu',weights_only=False)
        checkpoint=torch.load(root/'artifacts/best_checkpoint.pt',map_location='cpu',weights_only=False)
        check(bundle['relations']==RELATIONS and checkpoint['relations']==RELATIONS,'Relation mismatch')
        check(checkpoint['model_config']==cfg['model'] and checkpoint['seed']==cfg['seed']==bundle['config_seed'],'Model/seed mismatch')
        check(checkpoint.get('encoder_plugin',{'name':'relational_hypergraph','params':{}})=={'name':'relational_hypergraph','params':{}},'Unsupported server encoder plugin')
        check(not any(str(v).startswith('miami_') for v in bundle['feature_names']),'Target-derived model features')
        history=pd.read_csv(root/'artifacts/training_history.csv');chosen=history[history.epoch.eq(checkpoint['best_epoch'])]
        check(len(chosen)==1 and np.isclose(chosen.val_macro_auprc.iloc[0],checkpoint['best_val_auprc']),'Checkpoint/history mismatch')
        check(np.isclose(history.val_macro_auprc.max(),checkpoint['best_val_auprc'],atol=1e-6),'Checkpoint not validation-best')
        audit=split_audit(bundle);write(checks/'split_audit.json',audit)
        print('Strict split acceptance:',audit['strict_pass'],flush=True)
        model,data,device,_=load_trained_model(bundle,cfg,device=device)
        actual=compute_embeddings(model,data)['hyperedge']
        with np.load(root/'export/hyperedge_embeddings.npz',allow_pickle=False) as z:
            check(np.isfinite(z['embeddings']).all(),'Nonfinite export')
            np.testing.assert_array_equal(z['hyperedge_ids'],bundle['hyperedge_ids'])
            np.testing.assert_array_equal(z['relations'],bundle['hyperedges'].relation.astype(str).to_numpy())
            np.testing.assert_allclose(z['embeddings'],actual,atol=2e-5,rtol=1e-4)
            check(int(z['best_epoch'][0])==checkpoint['best_epoch'],'Export/checkpoint epoch mismatch')
            max_error=float(np.max(np.abs(z['embeddings']-actual)))
        print('Checkpoint/export replay passed; max absolute error:',max_error,flush=True)
        metrics=evaluate_model(model,data,bundle,'test',device,cfg)
        saved=pd.read_csv(root/'evaluation/structure_metrics.csv')
        for relation,values in metrics['per_relation'].items():
            row=saved[saved.method.eq('gnn') & saved.relation.eq(relation)].iloc[0]
            for key in ['auprc','roc_auc']:check(np.isclose(values[key],row[key],atol=2e-5,rtol=1e-4),'Replayed GNN metrics mismatch: '+relation+'/'+key)
        audit_cfg=json.loads(json.dumps(cfg));audit_cfg['paths']['gate_report']=str(checks/'recomputed_gate.json')
        gate=build_gate_report(audit_cfg)
        check(gate==read(root/'evaluation/gate_report.json'),'Scientific gate record mismatch')
        for path in (root/'controls').glob('*.npz'):
            with np.load(path,allow_pickle=False) as z:
                np.testing.assert_array_equal(z['hyperedge_ids'],bundle['hyperedge_ids'])
                check(z['embeddings'].shape==actual.shape and np.isfinite(z['embeddings']).all(),'Invalid control: '+path.name)
        report={'source_server_gate_passed':gate['ready_for_patient_stage'],'checkpoint_export_replay':True,
                'export_max_absolute_error':max_error,'gnn_test_metric_replay':True,'replayed_test_metrics':metrics,
                'strict_split_pass':audit['strict_pass'],'ready_for_bioco':bool(audit['strict_pass'] and gate['ready_for_patient_stage']),
                'replay_device':device,
                'best_epoch':checkpoint['best_epoch'],'training_epochs':int(history.epoch.max()),
                'n_cpg':len(bundle['cpg_ids']),'n_hyperedges':len(bundle['hyperedge_ids']),
                'graph_retrained_locally':False,'formal_release_published':False}
        write(checks/'import_acceptance.json',report)
        write(root/'completion.json',{'import_complete':True,**report})
        write(root/'export_policy.json',{'origin':'external_server','debug_only':False,
             'formal_release_eligible':report['ready_for_bioco'],'strict_split_pass':audit['strict_pass']})
    for source,record in manifest.items():check(sha(Path(source))==record['sha256'],'Original source changed during import: '+source)
    write(root/'local_files_sha256.json',{p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob('*')) if p.is_file()})
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
