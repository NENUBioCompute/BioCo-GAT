"""Isolated graph-stage actions. All writes stay in the new graph run."""
import numpy as np
from .common import RELATIONS,check,write

def execute(step,root,c,cfg):
    from rhbio.graph import load_graph_bundle
    if c.get('prepared_workspace') and step in ['knowledge','hypergraph']:
        import shutil
        from pathlib import Path
        source=Path(c['prepared_workspace'])/('knowledgebase' if step=='knowledge' else 'hypergraph')
        target=root/source.name;target.mkdir(parents=True,exist_ok=True)
        for p in source.iterdir():
            if p.is_file():shutil.copyfile(p,target/p.name)
        return list(target.glob('*'))
    if step=='knowledge':
        from .knowledge import build_knowledge
        build_knowledge(root,c['raw_inputs']);return list((root/'knowledgebase').glob('*'))
    if step=='hypergraph':
        from .knowledge import build_hypergraph
        build_hypergraph(root,cfg);return list((root/'hypergraph').glob('*'))
    if step=='prepare':
        from rhbio.adapt import prepare_real_data
        prepare_real_data(cfg);return list((root/'data').glob('*'))
    if step=='split':
        from rhbio.graph import prepare_graph_bundle
        from .verify import verify_splits
        bundle=prepare_graph_bundle(cfg);write(root/'artifacts/split_audit.json',verify_splits(bundle))
        return list((root/'artifacts').glob('*'))
    bundle=load_graph_bundle(cfg['paths']['graph_bundle'])
    if step=='pretrain':
        from .verify import accept
        checked=accept(root,c,cfg,through='split',technical=True)
        write(root/'checks/pretrain_acceptance.json',checked)
        from rhbio.trainer import train_model
        train_model(bundle,cfg);return [root/'artifacts/best_checkpoint.pt',root/'artifacts/training_history.csv',root/'checks/pretrain_acceptance.json']
    if step=='structure':
        from rhbio.evaluation import evaluate_structure
        evaluate_structure(bundle,cfg);return [root/'evaluation/structure_metrics.csv']
    if step in ['diagnostics','biology']:
        from rhbio.trainer import load_trained_model,compute_embeddings
        model,data,_,_=load_trained_model(bundle,cfg);embeddings=compute_embeddings(model,data)['hyperedge']
        if step=='diagnostics':
            from rhbio.diagnostics import embedding_diagnostics
            embedding_diagnostics(embeddings,bundle['hyperedge_message_degree'],bundle['hyperedges'].relation.to_numpy(str),cfg)
            return [root/'evaluation/embedding_diagnostics.json']
        from rhbio.biology import validate_biological_pairs
        validate_biological_pairs(embeddings,bundle,cfg);return [root/'evaluation/biology_validation.json']
    if step=='gate':
        from rhbio.gate import build_gate_report
        from .verify import accept_before_export
        result=build_gate_report(cfg);print('Scientific gate:',result['ready_for_patient_stage'],flush=True)
        accepted=accept_before_export(root,c,cfg)
        print('Strict graph acceptance:',accepted['technical_pass'],'ready for formal export:',accepted['ready_for_export'],flush=True)
        return [root/'evaluation/gate_report.json',root/'evaluation/graph_acceptance.json']
    if step=='export':
        from .verify import require_export_acceptance
        require_export_acceptance(root,c,cfg)
        from rhbio.export import export_hyperedge_embeddings
        paths=export_hyperedge_embeddings(bundle,cfg,allow_unverified=c['profile']=='smoke')
        write(root/'export_policy.json',dict(profile=c['profile'],debug_only=c['profile']=='smoke',unverified_export=c['profile']=='smoke'))
        return [*paths,root/'export_policy.json']
    if step=='controls':
        from rhbio.evaluation import fit_svd_embeddings
        out=root/'controls';out.mkdir(exist_ok=True)
        with np.load(cfg['paths']['embeddings'],allow_pickle=False) as z:ids=z['hyperedge_ids'];learned=z['embeddings'];relations=z['relations']
        _,svd=fit_svd_embeddings(bundle,cfg['baselines']['svd_dim']);width=learned.shape[1]
        svd=np.pad(svd[:,:width],((0,0),(0,max(0,width-svd.shape[1]))))
        np.savez_compressed(out/'svd.npz',hyperedge_ids=ids,embeddings=svd,relations=relations)
        for seed in cfg['baselines']['random_seeds']:
            rng=np.random.default_rng(seed);permuted=learned.copy()
            for relation in RELATIONS:
                take=np.flatnonzero(relations==relation);permuted[take]=learned[rng.permutation(take)]
            random=rng.normal(learned.mean(0),np.maximum(learned.std(0),1e-6),size=learned.shape).astype(np.float32)
            for name,value in [('permuted',permuted),('random_matched',random)]:np.savez_compressed(out/f'{name}_{seed}.npz',hyperedge_ids=ids,embeddings=value,relations=relations)
        return list(out.glob('*.npz'))
    raise ValueError(step)
