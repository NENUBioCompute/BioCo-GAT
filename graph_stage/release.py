"""Publish a new immutable graph input release; never overwrite historical inputs."""
import json,shutil,re
from pathlib import Path
import numpy as np
import pandas as pd
from .common import ROOT,HERE,REVISION,check,read,write,sha,verify_hashes

def canonical_template(template=None):
    public=ROOT/'datasets/geo_public_prior_server_20261106_v1/bioco_portable'
    legacy_public=ROOT/'datasets/geo_public_v1/bioco_portable'
    full=ROOT/'datasets'/REVISION/'bioco_portable'
    path=Path(template).resolve() if template else (public if public.exists() else full).resolve()
    check(path in [public.resolve(),legacy_public.resolve(),full.resolve()],'Use a canonical input package under datasets/')
    return path

def verify_release(path):
    path=Path(path).resolve();check(path.is_relative_to((ROOT/'datasets/graph_releases').resolve()),'Graph release must live in datasets/graph_releases')
    m=read(path/'manifest.json');check(m['formal'] and m['ready_for_bioco'],'Unaccepted/smoke graph release')
    verify_hashes(m['files'],path)
    check(read(path/'receipt/acceptance.json')['ready_for_bioco'],'Missing scientific acceptance receipt')
    template=canonical_template(ROOT/m['canonical_template']) if m.get('canonical_template') else ROOT/'datasets'/REVISION/'bioco_portable'
    canonical=read(template/'manifest.json')
    pack=read(path/m['packages']['bioco_portable']/'manifest.json')
    revision=pack.get('data_revision') or pack.get('diagnosis_revision')
    check(revision in ['geo_public_v1',REVISION] and (m.get('data_revision') or m.get('diagnosis_revision'))==revision,'Graph input revision mismatch')
    for name in ['patients.csv','regions.npy','region_names.npy']:
        check(pack['files'][name]==canonical['files'][name],'Graph release regions differ from the common bioco_portable input: '+name)
    return m

def publish(name,root,c,cfg,template=None):
    from .verify import accept
    check(c['profile']=='formal','Smoke/debug graph embeddings cannot be published')
    check(cfg.get('_profile')=='formal' and not read(root/'export_policy.json')['debug_only'],'Debug exports cannot be promoted')
    check(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}',name) is not None,'Invalid release name')
    out=ROOT/'datasets/graph_releases'/name;check(not out.exists(),'Use a NEW graph release name')
    acceptance=accept(root,c,cfg,replay=True);check(acceptance['ready_for_bioco'],'Graph gate has not passed')
    with np.load(root/'data/cpg_features.npz',allow_pickle=False) as z:graph_cpgs=set(z['ids'].astype(str))
    required=set(pd.read_csv(ROOT/'datasets/graph_stage_inputs/cpg_universe.tsv',sep='\t').cpg_id.astype(str))
    check(required<=graph_cpgs,'Graph does not cover the current BioCo-GAT annotation universe')
    sys_path=ROOT/'bioco_comparison/vendor'
    import sys
    sys.path.insert(0,str(sys_path))
    from data_io import load_data
    from input_policy import check_cohorts,LABEL_COUNTS
    template=canonical_template(template)
    source_packs={}
    for kind in ['bioco_portable','bioco_matched']:
        frame,x,names,manifest=load_data(template)
        cohorts=check_cohorts(frame,manifest)
        expected={(co,label):n for co in cohorts for label,n in LABEL_COUNTS[co].items()}
        check(not manifest.get('synthetic_fixture') and x.shape==(sum(expected.values()),33502) and frame.groupby(['cohort','label']).size().to_dict()==expected,'Wrong canonical template')
        source_packs[kind]=(template,frame,manifest)
    out.mkdir(parents=True);receipt=out/'receipt';receipt.mkdir()
    for name2 in ['experiment.json','config.json','export_policy.json']:
        shutil.copyfile(root/name2,receipt/name2)
    for folder in ['evaluation','checks','source_snapshot']:
        shutil.copytree(root/folder,receipt/folder)
    shutil.copyfile(root/'checks/acceptance.json',receipt/'acceptance.json')
    shutil.copyfile(root/'artifacts/best_checkpoint.pt',receipt/'best_checkpoint.pt')
    shutil.copyfile(root/'artifacts/training_history.csv',receipt/'training_history.csv')
    replacement={
        'results/relational_multiscale_complete/graph/hyperedge_embeddings.npz':Path(cfg['paths']['embeddings']),
        'work/relational_multiscale_complete/knowledge_base/integrated_v1/gene_xref.tsv':root/'knowledgebase/gene_xref.tsv',
        'work/relational_multiscale_complete/knowledge_base/integrated_v1/edges_gene_pathway_leaf.tsv':root/'knowledgebase/edges_gene_pathway_leaf.tsv',
    }
    for kind,(template,frame,original) in source_packs.items():
        target=out/kind;target.mkdir()
        for rel in original['files']:
            src=replacement.get(rel,template/rel);dest=target/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dest)
        m=json.loads(json.dumps(original));m['files']={rel:sha(target/rel) for rel in original['files']}
        m.update(patients=len(frame),regions=33502,cohort_counts={str(co):{str(k):int(v) for k,v in g.label.value_counts().items()} for co,g in frame.groupby('cohort')},
            graph_release=dict(name=out.name,checkpoint_sha256=sha(receipt/'best_checkpoint.pt'),gate_passed=True,patient_labels_used_for_graph_training=False),
            inherited_matrix_manifest_sha256=sha(template/'manifest.json'),region_input_policy='general_comparison_bioco_portable')
        m['inherited_legacy_provenance']=m.pop('original_input_provenance',{})
        write(target/'manifest.json',m);load_data(target)
    manifest=dict(schema_version=1,name=out.name,formal=True,ready_for_bioco=True,
                  diagnosis_revision=original.get('diagnosis_revision'),data_revision=original.get('data_revision') or original.get('diagnosis_revision'),
                  canonical_template=template.relative_to(ROOT).as_posix(),
                  packages={k:k for k in source_packs},graph_training_run=str(root.relative_to(ROOT)),
                  old_patient_checkpoints_reused=False,old_graph_embeddings_reused=False,
                  files={p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob('*')) if p.is_file()})
    write(out/'manifest.json',manifest);verify_release(out)
    print('Published NEW immutable BioCo-GAT graph release:',out,flush=True)
