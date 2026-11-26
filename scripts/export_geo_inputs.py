"""Create a NEW GEO-only package by selecting canonical input rows exactly."""
import argparse, hashlib, json, shutil, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'bioco_comparison/vendor'))
from data_io import load_data
from input_policy import PUBLIC_REVISION, LABEL_COUNTS

STRUCTURE=[
 'region_names.npy',
 'work/relational_multiscale_complete/knowledge_base/integrated_v1/gene_xref.tsv',
 'work/relational_multiscale_complete/knowledge_base/integrated_v1/edges_gene_pathway_leaf.tsv',
 'results/relational_multiscale_complete/graph/hyperedge_embeddings.npz',
]
PATIENT_COLUMNS=['sample_id','participant_id','cohort','diagnosis','sex','age_observed','age','age_source',
 'B','NK','CD4T','CD8T','Mono','Neutro','label','sample_key','entity_id']
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def export(source,output):
    source=Path(source).resolve();output=Path(output).resolve()
    if output.exists():raise FileExistsError('Use a NEW output directory; existing packages are immutable')
    frame,x,names,original=load_data(source)
    selected=np.flatnonzero(frame.cohort.isin(['GSE153712','GSE144858']))
    public=frame.iloc[selected][PATIENT_COLUMNS].copy().reset_index(drop=True)
    public.insert(0,'matrix_index',np.arange(len(public)))
    counts={co:{str(k):int(v) for k,v in g.label.value_counts().sort_index().items()} for co,g in public.groupby('cohort')}
    expected={co:{str(k):v for k,v in LABEL_COUNTS[co].items()} for co in ['GSE153712','GSE144858']}
    if not original.get('synthetic_fixture') and counts!=expected:raise ValueError('Unexpected GEO cohort/label counts')
    output.mkdir(parents=True)
    public.to_csv(output/'patients.csv',index=False)
    np.save(output/'regions.npy',np.asarray(x[selected]),allow_pickle=False)
    for rel in STRUCTURE:
        dest=output/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source/rel,dest)
    manifest=dict(schema_version=1,data_revision=PUBLIC_REVISION,input_scope='geo_public',
        patients=len(public),regions=len(names),cohort_counts=counts,
        region_input_policy='canonical_bioco_portable_geo_rows',
        provenance=dict(operation='Exact GEO row subset; shared region order and graph inputs unchanged; no refitting',
            source_manifest_sha256=sha(source/'manifest.json'),source_patients_sha256=sha(source/'patients.csv'),
            source_regions_sha256=sha(source/'regions.npy'),
            inherited_prior_note='Upstream graph priors and preprocessing retained; no new independence or graph acceptance claim.'),
        files={p.relative_to(output).as_posix():sha(p) for p in sorted(output.rglob('*')) if p.is_file()})
    prior=original.get('graph_release') or original.get('inherited_graph_prior') or {}
    if prior.get('name'):
        manifest['inherited_graph_prior']=dict(name=prior['name'],
            checkpoint_sha256=prior.get('checkpoint_sha256'),
            embedding_sha256=manifest['files']['results/relational_multiscale_complete/graph/hyperedge_embeddings.npz'],
            note='Exact frozen graph inputs inherited from the source package; no new graph training or acceptance.')
    if original.get('synthetic_fixture'):manifest.update(synthetic_fixture=True,warning='SYNTHETIC SMOKE ONLY; no real patients')
    (output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    f,y,new_names,m=load_data(output)
    np.testing.assert_array_equal(y,x[selected]);np.testing.assert_array_equal(new_names,names)
    if set(f.cohort)!={'GSE153712','GSE144858'}:raise ValueError('Invalid public scope')
    print('Exported GEO-only input:',output,'patients:',len(f),'regions:',len(names))
    return manifest

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();export(a.source,a.output)
