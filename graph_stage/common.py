import hashlib,json,re,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'src'))
RELATIONS=['gene_eqtm','gene_positional','pathway_eqtm','pathway_positional']
REVISION='adni_labels_20261102'
STEPS=['knowledge','hypergraph','prepare','split','pretrain','structure','diagnostics','biology','gate','export','controls']

def check(ok,message):
    if not ok:raise ValueError(message)
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def run_root(name):
    check(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}',name) is not None,'Invalid run ID')
    return ROOT/'results'/name/'00_graph'
def code_hashes():
    files=[p for p in HERE.rglob('*') if p.is_file() and p.suffix in ['.py','.yaml','.json','.txt'] and '__pycache__' not in p.parts]
    files += [p for p in (ROOT/'prepare_stage').rglob('*') if p.is_file() and p.suffix in ['.py','.json','.txt'] and '__pycache__' not in p.parts]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)}
def verify_hashes(files,root=ROOT):
    for name,value in files.items():check(sha(Path(root)/name)==value,'Changed frozen artifact: '+str(name))
def load_run(name):
    root=run_root(name);c=read(root/'experiment.json')
    check(c['code_sha256']==code_hashes(),'Graph-stage code changed: initialize a NEW graph run')
    verify_hashes(c['inputs_sha256'])
    check(c['config_sha256']==sha(root/'config.json'),'Graph configuration changed')
    config=read(root/'config.json');check(config['_profile']==c['profile'],'Graph profile metadata mismatch')
    return root,c,config
def verify_step(root,step):
    m=read(root/'state'/f'{step}.json');verify_hashes(m['files'],root)
    return m
def graph_cfg(root,c):
    cfg=json.loads(json.dumps(c));cfg['_project_root']=str(ROOT);cfg['_config_path']=str(root/'config.json')
    cfg['adapter']={'enabled':True,'source_hypergraph_dir':str(root/'hypergraph'),'knowledgebase_dir':str(root/'knowledgebase'),
                    'prior_feature_table':str(root/'knowledgebase/cpg_prior_features_global.tsv'),'feature_policy':'external_only','exclude_feature_prefixes':['miami_']}
    cfg['data']=dict(root=str(root/'data'),cpg_features='cpg_features.npz',hyperedges='hyperedges.tsv',incidence='incidence.tsv',hierarchy='hierarchy.tsv',
                     biological_pairs='biological_pairs.tsv',relations=RELATIONS,require_all_relations=True,strict_external_prior=True)
    cfg['paths']={k:str(root/v) for k,v in dict(artifact_dir='artifacts',output_dir='evaluation',graph_bundle='artifacts/graph_bundle.pt',checkpoint='artifacts/best_checkpoint.pt',
                  structure_metrics='evaluation/structure_metrics.csv',diagnostics='evaluation/embedding_diagnostics.json',biology_validation='evaluation/biology_validation.json',
                  gate_report='evaluation/gate_report.json',embeddings='export/hyperedge_embeddings.npz',embedding_mapping='export/hyperedge_mapping.tsv').items()}
    return cfg
