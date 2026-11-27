"""BioCo-GAT main experiment: initialize, check, train, evaluate and accept."""
import argparse, datetime, hashlib, json, os, re, shutil, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from main_experiment import engine
from graph_stage.release import verify_release
REVISION='adni_labels_20261102'

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,ensure_ascii=False),encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def check(ok,msg):
    if not ok:raise ValueError(msg)
def run_root(name):
    check(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}',name) is not None,'Invalid run ID')
    path=(ROOT/'results'/name).resolve();check(path.is_relative_to((ROOT/'results').resolve()),'Run escapes results');return path
def sources():
    files=[]
    for directory in ['server','main_experiment','bioco_comparison/vendor','prepare_stage','graph_stage','bioco_interpretation','scripts','config']:
        files += [p for p in (ROOT/directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in ['.py','.json','.yaml','.txt'] and 'cache' not in p.parts]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)}
def input_hashes(data):
    manifest=read(data/'manifest.json')
    return {'manifest.json':sha(data/'manifest.json'),**{rel:sha(data/rel) for rel in manifest['files']}}
def initialize(a):
    root=run_root(a.run_id);check(not root.exists(),'Use a NEW run ID')
    default='datasets/geo_class_balanced_demo_v1/bioco_portable' if a.profile=='smoke' else 'datasets/geo_public_prior_server_20261106_v1/bioco_portable'
    data=(a.data or ROOT/default).resolve()
    release=None
    if a.graph_release:
        check(a.data is None,'Use --data or --graph-release, not both')
        release=a.graph_release.resolve();m=verify_release(release);data=release/m['packages']['bioco_portable']
    check((data/'manifest.json').is_file(),'Prepared inputs missing at '+str(data)+'. Use the bundled GEO package or --data for a locally authorized package; see README.')
    frame,_,_,manifest=engine.load_data(data)
    check(not (manifest.get('synthetic_fixture') or manifest.get('demo_only')) or a.profile=='smoke','Synthetic fixtures and demo datasets require --profile smoke')
    config=vars(engine.parser().parse_args(['train','--data',str(data),'--output',str(root/'01_main')]))
    config.update(seeds=a.seeds,device=a.device,profile=a.profile)
    if a.profile=='smoke':config.update(features=16,epochs=1,views=['raw'])
    if a.features is not None:config['features']=a.features
    if a.epochs is not None:config['epochs']=a.epochs
    check(config['features']>0 and config['epochs']>=0 and a.seeds and len(set(a.seeds))==len(a.seeds),'Invalid numerical settings')
    config.pop('command');config.pop('resume')
    record=dict(schema_version=1,workflow='bioco_gat_main_only',run_id=a.run_id,formal=a.profile=='formal',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),settings=config,
        data=str(data),cohorts=list(frame.cohort.unique()),graph_prior=manifest.get('inherited_graph_prior') or manifest.get('graph_release'),
        input_sha256=input_hashes(data),code_sha256=sources(),
        graph_release=str(release) if release else None,graph_release_sha256=sha(release/'manifest.json') if release else None)
    root.mkdir(parents=True);write(root/'run.json',record)
    for name in record['code_sha256']:
        dest=root/'source_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
    print('Initialized NEW',a.profile,'main experiment:',root)
def load(name):
    root=run_root(name);c=read(root/'run.json')
    check(c['workflow']=='bioco_gat_main_only','This entrypoint supports new main-only runs')
    check(c['code_sha256']==sources(),'Code changed: use a NEW run ID')
    check(c['input_sha256']==input_hashes(Path(c['data'])),'Frozen inputs changed: use a NEW run ID')
    if c['graph_release']:
        verify_release(c['graph_release']);check(sha(Path(c['graph_release'])/'manifest.json')==c['graph_release_sha256'],'Graph release changed')
    return root,c
def call(root,label,*cmd,env=None):
    folder=root/'logs';folder.mkdir(exist_ok=True)
    merged=os.environ.copy();merged.update(PYTHONUNBUFFERED='1',PYTHONUTF8='1',PYTHONIOENCODING='utf-8')
    if env:merged.update({k:str(v) for k,v in env.items()})
    command=[str(v) for v in cmd]
    with (folder/(label+'.log')).open('a',encoding='utf-8') as log:
        log.write('\nCOMMAND '+json.dumps(command)+'\n');log.flush()
        result=subprocess.run(command,cwd=ROOT,env=merged,stdout=log,stderr=subprocess.STDOUT)
    check(result.returncode==0,'Failed '+label+'; see '+str(folder/(label+'.log')))
    print('PASS',label,flush=True)
def model_command(c,command):
    args=[sys.executable,'-m','main_experiment.engine',command]
    for key,value in c['settings'].items():
        args.append('--'+key.replace('_','-'));args.extend(value if isinstance(value,list) else [value])
    if command=='train' and (Path(c['settings']['output'])/'experiment.json').exists():args.append('--resume')
    return args
def accept(root,c):
    write(root/'completion.json',dict(complete=False,formal=c['formal'],run_id=c['run_id'],independent_acceptance=False))
    call(root,'accept_main',sys.executable,ROOT/'server/accept_outputs.py','main','--run',root/'01_main')
    write(root/'completion.json',dict(complete=True,formal=c['formal'],profile=c['settings']['profile'],workflow='bioco_gat_main_only',run_id=c['run_id'],independent_acceptance=True))
def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('init');q.add_argument('--run-id',required=True);q.add_argument('--data',type=Path);q.add_argument('--graph-release',type=Path)
    q.add_argument('--profile',choices=['formal','smoke'],default='formal');q.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    q.add_argument('--seeds',nargs='+',type=int,default=[0,17,42,123,666]);q.add_argument('--features',type=int);q.add_argument('--epochs',type=int)
    for command in ['preflight','run','accept','status','test']:
        q=sub.add_parser(command);q.add_argument('--run-id',required=True)
        if command=='run':q.add_argument('--stage',choices=['main','train','evaluate','report','interpretation','enrichment'],default='main')
    a=p.parse_args()
    if a.command=='init':initialize(a);return
    root,c=load(a.run_id)
    if a.command=='status':print(json.dumps(read(root/'completion.json') if (root/'completion.json').exists() else {'complete':False},indent=2));return
    if a.command=='preflight':call(root,'preflight',*model_command(c,'check'));return
    if a.command=='test':
        call(root,'unit_tests',sys.executable,'-m','pytest','-q','-p','no:cacheprovider',ROOT/'main_experiment/tests',ROOT/'bioco_comparison/vendor/test_bioco.py');return
    if a.command=='accept':accept(root,c);return
    if a.stage in ['interpretation','enrichment']:
        check(not read(Path(c['data'])/'manifest.json').get('demo_only'),'Interpretation/enrichment require the full regional input package')
    if a.stage in ['main','train','evaluate','report']:
        write(root/'completion.json',dict(complete=False,formal=c['formal'],run_id=c['run_id'],independent_acceptance=False))
        for stage in ['train','evaluate','report'] if a.stage=='main' else [a.stage]:call(root,stage,*model_command(c,stage))
        if a.stage=='main':accept(root,c)
    elif a.stage=='interpretation':
        check(c['settings']['seeds']==[0,17,42,123,666],'Interpretation requires the five standard seeds')
        call(root,'interpretation',sys.executable,ROOT/'bioco_interpretation/run.py','--data',c['data'],'--run',root/'01_main','--output',root/'02_interpretation','--device',c['settings']['device'],'--steps',64)
        call(root,'accept_interpretation',sys.executable,ROOT/'server/accept_outputs.py','interpretation','--output',root/'02_interpretation')
    elif a.stage=='enrichment':
        env=dict(BIOCO_DATA=c['data'],BIOCO_RUN=root/'01_main',BIOCO_INTERPRETATION=root/'02_interpretation',BIOCO_CPG_ANNOTATION=ROOT/'server/resources/nodes_cpg.tsv',BIOCO_KEGG_OUTPUT=root/'03_enrichment',BIOCO_KEGG_PERMUTATIONS=20 if c['settings']['profile']=='smoke' else 10000)
        call(root,'enrichment',sys.executable,ROOT/'bioco_interpretation/kegg_analysis.py',env=env)
        call(root,'accept_enrichment',sys.executable,ROOT/'server/accept_outputs.py','kegg','--output',root/'03_enrichment')
if __name__=='__main__':main()
