"""Rebuild prior knowledge, pretrain, validate and publish BioCo-GAT graph inputs."""
import argparse,datetime,json,os,shutil,subprocess,sys
from pathlib import Path
if __package__ in [None,'']:sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from graph_stage.common import ROOT,HERE,STEPS,check,read,write,sha,run_root,code_hashes,load_run,graph_cfg,verify_hashes,verify_step

def initialize(a):
    import yaml
    root=run_root(a.run_id)
    prepared=getattr(a,'prepared_workspace',None)
    if prepared:
        check(prepared.resolve()==root.parent/'00_prepare','Prepared workspace must belong to this NEW run ID')
        check(not root.exists() and {p.name for p in root.parent.iterdir()}=={'00_prepare'},'Use a NEW graph run ID')
    else:check(not root.parent.exists(),'Use a NEW run ID; graph and downstream runs have separate IDs')
    config=yaml.safe_load(a.config.read_text(encoding='utf-8'));profile=a.profile
    check(config['knowledge']['pathway_scope']=='leaf','BioCo-GAT expects the leaf-pathway knowledge graph')
    for name in ['batch_size','num_neighbors','num_workers']:config['training'].pop(name,None)
    config.pop('inference',None);config['training']['device']=a.device
    config['_profile']=profile
    if profile=='smoke':
        config['training'].update(epochs=2,patience=2,mixed_precision=False,contrastive_max_edges=32,diversity_max_edges=32)
        config['diagnostics'].update(max_pair_samples=500,degree_regression_sample=100)
    import torch
    check(a.device!='cuda' or torch.cuda.is_available(),'CUDA unavailable')
    prepared=getattr(a,'prepared_workspace',None)
    if prepared:
        from prepare_stage.run import verify
        prepared=prepared.resolve();m=verify(prepared)
        check(not m.get('demo_only') or profile=='smoke','Demo Prepare outputs require a smoke graph run')
        check(config['knowledge']==read(prepared/'experiment.json')['config']['workspace']['hypergraph'],
              'Graph knowledge settings must match the accepted Prepare configuration')
        raw=prepared
        manifest={'files':{k:v for k,v in m['files'].items() if k.startswith(('knowledgebase/','hypergraph/'))}}
    elif profile=='formal':
        raw=a.inputs.resolve();check(raw.is_relative_to(ROOT),'Import raw priors into this project first')
        manifest=read(raw/'manifest.json');verify_hashes(manifest['files'],raw)
    else:
        raw=root/'synthetic_inputs'
    root.mkdir(parents=True);(root/'state').mkdir();(root/'logs').mkdir()
    if profile=='smoke' and not prepared:
        from graph_stage.knowledge import synthetic_inputs
        synthetic_inputs(raw)
        manifest={'files':{p.name:sha(p) for p in raw.iterdir() if p.is_file()}}
    cfg=graph_cfg(root,config);write(root/'config.json',cfg)
    experiment=dict(schema_version=1,profile=profile,diagnosis_revision_for_downstream='adni_labels_20261102',patient_labels_used=False,
        raw_inputs=str(raw),inputs_sha256={(raw/name).relative_to(ROOT).as_posix():value for name,value in manifest['files'].items()},
        code_sha256=code_hashes(),config_sha256=sha(root/'config.json'),created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        protocol='Full-graph relation-aware encoder; message/train/val/test positive AND negative pairs disjoint; validation-only epoch selection',
        limitations='Prior attributes include full-KB evidence/degree summaries; same-entity cross-relation biology pairs are structural consistency checks, not independent replication.')
    if prepared:experiment['prepared_workspace']=str(prepared)
    write(root/'experiment.json',experiment)
    for name in experiment['code_sha256']:
        target=root/'source_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    print('Initialized NEW',profile,'graph run:',root,flush=True)

def worker(a):
    import torch
    from threadpoolctl import threadpool_limits
    root,c,cfg=load_run(a.run_id);step=a.step;index=STEPS.index(step)
    for previous in STEPS[:index]:verify_step(root,previous)
    check(not (root/'state'/f'{step}.json').exists(),'Completed stage is immutable; use the run entry point')
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        from graph_stage.tasks import execute
        files=execute(step,root,c,cfg)
    write(root/'state'/f'{step}.json',dict(complete=True,files={Path(p).relative_to(root).as_posix():sha(p) for p in files},completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))

def run(a):
    root,c,cfg=load_run(a.run_id);steps=STEPS if a.step=='all' else [a.step]
    env=os.environ.copy();env.update(PYTHONUNBUFFERED='1',PYTHONUTF8='1',PYTHONIOENCODING='utf-8',HF_HUB_OFFLINE='1',TABPFN_DISABLE_TELEMETRY='1')
    for step in steps:
        marker=root/'state'/f'{step}.json'
        if marker.exists():verify_step(root,step);print('Verified completed graph step:',step,flush=True)
        else:
            command=[sys.executable,str(HERE/'run.py'),'_task','--run-id',a.run_id,'--step',step]
            print('RUN graph',step,flush=True)
            with (root/'logs'/f'{step}.log').open('a',encoding='utf-8') as log:
                log.write('\nCOMMAND '+json.dumps(command)+'\n');log.flush();r=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            if r.returncode:
                write(root/'completion.json',dict(complete=False,formal=c['profile']=='formal',ready_for_bioco=False,failed_step=step))
                print((root/'logs'/f'{step}.log').read_text(encoding='utf-8',errors='replace')[-10000:]);raise RuntimeError('Graph stage failed: '+step)
            print('PASS graph',step,flush=True)
        if step=='gate' and c['profile']=='formal' and not read(root/'evaluation/gate_report.json')['ready_for_patient_stage']:
            from graph_stage.report import build
            build(root);write(root/'completion.json',dict(complete=False,formal=True,ready_for_bioco=False,scientific_gate_pass=False))
            raise SystemExit('Scientific graph gate rejected this run. Review report/index.html; no embeddings published. Use a NEW run for changed settings.')
    all_done=all((root/'state'/f'{s}.json').exists() for s in STEPS)
    gate=read(root/'evaluation/gate_report.json').get('ready_for_patient_stage',False) if (root/'evaluation/gate_report.json').exists() else False
    accepted={}
    if all_done:
        from graph_stage.verify import accept
        try:accepted=accept(root,c,cfg,technical=c['profile']=='smoke',replay=True)
        except Exception:
            write(root/'completion.json',dict(complete=False,formal=c['profile']=='formal',ready_for_bioco=False,failed_step='final_acceptance'))
            raise
    write(root/'completion.json',dict(complete=all_done,formal=c['profile']=='formal',scientific_gate_pass=gate,ready_for_bioco=accepted.get('ready_for_bioco',False),independent_acceptance_pass=all_done))
    from graph_stage.report import build
    build(root)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('init');q.add_argument('--run-id',required=True);q.add_argument('--profile',choices=['formal','smoke'],default='formal')
    q.add_argument('--config',type=Path,default=HERE/'config/default.yaml');q.add_argument('--inputs',type=Path,default=ROOT/'datasets/graph_stage_inputs')
    q.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    q.add_argument('--prepared-workspace',type=Path,help='Accepted run-local Complete_1 Prepare output')
    for name in ['run','_task','accept','status','publish']:
        q=sub.add_parser(name);q.add_argument('--run-id',required=True)
        if name in ['run','_task']:q.add_argument('--step',choices=STEPS+(['all'] if name=='run' else []),default='all')
        if name=='accept':q.add_argument('--through',choices=STEPS,default='controls');q.add_argument('--technical',action='store_true');q.add_argument('--replay',action='store_true')
        if name=='publish':
            q.add_argument('--name',required=True);q.add_argument('--template',type=Path,help='Canonical GEO or authorized ADNI input package')
    a=p.parse_args()
    if a.command=='init':initialize(a);return
    if a.command=='_task':worker(a);return
    if a.command=='run':run(a);return
    root,c,cfg=load_run(a.run_id)
    if a.command=='accept':
        from graph_stage.verify import accept
        accept(root,c,cfg,a.through,a.technical,a.replay)
    elif a.command=='status':print(json.dumps(read(root/'completion.json') if (root/'completion.json').exists() else {'complete':False},indent=2))
    else:
        from graph_stage.release import publish
        publish(a.name,root,c,cfg,template=a.template)

if __name__=='__main__':main()
