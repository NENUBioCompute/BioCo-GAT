"""Original Prepare/Core Graph CLI, dispatched to BioCo-GAT's audited runners."""
import argparse
import subprocess
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from graph_stage.common import ROOT, run_root, write, check, read
from prepare_stage.run import prepare, context, verify


def command(*args):
    subprocess.run([sys.executable,str(ROOT/'graph_stage/run.py'),*map(str,args)],cwd=ROOT,check=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--run-id')
    p.add_argument('--suite',choices=['prepare','core','accept'],default='core')
    p.add_argument('--pipeline-stage',choices=['graph'],default='graph')
    p.add_argument('--rebuild-workspace',action='store_true')
    p.add_argument('--through',default='controls',choices=['knowledge','hypergraph','prepare','split','pretrain','structure','diagnostics','biology','gate','export','controls'])
    p.add_argument('--technical',action='store_true');p.add_argument('--replay',action='store_true')
    p.add_argument('--profile',choices=['formal','smoke'],default='formal')
    a=p.parse_args();base,cfg=context(a.config,a.run_id);name=base.parent.name
    if a.suite=='prepare':
        prepare(a.config,'all',a.rebuild_workspace,name);return
    check(not a.rebuild_workspace,'Use --suite prepare to rebuild the workspace')
    if a.suite=='accept':
        args=['accept','--run-id',name,'--through',a.through]
        if a.technical:args.append('--technical')
        if a.replay:args.append('--replay')
        command(*args);return
    verify(base)
    graph=run_root(name)
    if graph.exists():check(read(graph/'experiment.json')['profile']==a.profile,'Graph profile is frozen: use the original profile or a NEW run ID')
    if not graph.exists():
        # Preserve the upstream numerical configuration; output paths are rebuilt
        # by graph_stage/run.py and no old trained artifacts are imported.
        graph_config={k:cfg[k] for k in ['seed','split','model','loss','training','baselines','diagnostics','biology','gates']}
        graph_config['knowledge']=cfg['workspace']['hypergraph']
        path=base/'graph_config.json';write(path,graph_config)
        command('init','--run-id',name,'--config',path,'--prepared-workspace',base,'--profile',a.profile,'--device',cfg['training'].get('device','auto'))
    command('run','--run-id',name,'--step','all')


if __name__=='__main__':main()
