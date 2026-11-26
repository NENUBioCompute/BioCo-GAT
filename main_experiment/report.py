"""Single-model report built from independently verified predictions."""
import json, html, subprocess, sys
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .bootstrap import ROOT

def build(run,seeds):
    run=Path(run)
    subprocess.run([sys.executable,str(ROOT/'server/accept_outputs.py'),'main','--run',str(run)],check=True)
    metrics=pd.concat([pd.read_csv(run/'bioco_gat'/f'seed_{s}'/'metrics.csv') for s in seeds],ignore_index=True)
    keys=['phase','cohort','policy'];cols=['ACC','BAC','SEN','SPE','MCC','F1_AD','AUC']
    summary=metrics.groupby(keys)[cols].agg(['mean','std','count'])
    summary.columns=['_'.join(c) for c in summary.columns];summary=summary.reset_index()
    folder=run/'report';folder.mkdir(exist_ok=True)
    metrics.to_csv(folder/'metrics_by_seed.csv',index=False);summary.to_csv(folder/'metrics_mean_std.csv',index=False)
    selected=summary[summary.policy.eq('source_validation')]
    fig,ax=plt.subplots(figsize=(9,4))
    labels=selected.phase+' / '+selected.cohort
    ax.bar(labels,selected.AUC_mean,yerr=selected.AUC_std.fillna(0),capsize=4)
    ax.axhline(.5,color='gray',linestyle='--');ax.set_ylim(0,1);ax.set_ylabel('AUC (mean ± sample SD)');ax.tick_params(axis='x',rotation=20)
    fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(folder/('auc.'+ext),bbox_inches='tight')
    plt.close(fig)
    experiment=json.loads((run/'experiment.json').read_text(encoding='utf-8'))
    profile=experiment['settings']['profile']
    body=f'<!doctype html><meta charset="utf-8"><title>BioCo-GAT main experiment</title><h1>BioCo-GAT main experiment</h1><p>Profile: {html.escape(profile)}. Seeds: {seeds}.</p>'
    external=html.escape(', '.join(experiment['external']))
    body+=f'<p>Source training/validation: GSE153712. Frozen external evaluation: {external}. Source validation selects the model and threshold. Sample SD across seeds is not a confidence interval. Smoke outputs are pipeline checks, not formal scientific results.</p>'
    body+='<img style="max-width:100%" src="auc.png">'+summary.to_html(index=False)
    body+='<p><a href="metrics_by_seed.csv">Per-seed metrics</a> | <a href="metrics_mean_std.csv">Summary CSV</a></p>'
    (folder/'index.html').write_text(body,encoding='utf-8')
