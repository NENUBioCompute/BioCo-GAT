import html
from .common import read,write

def build(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    out=root/'report';out.mkdir(exist_ok=True);figures=[]
    for source,title,x,y in [('artifacts/training_history.csv','Self-supervised validation','epoch','val_macro_auprc'),('evaluation/structure_metrics.csv','Held-out link AUPRC','method','auprc')]:
        if not (root/source).exists():continue
        data=pd.read_csv(root/source)
        if 'relation' in data:data=data[data.relation.eq('MACRO')]
        fig,ax=plt.subplots(figsize=(9,4))
        if x=='epoch':ax.plot(data[x],data[y]);ax.set_xlabel('Epoch')
        else:ax.bar(data[x],data[y]);ax.tick_params(axis='x',rotation=45)
        ax.set_title(title);ax.set_ylabel('AUPRC');fig.tight_layout();name='training' if x=='epoch' else 'structure'
        for suffix in ['png','svg']:fig.savefig(out/f'{name}.{suffix}',dpi=160,bbox_inches='tight')
        plt.close(fig);figures.append(name)
    c=read(root/'experiment.json');gate=read(root/'evaluation/gate_report.json') if (root/'evaluation/gate_report.json').exists() else {}
    completion=read(root/'completion.json') if (root/'completion.json').exists() else {}
    ready=bool(c['profile']=='formal' and completion.get('ready_for_bioco') and completion.get('independent_acceptance_pass'))
    rows=''.join('<tr>'+''.join('<td>'+html.escape(str(v.get(k,'')))+'</td>' for k in ['name','value','operator','threshold','passed'])+'</tr>' for v in gate.get('checks',[]))
    images=''.join(f'<h2>{name}</h2><a href="{name}.svg">SVG</a><img style="max-width:100%" src="{name}.png">' for name in figures)
    (out/'index.html').write_text(f'<!doctype html><meta charset="utf-8"><title>BioCo-GAT graph stage</title><h1>Graph construction and self-supervised pretraining</h1><p>Profile: {c["profile"]}; ready for BioCo-GAT: {ready}</p><p>Graph consistency checks are not independent biological replication. No patient diagnoses enter graph pretraining.</p><table border="1"><tr><th>Check</th><th>Value</th><th>Operator</th><th>Threshold</th><th>Passed</th></tr>{rows}</table>{images}',encoding='utf-8')

