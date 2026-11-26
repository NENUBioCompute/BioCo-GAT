"""Data-derived interpretation report for the GEO-only experiment."""
from pathlib import Path
import html,json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def build(out,f,s,r,e,mats,acts):
    out=Path(out);figdir=out/'figures';figdir.mkdir(exist_ok=True);cards=[]
    for tier in ['region','gene','pathway','clinical']:
        table=s[s.tier.eq(tier)].nlargest(20,'importance').sort_values('importance')
        fig,ax=plt.subplots(figsize=(10,max(3,len(table)*.3)))
        ax.barh(table.name.astype(str),table.importance)
        ax.set_xlabel('Mean absolute contribution (GSE144858)');ax.set_title(tier.title());fig.tight_layout()
        for ext in ['png','svg']:fig.savefig(figdir/(tier+'.'+ext),bbox_inches='tight')
        plt.close(fig);cards.append('<h2>'+tier.title()+'</h2><img style="max-width:100%" src="figures/'+tier+'.png">')
    audit=pd.read_csv(out/'tables/audit.csv')
    findings=dict(cohorts=sorted(f.cohort.unique()),patients=len(f),prediction_max_error=float(audit.prediction_max_error.max()),
        ig_max_error=float(audit.ig_completeness_max_error.max()),external_replication_available=False)
    (out/'findings.json').write_text(json.dumps(findings,indent=2),encoding='utf-8')
    doc='<!doctype html><meta charset="utf-8"><title>BioCo-GAT interpretation</title><h1>BioCo-GAT: GEO interpretation</h1>'
    doc+='<p>Frozen-model contributions on GSE144858. Source validation is post-selection. A single external cohort does not establish cross-cohort replication. Contributions and latent activations do not establish biological activity or causality.</p>'
    doc+='<pre>'+html.escape(json.dumps(findings,indent=2))+'</pre>'+''.join(cards)
    doc+='<h2>Numerical replay audit</h2>'+audit.to_html(index=False)
    doc+='<p><a href="tables/node_rankings_by_cohort.csv">Node rankings by cohort</a> | <a href="tables/edge_rankings.csv">Edge sensitivity</a></p>'
    (out/'report.html').write_text(doc,encoding='utf-8')
