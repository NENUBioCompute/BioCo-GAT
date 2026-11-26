"""Frozen BioCo-GAT evaluation, complete metrics and both deployment thresholds."""
import argparse,json
from pathlib import Path
import joblib,numpy as np,pandas as pd,torch
from bioco_model import BioCoGAT,predict,MODEL_ID,DISPLAY_NAME,FULL_NAME
from data_io import load_data,plan
from utils import classification_metrics,digest_file,write_json


def restore(bundle,device):
    if bundle.get('method') not in [MODEL_ID,'c2n_gat'] or bundle.get('schema_version')!=1:raise ValueError('Not a BioCo-GAT-compatible checkpoint; use the migration tools for historical weights')
    clinical=bundle['clinical']['model']
    model=BioCoGAT(bundle['graph'],bundle['pre'].sign,clinical.coef_[0],clinical.intercept_[0],**bundle['config']).to(device)
    model.load_state_dict(bundle['state'],strict=True);return model


def run(a):
    out=Path(a.run);exp=json.loads((out/'experiment.json').read_text(encoding='utf-8'));f,x,names,manifest=load_data(a.data)
    if exp['method']!=MODEL_ID or exp['input_manifest']!=manifest:raise ValueError('Model/input mismatch')
    if not json.loads((out/'selection_complete.json').read_text(encoding='utf-8'))['complete']:raise ValueError('Selection incomplete')
    device=('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
    torch.set_num_threads(getattr(a,'cpu_threads',4));rows=[];audit=[];all_predictions=[]
    for seed in exp['settings']['seeds']:
        folder=out/f'seed_{seed}';lock=json.loads((folder/'selection_lock.json').read_text(encoding='utf-8'))
        if digest_file(folder/'model.joblib')!=lock['model_sha256'] or lock['external_used_for_selection']:raise ValueError('Checkpoint lock mismatch')
        bundle=joblib.load(folder/'model.joblib');np.testing.assert_array_equal(bundle['region_names'],names)
        tr,va,ext=plan(f,seed)
        if lock['train_keys']!=f.iloc[tr].sample_key.tolist() or lock['validation_keys']!=f.iloc[va].sample_key.tolist():raise ValueError('Changed split')
        model=restore(bundle,device);parts=[]
        for phase,ids in [('train',tr),('validation',va),('external_test',ext)]:
            c=bundle['clinical']['pre'].transform(f.iloc[ids]);xx=bundle['pre'].transform(x[ids],c)
            p,delta=predict(model,xx,c,device)
            one=f.iloc[ids][['sample_key','cohort','label']].copy()
            one['method']=MODEL_ID;one['probability']=p;one['delta']=delta;one['phase']=phase;one['seed']=seed;one['threshold']=bundle['threshold']
            parts.append(one)
            for cohort,g in one.groupby('cohort',sort=False):
                for policy,cut in [('source_validation',bundle['threshold']),('fixed_05',.5)]:
                    m=classification_metrics(g.label,g.probability,cut)
                    rows.append(dict(method=MODEL_ID,seed=seed,phase=phase,cohort=cohort,policy=policy,**m,
                                     near_collapse=int(min(m['sensitivity'],m['specificity'])<.1)))
            single,_=predict(model,xx[:1],c[:1],device)
            audit.append(dict(seed=seed,phase=phase,single_vs_batch_error=float(abs(single[0]-p[0]))))
        predictions=pd.concat(parts);predictions.to_csv(folder/'predictions.csv',index=False);all_predictions.append(predictions)
    report=out/'report';report.mkdir(exist_ok=True)
    pd.concat(all_predictions).to_csv(report/'patient_predictions.csv',index=False)
    d=pd.DataFrame(rows);d.to_csv(report/'metrics_by_seed.csv',index=False)
    metrics=['roc_auc','average_precision','balanced_accuracy','mcc','macro_f1','f1_ad','precision_ad','sensitivity','specificity','npv','accuracy','brier','log_loss','predicted_ad_rate','single_class','near_collapse']
    group=['method','phase','cohort','policy'];summary=d.groupby(group,sort=False)[metrics].agg(['mean','std'])
    summary.columns=['_'.join(c) for c in summary.columns];summary=summary.reset_index()
    flags=d.groupby(group)[['single_class','near_collapse']].sum().add_suffix('_seeds').reset_index()
    summary=summary.merge(flags,validate='one_to_one');summary.to_csv(report/'metrics_mean_std.csv',index=False)
    d.groupby(group)[metrics].count().to_csv(report/'metric_valid_seed_counts.csv')
    pd.DataFrame(audit).to_csv(report/'inference_audit.csv',index=False)
    payload=dict(summary=summary.replace({np.nan:None}).to_dict('records'),details=d.replace({np.nan:None}).to_dict('records'),
                 seeds=exp['settings']['seeds'],origin=exp['origin'],method=MODEL_ID)
    (report/'report.html').write_text(HTML.replace('__DATA__',json.dumps(payload,ensure_ascii=False,allow_nan=False)),encoding='utf-8')
    write_json(report/'complete.json',dict(complete=True,method=MODEL_ID,display_name=DISPLAY_NAME,full_name=FULL_NAME,
        origin=exp['origin'],seeds=exp['settings']['seeds'],n_predictions=sum(len(g) for g in all_predictions),
        max_batch_error=max(v['single_vs_batch_error'] for v in audit)))
    print('Report: '+str((report/'report.html').resolve()),flush=True)


HTML='''<!doctype html><meta charset="utf-8"><title>BioCo-GAT evaluation</title>
<style>body{font:15px system-ui;background:#f5f8fa;color:#203a4c;margin:28px}.card{background:white;padding:20px;margin:16px 0;border-radius:12px;overflow:auto}table{border-collapse:collapse;white-space:nowrap;width:100%}td,th{padding:10px;text-align:right;border-bottom:1px solid #dae4eb}td:first-child,th:first-child{text-align:left}select{font:inherit;padding:7px;margin:5px}.bad{color:#b13535;font-weight:bold}.note{line-height:1.7;color:#536d7e}</style>
<h1>BioCo-GAT</h1><p>Biologically Informed Context-conditioned Graph Attention Network</p>
<p class="note">当前研究主模型；对应历史名称Calibration + noise / calibrated_noise_gat。包含临床校准、软约束修正和噪声一致性训练，输入沿用原CAG区域甲基化与临床特征。</p>
<div class="card">阈值 <select id="policy"><option value="source_validation">来源验证选定</option><option value="fixed_05">固定0.5</option></select><div id="summary"></div></div>
<div class="card">阶段 <select id="phase"><option value="external_test">外部测试</option><option value="validation">来源验证</option><option value="train">来源训练</option></select> 队列 <select id="cohort"><option>GSE144858</option><option>ADNI</option><option>GSE153712</option></select><div id="details"></div></div>
<div class="card note" id="provenance"></div>
<script>const D=__DATA__;const $=id=>document.getElementById(id);const fmt=v=>v===null?'NA':Number(v).toFixed(3);const ms=(r,k)=>fmt(r[k+'_mean'])+' ± '+fmt(r[k+'_std']);
const table=(head,rows)=>'<table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+rows.join('')+'</table>';
function render(){const policy=$('policy').value;const rows=D.summary.filter(r=>r.policy===policy);
$('summary').innerHTML=table(['阶段','队列','AUC','BAC','敏感度','特异度','MCC','宏F1','AP','Brier↓','预测AD比例','单类 / 近坍塌'],rows.map(r=>'<tr><td>'+r.phase+'</td><td>'+r.cohort+'</td>'+['roc_auc','balanced_accuracy','sensitivity','specificity','mcc','macro_f1','average_precision','brier','predicted_ad_rate'].map(k=>'<td>'+ms(r,k)+'</td>').join('')+'<td class="'+(r.near_collapse_seeds?'bad':'')+'">'+r.single_class_seeds+' / '+r.near_collapse_seeds+'</td></tr>'));
const detail=D.details.filter(r=>r.policy===policy&&r.phase===$('phase').value&&r.cohort===$('cohort').value);
$('details').innerHTML=detail.length?table(['种子','AUC','BAC','敏感度','特异度','阈值','TN','FP','FN','TP'],detail.map(r=>'<tr><td>'+r.seed+'</td>'+['roc_auc','balanced_accuracy','sensitivity','specificity','threshold'].map(k=>'<td>'+fmt(r[k])+'</td>').join('')+['tn','fp','fn','tp'].map(k=>'<td>'+r[k]+'</td>').join('')+'</tr>')):'来源训练/验证请选择GSE153712；外部测试请选择GSE144858或ADNI。';
$('provenance').textContent='运行来源：'+D.origin+'；随机种子：'+D.seeds.join(', ')+'。所有样本、单类和近坍塌结果均保留。主模型身份来自研究选择，不表示已证明性能优于基线。真实年龄优先，仅缺失时采用既有预测年龄；所有来源选择先锁定再外测。历史外部队列开发使用已披露。';}
$('policy').onchange=render;$('cohort').onchange=render;$('phase').onchange=()=>{if($('phase').value==='external_test'){if($('cohort').value==='GSE153712')$('cohort').value='GSE144858'}else $('cohort').value='GSE153712';render()};render();</script>'''


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--run',required=True)
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');p.add_argument('--cpu-threads',type=int,default=4);run(p.parse_args())
