"""Independent checks for BioCo-GAT main outputs."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'bioco_comparison/vendor'))
from utils import classification_metrics
from input_policy import check_cohorts, LABEL_COUNTS
SEEDS=[0,17,42,123,666]
METRICS=dict(ACC='accuracy',BAC='balanced_accuracy',SEN='sensitivity',SPE='specificity',MCC='mcc',F1_AD='f1_ad',AUC='roc_auc')
def require(condition,message):
    if not condition:raise ValueError(message)

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def metrics(pred,table,extra=()):
    keys=[*extra,'method','seed','phase','cohort']
    require(not table.duplicated([*keys,'policy']).any(),'Duplicate metric rows')
    require(not pred.duplicated([*extra,'method','seed','sample_key']).any(),'Duplicate patient predictions')
    require(np.isfinite(pred.probability_ad).all() and pred.probability_ad.between(0,1).all(),'Invalid probabilities')
    for group,g in pred.groupby(keys):
        selected=table
        for key,value in zip(keys,group):selected=selected[selected[key].eq(value)]
        require(set(selected.policy)=={'source_validation','fixed_05'} and len(selected)==2,'Missing threshold policies')
        require(g.source_threshold.nunique()==1,'Threshold changed within cohort')
        for policy,cut in [('source_validation',float(g.source_threshold.iloc[0])),('fixed_05',.5)]:
            expected=classification_metrics(g.label.to_numpy(),g.probability_ad.to_numpy(),cut)
            row=selected[selected.policy.eq(policy)].iloc[0]
            for name,key in METRICS.items():
                require(np.isclose(row[name],expected[key],rtol=1e-7,atol=1e-9,equal_nan=True),f'Metric mismatch: {group} {policy} {name}')

def main_model(a):
    run=Path(a.run);spec=read(run/'experiment.json')
    a.methods=['bioco_gat'];a.seeds=spec['settings']['seeds']
    inventory=pd.read_csv(run/'patient_inventory.csv')
    cohorts=check_cohorts(inventory,spec['input_manifest'])
    demo=spec['input_manifest'].get('demo_only',False)
    if demo or spec['input_manifest'].get('synthetic_fixture'):
        require(spec['settings'].get('profile')=='smoke','Demo/synthetic outputs cannot be accepted as formal')
    if demo:
        counts=spec['input_manifest']['cohort_counts']
        require(set(counts)==set(cohorts) and all(set(counts[co])=={'0','1'} for co in cohorts),'Invalid demo cohort declaration')
        expected_cohorts={(co,int(label)):int(n) for co in cohorts for label,n in counts[co].items()}
        require(all(n>0 for n in expected_cohorts.values()),'Empty demo diagnosis class')
    else:expected_cohorts={(co,label):n for co in cohorts for label,n in LABEL_COUNTS[co].items()}
    expected_n=sum(expected_cohorts.values())
    external_counts={co:sum(n for (name,label),n in expected_cohorts.items() if name==co) for co in cohorts if co!='GSE153712'}
    require(len(inventory)==expected_n and inventory.entity_id.is_unique and inventory.sample_key.is_unique,'Invalid patient inventory')
    require(set(spec['external'])==set(external_counts),'Declared external scope mismatch')
    require(inventory.groupby(['cohort','label']).size().to_dict()==expected_cohorts,'Cohort/label counts changed')
    require(set(a.seeds).issubset(spec['settings']['seeds']),'Seeds absent from experiment')
    for method in a.methods:
        for seed in a.seeds:
            origin=Path(spec['parent_run']) if spec.get('parent_run') and method not in spec['new_methods'] else run
            folder=origin/method/f'seed_{seed}';lock=read(folder/'selection_lock.json');done=read(folder/'evaluation_complete.json')
            require(lock['method']==method and lock['seed']==seed and not lock['external_used_for_selection'],'Invalid model lock')
            for file,key in [('model.joblib','model_sha256'),('metrics.csv','metrics_sha256'),('predictions.csv','predictions_sha256')]:
                require(sha(folder/file)==done[key],f'Artifact changed: {folder/file}')
            for file,value in lock['artifacts'].items():require(sha(folder/file)==value,f'Lock artifact changed: {file}')
            pred=pd.read_csv(folder/'predictions.csv');table=pd.read_csv(folder/'metrics.csv')
            require(len(pred)==expected_n and len(table)==2*(2+len(external_counts)),'Prediction/metric scope mismatch')
            require(pred.sample_key.is_unique and set(pred.sample_key)==set(inventory.sample_key),'Prediction patient coverage mismatch')
            require(set(pred.method)=={method} and set(pred.seed)=={seed},'Prediction method/seed mismatch')
            require(set(table.method)=={method} and set(table.seed)=={seed},'Metric method/seed mismatch')
            aligned=inventory.set_index('sample_key').loc[pred.sample_key]
            require(np.array_equal(aligned.label.to_numpy(),pred.label.to_numpy()),'Prediction labels differ from inventory')
            require(np.array_equal(aligned.cohort.to_numpy(),pred.cohort.to_numpy()),'Prediction cohorts differ from inventory')
            source_n=sum(n for (co,label),n in expected_cohorts.items() if co=='GSE153712')
            validation_n=int(np.ceil(.2*source_n))
            for phase,key,n in [('source_train','train_keys',source_n-validation_n),('source_validation','validation_keys',validation_n)]:
                selected=pred[pred.phase.eq(phase)]
                require(len(selected)==n and selected.cohort.eq('GSE153712').all() and set(selected.sample_key)==set(lock[key]),'Source split mismatch')
            require(set(lock['train_keys']).isdisjoint(lock['validation_keys']),'Train/validation overlap')
            external=pred[pred.phase.eq('external_test')]
            require(external.groupby('cohort').size().to_dict()==external_counts,'External coverage mismatch')
            metrics(pred,table)
            print('PASS',method,seed)
    print('PASS tasks:',len(a.methods)*len(a.seeds),'five_standard_seeds:',a.seeds==SEEDS,'scope_complete: True')

def interpretation(a):
    out=Path(a.output);audit=pd.read_csv(out/'tables/audit.csv')
    require(len(audit)==5 and set(audit.seed)==set(SEEDS),'Incomplete explanation seeds')
    for col,limit in [('prediction_max_error',2e-5),('forward_max_error',2e-5),('exact_decomposition_max_error',2e-5),('ig_completeness_max_error',.025)]:
        require(np.isfinite(audit[col]).all() and audit[col].lt(limit).all(),'Explanation mismatch: '+col)
    provenance=read(out/'provenance.json')
    metadata=pd.read_csv(out/'tables/patient_metadata.csv')
    cohorts=check_cohorts(metadata,provenance['data_manifest'])
    require(len(metadata)==sum(sum(LABEL_COUNTS[co].values()) for co in cohorts),'Explanation patient count')
    require((out/'report.html').is_file(),'Missing explanation report')
    for tier in ['region','gene','pathway','clinical']:require((out/f'ensemble_{tier}.npz').is_file(),'Missing attribution tier')
    print('PASS interpretation: checkpoint replay, forward equivalence, decomposition and IG completeness')

def kegg(a):
    out=Path(a.output);audit=read(out/'mapping_audit.json')
    require(audit['model_regions']==33502 and not audit['missing_regions'] and not audit['extra_regions'],'Annotation reconstruction failed')
    for file,value in read(out/'MANIFEST.json').items():require(sha(out/file)==value,'Changed KEGG output: '+file)
    primary=pd.read_csv(out/'tables/kegg_both_external_top500.csv')
    require(len(primary)==audit['n_tested_kegg_paths'] and primary.kegg_id.is_unique,'Pathway coverage mismatch')
    for col in ['permutation_q','ora_q']:require(primary[col].between(0,1).all(),'Invalid q values')
    require(primary.permutation_p.gt(0).all(),'Zero permutation p value')
    cpg=pd.read_csv(out/'tables/cpg_both_external_top500.csv')
    require(len(cpg)==500 and cpg.cpg.is_unique,'CpG candidate coverage')
    allresults=pd.read_csv(out/'tables/all_analyses_with_global_fdr_and_mc_precision.csv')
    methods=read(out/'methods.json')
    keys=methods.get('analysis_keys',['both_external_top500','both_external_top200','both_external_top1000','GSE144858_only_top500','ADNI_only_top500','source_validation_top500'])
    require(set(allresults.analysis_key)==set(keys) and len(allresults)==len(keys)*len(primary),'Missing sensitivity analyses')
    require(allresults.exploratory_all_analyses_q.between(0,1).all(),'Invalid global FDR')
    require((out/'report.html').is_file(),'Missing KEGG report')
    print('PASS KEGG: mapping, hashes, declared analyses and FDR; significant results are not required for acceptance')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['main','interpretation','kegg'])
    p.add_argument('--run',type=Path);p.add_argument('--output',type=Path)
    a=p.parse_args();{'main':main_model,'interpretation':interpretation,'kegg':kegg}[a.stage](a)
