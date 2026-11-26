import json,hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import (accuracy_score,average_precision_score,balanced_accuracy_score,brier_score_loss,confusion_matrix,f1_score,log_loss,matthews_corrcoef,roc_auc_score)

def write_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    def default(x):
        if isinstance(x,np.ndarray): return x.tolist()
        if isinstance(x,np.generic): return x.item()
        return str(x)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=default),encoding='utf-8'); tmp.replace(path)


def digest_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def classification_metrics(y, probability, threshold=.5):
    """AD=1. Undefined precision/NPV are NaN, not fabricated performance.

    F1 uses zero_division=0; MCC=0 for a single predicted class. The explicit
    collapse flag prevents accuracy, AD F1 or ROC ranking hiding this failure.
    """
    y = np.asarray(y)
    p = np.asarray(probability, dtype=float)
    t = np.asarray(threshold, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or not len(y):
        raise ValueError('Expected nonempty 1D labels and probabilities')
    if not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2:
        raise ValueError('Every evaluation must contain both CN and AD')
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Invalid probabilities')
    if t.ndim > 1 or (t.ndim and t.shape != p.shape) or not np.isfinite(t).all() or ((t < 0) | (t > 1)).any():
        raise ValueError('Invalid threshold')
    y = y.astype(int)
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    single = int(len(np.unique(pred)) == 1)
    return dict(n=len(y), n_cn=tn+fp, n_ad=tp+fn, tn=tn, fp=fp, fn=fn, tp=tp,
        predicted_cn=tn+fn, predicted_ad=tp+fp,
        roc_auc=float(roc_auc_score(y, p)), average_precision=float(average_precision_score(y, p)),
        balanced_accuracy=float(balanced_accuracy_score(y, pred)),
        mcc=0. if single else float(matthews_corrcoef(y, pred)),
        macro_f1=float(f1_score(y, pred, labels=[0, 1], average='macro', zero_division=0)),
        f1_ad=float(f1_score(y, pred, zero_division=0)),
        precision_ad=float(tp/(tp+fp)) if tp+fp else np.nan,
        sensitivity=float(tp/(tp+fn)), specificity=float(tn/(tn+fp)),
        npv=float(tn/(tn+fn)) if tn+fn else np.nan,
        accuracy=float(accuracy_score(y, pred)), brier=float(brier_score_loss(y, p)),
        log_loss=float(log_loss(y, np.clip(p, 1e-7, 1-1e-7), labels=[0, 1])),
        predicted_ad_rate=float(pred.mean()), single_class=single,
        probability_min=float(p.min()), probability_max=float(p.max()),
        probability_std=float(p.std(ddof=0)), threshold=float(t.mean()),
        prevalence=float(y.mean()), majority_accuracy=float(max(y.mean(), 1-y.mean())))


def validation_selection(y,p,cohorts,min_recall=.1):
    """One deployment threshold; no test labels and no cohort-specific routing.

    Threshold fitting is selection-biased validation, never blind performance.
    No feasible cut => record development failure, do not force target ratios.
    """
    unique=np.unique(p)
    cuts=np.r_[.5,(unique[:-1]+unique[1:])/2]
    if len(cuts)>257: cuts=np.unique(np.r_[.5,np.quantile(p,np.linspace(.01,.99,256))])
    # Vectorized threshold search; only validation data enter here.
    pred=p[None]>=cuts[:,None]
    ba=[];minimum=[]
    for cohort in np.unique(cohorts):
        a=(cohorts==cohort)&(y==1);b=(cohorts==cohort)&(y==0)
        sensitivity=pred[:,a].mean(1);specificity=(~pred[:,b]).mean(1)
        ba.append((sensitivity+specificity)/2);minimum.extend([sensitivity,specificity])
    ba=np.asarray(ba);minimum=np.min(minimum,axis=0)
    feasible=minimum>=min_recall
    order=np.lexsort((-np.abs(cuts-.5),ba.mean(0),ba.min(0),feasible.astype(int)))
    index=int(order[-1]);threshold=float(cuts[index])
    rows=[classification_metrics(y[cohorts==c],p[cohorts==c],threshold) for c in np.unique(cohorts)]
    key=(int(feasible[index]),float(ba[:,index].min()),float(np.mean([r['mcc'] for r in rows])),
         -float(np.mean([r['brier'] for r in rows])))
    return threshold,key,dict(feasible=bool(feasible[index]),worst_balanced_accuracy=key[1],
        mean_mcc=key[2],min_class_recall=float(minimum[index]),
        qualified=bool(feasible[index] and key[1]>.5 and key[2]>0))

