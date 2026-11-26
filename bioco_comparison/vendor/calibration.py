import numpy as np
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from clinical_gat_data import ClinicalTransform

def fit_oof_calibration(frame,y,selected,seed):
    """OOF refits every clinical scaler/LR on internal TRAINING folds only."""
    y=np.asarray(y);logits=np.empty(len(y));folds=StratifiedKFold(5,shuffle=True,random_state=seed+2309)
    for tr,va in folds.split(np.zeros(len(y)),y):
        transform=ClinicalTransform(frame.iloc[tr],selected['encoding'])
        model=LogisticRegression(C=selected['C'],solver='liblinear',class_weight='balanced',max_iter=3000)
        model.fit(transform.transform(frame.iloc[tr]),y[tr])
        logits[va]=model.decision_function(transform.transform(frame.iloc[va]))
    # Balanced log loss, positive temperature, regularized toward identity.
    weights=np.array([.5/(y==v).sum() for v in y])
    def objective(v):
        value=np.exp(v[0])*logits+v[1]
        return float(np.sum(weights*(np.logaddexp(0,value)-y*value))+.01*np.square(v).sum())
    result=minimize(objective,np.zeros(2),method='L-BFGS-B',bounds=[(-2.3,2.3),(-4,4)])
    if not result.success or not np.isfinite(result.x).all():raise ValueError('OOF calibration failed')
    return dict(log_scale=float(result.x[0]),shift=float(result.x[1]),scale=float(np.exp(result.x[0])),
        oof_auc=float(roc_auc_score(y,logits)),balanced_log_loss=objective(result.x),
        fit_patient_keys=frame.sample_key.tolist(),external_fit=False,
        oof_logits=logits,oof_labels=y.copy())
