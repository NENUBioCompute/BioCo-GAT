"""Training-only clinical contexts and conditional methylation feature views."""
import numpy as np
from scipy.linalg import helmert
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from scipy.special import expit

CELLS=['B','NK','CD4T','CD8T','Mono','Neutro']


class ClinicalTransform:
    def __init__(self,frame,encoding='raw'):
        self.encoding=encoding;self.scaler=StandardScaler().fit(self.unscaled(frame))
    def unscaled(self,frame):
        age=frame.age.to_numpy(float)[:,None];cells=frame[CELLS].to_numpy(float)
        if not np.isfinite(age).all() or not np.isfinite(cells).all() or (cells<0).any():
            raise ValueError('Age and cell estimates must be finite; no target-label imputation')
        cells=cells/np.maximum(cells.sum(1,keepdims=True),1e-8)
        if self.encoding=='ilr':cells=np.log(np.maximum(cells,1e-4))@helmert(6,full=False).T
        return np.column_stack([age,cells])
    def transform(self,frame):return np.clip(self.scaler.transform(self.unscaled(frame)),-5,5).astype('float32')


class ConditionalRegions:
    """No validation/test data enter fitting, ranking or technical reference bins."""
    def __init__(self,x,context,y,names,view='raw',k=512):
        self.view=view;self.n_input=x.shape[1];self.buckets=[]
        if view=='relative':
            centers=np.median(x,axis=0);types=np.array([s.rsplit('|',1)[-1] for s in names])
            for typ in np.unique(types):
                ids=np.flatnonzero(types==typ);ordered=ids[np.argsort(centers[ids],kind='stable')]
                self.buckets.extend(np.array_split(ordered,16))
        values=self.values(x)
        # Diagnosis protects the disease term; only contextual effects removed.
        design=np.column_stack([np.ones(len(y)),context,y]);penalty=np.eye(design.shape[1]);penalty[[0,-1],[0,-1]]=0
        beta=np.linalg.solve(design.T@design+penalty,design.T@values)
        self.background=beta[1:-1]
        residual=values-context@self.background
        # Stable evidence within the source, not a target-based feature ranking.
        effects=[]
        for tr,_ in StratifiedKFold(4,shuffle=True,random_state=1701).split(residual,y):
            a=residual[tr][y[tr]==1];b=residual[tr][y[tr]==0]
            effects.append((a.mean(0)-b.mean(0))/np.sqrt(a.var(0)/len(a)+b.var(0)/len(b)+1e-8))
        effects=np.asarray(effects);score=np.abs(effects.mean(0))*np.abs(np.sign(effects).mean(0))
        score[residual.std(0)<1e-6]=0
        self.indices=np.argsort(-score,kind='stable')[:min(k,len(score))]
        self.sign=np.sign(effects.mean(0)[self.indices]).astype('float32')
        self.center=residual[:,self.indices].mean(0)
        self.scale=residual[:,self.indices].std(0).clip(.01 if view=='raw' else .1)
        self.names=np.asarray(names)[self.indices]
    def values(self,x):
        if x.shape[1]!=self.n_input or not np.isfinite(x).all():raise ValueError('Mismatched regional input')
        if self.view=='raw':return x
        result=np.empty_like(x,dtype='float32')
        for ids in self.buckets:result[:,ids]=2*rankdata(x[:,ids],axis=1)/(len(ids)+1)-1
        return result
    def transform(self,x,context):
        v=self.values(x)[:,self.indices]-context@self.background[:,self.indices]
        return np.clip((v-self.center)/self.scale,-4,4).astype('float32')


def fit_clinical(frame,y,validation,vy):
    """Returns all comparable baselines; clinical selection never sees a target."""
    from sklearn.metrics import roc_auc_score
    records=[];models={}
    for encoding in ['raw','ilr']:
        pre=ClinicalTransform(frame,encoding);x=pre.transform(frame);vx=pre.transform(validation)
        best=None
        for C in [.01,.1,1.,10.]:
            model=LogisticRegression(C=C,solver='liblinear',class_weight='balanced',max_iter=3000).fit(x,y)
            p=model.predict_proba(vx)[:,1];auc=roc_auc_score(vy,p)
            records.append(dict(encoding=encoding,C=C,validation_auc=auc))
            if best is None or auc>best[0]:best=(auc,dict(pre=pre,model=model,C=C,encoding=encoding))
        models[encoding]=best[1]
    winner=max(models,key=lambda name:max(r['validation_auc'] for r in records if r['encoding']==name))
    models['selected']=models[winner]
    return models,records
