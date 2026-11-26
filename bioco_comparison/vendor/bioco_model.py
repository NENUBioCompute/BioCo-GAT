"""BioCo-GAT: Biologically Informed Context-conditioned Graph Attention Network.

Exact specialization of the historical calibrated_noise_gat configuration.
No patient hyperedge activity input, entity expansion or reconstruction loss.
"""
import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import expit
from sklearn.metrics import roc_auc_score,brier_score_loss
from backbone import ContextGATBackbone

MODEL_ID='bioco_gat'
DISPLAY_NAME='BioCo-GAT'
FULL_NAME='Biologically Informed Context-conditioned Graph Attention Network'
LEGACY_METHOD='calibrated_noise_gat'


class BioCoGAT(ContextGATBackbone):
    def __init__(self,graph,sign,coef,intercept,calibration,width=16,heads=2):
        super().__init__(graph,sign,coef,intercept,width,heads)
        initial=torch.tensor([calibration['log_scale'],calibration['shift']])
        self.register_buffer('calibration_anchor',initial)
        self.clinical_log_scale=nn.Parameter(initial[0].clone())
        self.clinical_shift=nn.Parameter(initial[1].clone())

    def forward(self,x,c,details=False):
        h=x[...,None]*self.slope
        h=h*(1+.25*self.film(c).tanh())[:,None]
        gkey=torch.cat([self.gene_keys[None].expand(len(x),-1,-1),c[:,None].expand(-1,len(self.gene_keys),-1)],-1)
        pkey=torch.cat([self.path_keys[None].expand(len(x),-1,-1),c[:,None].expand(-1,len(self.path_keys),-1)],-1)
        gene=self.front(h,gkey,self.rg);gene=gene+self.gene_ff(gene)
        path=self.up(gene,pkey,self.gp);path=path+self.path_ff(path)
        gs=(gene*self.gene_direction).sum(-1);ps=(path*self.path_direction).sum(-1)
        z=torch.cat([self.gene_read((gs*3).tanh()),self.path_read((ps*3).tanh())],-1)
        z=z*(1+.25*self.context_gate(c).tanh())
        delta=self.read(z).squeeze(-1)
        clinical=c@self.clinical_coef+self.clinical_intercept
        clinical=self.clinical_log_scale.exp()*clinical+self.clinical_shift
        return (clinical+delta,delta) if details else clinical+delta

    def calibration_penalty(self):
        return (self.clinical_log_scale-self.calibration_anchor[0]).square()+(self.clinical_shift-self.calibration_anchor[1]).square()


@torch.no_grad()
def predict(model,x,c,device):
    model.eval();prob=[];increments=[]
    for start in range(0,len(x),32):
        xx=torch.as_tensor(x[start:start+32],device=device);cc=torch.as_tensor(c[start:start+32],device=device)
        logits,d=model(xx,cc,True)
        prob.append(expit(logits.cpu().numpy().astype(float)));increments.append(d.cpu().numpy())
    return np.concatenate(prob),np.concatenate(increments)


def noise_view(x,c,generator,style=.15,independent=.05,context_noise=.03):
    def normal(shape):return torch.randn(shape,device=x.device,generator=generator)
    patient_shift=normal((len(x),1))*style
    feature_shift=normal((1,x.shape[1]))*style
    noisy_x=(x+patient_shift+feature_shift+normal(x.shape)*independent).clamp(-4,4)
    noisy_c=(c+normal(c.shape)*context_noise).clamp(-5,5)
    return noisy_x,noisy_c


def symmetric_bernoulli_kl(student,teacher):
    teacher=teacher.detach();p=student.sigmoid();q=teacher.sigmoid()
    a=q*(F.logsigmoid(teacher)-F.logsigmoid(student))+(1-q)*(F.logsigmoid(-teacher)-F.logsigmoid(-student))
    b=p*(F.logsigmoid(student)-F.logsigmoid(teacher))+(1-p)*(F.logsigmoid(-student)-F.logsigmoid(-teacher))
    return .5*(a+b).mean()


def fit(graph,pre,clinical,calibration,x,c,y,vx,vc,vy,args,seed):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    model=BioCoGAT(graph,pre.sign,clinical.coef_[0],clinical.intercept_[0],calibration,args.width,args.heads).to(args.resolved_device)
    calibration_names={'clinical_log_scale','clinical_shift'}
    parameters=[p for n,p in model.named_parameters() if p.requires_grad and n not in calibration_names]
    groups=[dict(params=parameters,weight_decay=.05),
            dict(params=[model.clinical_log_scale,model.clinical_shift],weight_decay=0)]
    optimizer=torch.optim.AdamW(groups,lr=args.lr)
    tx,tc=[torch.as_tensor(v,device=args.resolved_device) for v in [x,c]]
    ty=torch.as_tensor(y,device=args.resolved_device,dtype=torch.float32)
    classes=[np.flatnonzero(y==v) for v in [0,1]];best=None;stale=0;history=[]
    noise_rng=torch.Generator(device=args.resolved_device);noise_rng.manual_seed(seed+192811)
    def objective(logits,d,target):
        rank=F.softplus(-(logits[target==1,None]-logits[target==0][None])).mean()
        return F.binary_cross_entropy_with_logits(logits,target)+.15*rank+.1*d.square().mean()
    for epoch in range(args.epochs+1):
        stats=[]
        if epoch:
            model.train()
            for _ in range(max(1,int(np.ceil(len(x)/args.batch_size)))):
                ids=np.concatenate([rng.choice(g,args.batch_size//2,replace=len(g)<args.batch_size//2) for g in classes])
                batch=tx[ids]*(torch.rand_like(tx[ids])>.1)+torch.randn((len(ids),1),device=tx.device)*.05
                ca=tc[ids];target=ty[ids];optimizer.zero_grad(set_to_none=True)
                logits,d=model(batch,ca,True);classification=objective(logits,d,target)
                clean=logits.detach();penalty=.05*model.calibration_penalty()
                (.5*classification+penalty).backward()
                nx,nc=noise_view(batch,ca,noise_rng,args.noise_style,args.noise_independent,args.noise_context)
                noisy,nd=model(nx,nc,True)
                consistency=symmetric_bernoulli_kl(noisy,clean)
                (.5*objective(noisy,nd,target)+args.consistency_weight*consistency).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),3.);optimizer.step()
                stats.append((float(classification.detach()),float(consistency.detach())))
        if epoch%args.eval_every==0 or epoch==args.epochs:
            p,_=predict(model,vx,vc,args.resolved_device)
            auc=float(roc_auc_score(vy,p));key=(auc,-brier_score_loss(vy,p));means=np.mean(stats,0) if stats else [np.nan,np.nan]
            history.append(dict(epoch=epoch,validation_auc=auc,classification_loss=means[0],consistency_loss=means[1],
                clinical_scale=float(model.clinical_log_scale.exp().detach()),clinical_shift=float(model.clinical_shift.detach())))
            if best is None or key>best[0]:best=(key,copy.deepcopy(model.state_dict()),p.copy(),epoch);stale=0
            else:stale+=1
            if stale>=args.patience:break
    model.load_state_dict(best[1])
    return model,best[2],dict(epoch=best[3],validation_auc=best[0][0],
        clinical_scale=float(model.clinical_log_scale.exp().detach()),clinical_shift=float(model.clinical_shift.detach())),history
