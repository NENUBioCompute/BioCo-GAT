"""Frozen BioCo-GAT interpretation. No fitting, selection, or checkpoint writes.

Run from the project root: python bioco_interpretation/run.py
"""
from pathlib import Path
import sys, json, hashlib, warnings, argparse
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from scipy.special import expit
from scipy.stats import spearmanr, mannwhitneyu
from sklearn.metrics import roc_auc_score
import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'bioco_comparison/vendor'))
from evaluate import restore
from data_io import load_data, plan

SEEDS = [0,17,42,123,666]
COHORTS = ['GSE153712','ADNI','GSE144858']
CELLS = ['B','NK','CD4T','CD8T','Mono','Neutro']
DATA_ROOT = ROOT/'datasets/adni_labels_20261102/bioco_portable'
ANNOTATION = None
COMMON_PROBES = None

def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for z in iter(lambda:f.read(2**20),b''): h.update(z)
    return h.hexdigest()

def fdr(p):
    p=np.asarray(p); order=np.argsort(p); n=len(p)
    q=np.empty(n); q[order]=np.minimum.accumulate((p[order]*n/np.arange(1,n+1))[::-1])[::-1]
    return np.minimum(q,1)

def attention(layer,source,target,edges):
    b,nt=len(source),target.shape[1];src,dst=edges
    s=layer.source(source).reshape(b,-1,layer.heads,layer.width)
    t=layer.target(target).reshape(b,nt,layer.heads,layer.width)
    z=(F.leaky_relu(s[:,src]+t[:,dst]+layer.relation[0],.2)*layer.attention).sum(-1)
    idx=dst[None,:,None].expand_as(z)
    mx=z.new_full((b,nt,layer.heads),-torch.inf)
    mx.scatter_reduce_(1,idx,z.detach(),reduce='amax',include_self=True)
    ex=(z-mx[:,dst]).exp(); den=z.new_zeros((b,nt,layer.heads));den.scatter_add_(1,idx,ex)
    alpha=ex/den[:,dst].clamp_min(1e-12)
    msg=s[:,src]*alpha[...,None]
    out=msg.new_zeros((b,nt,layer.heads,layer.width));out.index_add_(1,dst,msg)
    return out.reshape(b,nt,layer.dim),alpha,msg

def explain_forward(m,x,c):
    h=x[...,None]*m.slope;h=h*(1+.25*m.film(c).tanh())[:,None]
    gkey=torch.cat([m.gene_keys[None].expand(len(x),-1,-1),c[:,None].expand(-1,len(m.gene_keys),-1)],-1)
    pkey=torch.cat([m.path_keys[None].expand(len(x),-1,-1),c[:,None].expand(-1,len(m.path_keys),-1)],-1)
    gene,ga,gm=attention(m.front,h,gkey,m.rg);gene=gene+m.gene_ff(gene)
    path,pa,pm=attention(m.up,gene,pkey,m.gp);path=path+m.path_ff(path)
    gs=(gene*m.gene_direction).sum(-1);ps=(path*m.path_direction).sum(-1)
    gate=1+.25*m.context_gate(c).tanh()
    gw=(gate[:,:8]*m.read.weight[0,:8])@m.gene_read.weight
    pw=(gate[:,8:]*m.read.weight[0,8:])@m.path_read.weight
    gc=(gs*3).tanh()*gw;pc=(ps*3).tanh()*pw
    cl=m.clinical_log_scale.exp()*(c@m.clinical_coef+m.clinical_intercept)+m.clinical_shift
    return cl+gc.sum(1)+pc.sum(1),dict(gene=gc,pathway=pc,ga=ga,pa=pa,gm=gm,pm=pm,
        gene_activation=gs,pathway_activation=ps,clinical=cl)

def ig(m,x,c,steps=32):
    # Gauss-Legendre integration from standardized-zero regional/clinical input.
    # Attribution is in MODEL INPUT space: c effects hold x fixed (conditional).
    nodes,weights=np.polynomial.legendre.leggauss(steps)
    ix=torch.zeros_like(x);ic=torch.zeros_like(c)
    for a,w in zip((nodes+1)/2,weights/2):
        xx=(x*a).detach().requires_grad_();cc=(c*a).detach().requires_grad_()
        gx,gc=torch.autograd.grad(m(xx,cc).sum(),(xx,cc))
        ix+=float(w)*gx;ic+=float(w)*gc
    return (x*ix).detach(),(c*ic).detach()

def analyze(args):
    global COHORTS
    out=ROOT/args.output
    if out.exists():raise FileExistsError('Use a new interpretation output directory')
    data=DATA_ROOT
    runs=Path(args.run)/'bioco_gat'
    torch.set_num_threads(4);device=args.device
    frame,raw,names,manifest=load_data(data)
    COHORTS=[co for co in ['GSE153712','ADNI','GSE144858'] if frame.cohort.eq(co).any()]
    parent=json.loads((Path(args.run)/'experiment.json').read_text(encoding='utf-8'))
    if parent['input_manifest']!=manifest:raise ValueError('Interpretation data differs from training data')
    out.mkdir(parents=True);(out/'tables').mkdir()
    kb=data/'work/relational_multiscale_complete/knowledge_base/integrated_v1'
    xref=pd.read_csv(kb/'gene_xref.tsv',sep='\t',dtype=str)
    symbols=xref.drop_duplicates('ensembl_gene_id').set_index('ensembl_gene_id').gene_symbol.to_dict()
    gp=pd.read_csv(kb/'edges_gene_pathway_leaf.tsv',sep='\t',dtype=str)
    pathnames=gp.drop_duplicates('reactome_pathway_id').set_index('reactome_pathway_id').pathway_name.to_dict()
    records=[];edges=[];audits=[];configs=[];parts=[];perms=[]
    for seed in SEEDS:
        print('Interpreting seed',seed,flush=True)
        folder=runs/f'seed_{seed}';p=folder/'model.joblib'; lock=json.loads((folder/'selection_lock.json').read_text())
        # Main experiment lock wraps the native lock
        expected=lock.get('model_sha256',lock.get('native_lock',{}).get('model_sha256'))
        if expected is None:
            def hashes(v):
                if isinstance(v,dict):
                    for k,w in v.items():
                        if k=='model_sha256':yield w
                        else:yield from hashes(w)
            expected=next(hashes(lock))
        assert digest(p)==expected,'Checkpoint hash mismatch'
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',UserWarning);b=joblib.load(p)
        np.testing.assert_array_equal(names,b['region_names'])
        m=restore(b,device).eval();tr,va,ext=plan(frame,seed)
        c=b['clinical']['pre'].transform(frame);x=b['pre'].transform(raw,c)
        cn=['age']+ (CELLS if c.shape[1]==7 else [f'ILR{i+1}' for i in range(5)])
        ids_by_tier={'region':list(b['pre'].names),'gene':list(b['graph']['genes']),
                     'pathway':list(b['graph']['paths']),'clinical':cn}
        held=np.r_[va,ext]; sums={}; local={}; pred=np.empty(len(frame));delta=np.empty(len(frame));
        igerr=[];forwarderr=[];decomperr=[]
        for start in range(0,len(frame),24):
            ids=np.arange(start,min(start+24,len(frame)));xx=torch.tensor(x[ids],device=device);cc=torch.tensor(c[ids],device=device)
            logits,d=explain_forward(m,xx,cc)
            native,nd=m(xx,cc,True)
            forwarderr.append(float((logits-native).abs().max().detach()))
            decomperr.append(float((d['gene'].sum(1)+d['pathway'].sum(1)-nd).abs().max().detach()))
            rg,cl=ig(m,xx,cc,args.steps)
            with torch.no_grad():base=m(torch.zeros_like(xx),torch.zeros_like(cc))
            igerr.extend((rg.sum(1)+cl.sum(1)-(logits-base)).detach().cpu().numpy())
            grads=torch.autograd.grad(logits.sum(),(d['gm'],d['pm']))
            for key,v in [('region',rg),('clinical',cl),('gene',d['gene']),('pathway',d['pathway']),
                          ('gene_activation',d['gene_activation']),('pathway_activation',d['pathway_activation']),
                          ('region_activation',xx),('clinical_activation',cc),('ga',d['ga'].mean(-1)),('pa',d['pa'].mean(-1)),
                          ('ge',(grads[0]*d['gm']).sum((-1,-2)).abs()),('pe',(grads[1]*d['pm']).sum((-1,-2)).abs())]:
                local.setdefault(key,[]).append(v.detach().cpu().numpy())
            pred[ids]=expit(logits.detach().cpu().numpy());delta[ids]=(logits-d['clinical']).detach().cpu().numpy()
        local={k:np.concatenate(v) for k,v in local.items()}
        saved=pd.read_csv(folder/'predictions.csv').set_index('sample_key').loc[frame.sample_key].probability_ad.to_numpy()
        error=float(np.max(abs(pred-saved)))
        assert error<2e-5 and max(forwarderr)<2e-5 and max(decomperr)<2e-5
        assert np.max(abs(np.asarray(igerr)))<.025,'IG integration insufficient; increase steps'
        audits.append(dict(seed=seed,model_sha256=expected,prediction_max_error=error,forward_max_error=max(forwarderr),
            exact_decomposition_max_error=max(decomperr),ig_completeness_max_error=float(np.max(np.abs(igerr))),
            ig_completeness_mean_error=float(np.mean(np.abs(igerr))),view=b['pre'].view,clinical_encoding=b['clinical']['pre'].encoding))
        configs.append(dict(seed=seed,view=b['pre'].view,encoding=b['clinical']['pre'].encoding,**b['graph']['metadata']))
        phase=np.full(len(frame),'train',dtype=object);phase[va]='validation';phase[ext]='external'
        pf=frame[['sample_key','cohort','label']].copy();pf['seed']=seed;pf['phase']=phase;pf['probability']=pred;pf['delta']=delta
        pf['clinical_logit']=np.log(pred/(1-pred))-delta
        parts.append(pf)
        # Held-out/external arrays only; source training rows never enter feature ranks.
        for tier,nids in ids_by_tier.items():
            act=local[tier+'_activation']
            for cohort in COHORTS:
                ix=held[frame.iloc[held].cohort.eq(cohort).to_numpy()]
                vals=local[tier][ix]; aa=act[ix]
                for j,nid in enumerate(nids):
                    records.append(dict(seed=seed,cohort=cohort,tier=tier,id=nid,
                        mean_abs_contribution=float(abs(vals[:,j]).mean()),mean_contribution=float(vals[:,j].mean()),
                        mean_abs_activation=float(abs(aa[:,j]).mean()),n=len(ix)))
            # A long matrix for selected union; absent nodes treated as zero CONTRIBUTION only.
            np.savez_compressed(out/f'seed_{seed}_{tier}.npz',ids=np.asarray(nids,str),
                contribution=local[tier].astype('float32'),activation=act.astype('float32'),eligible=np.isin(np.arange(len(frame)),held))
        for kind,key,att,idx in [('region_gene','ge','ga',b['graph']['rg']),('gene_pathway','pe','pa',b['graph']['gp'])]:
            src,dst=idx;srcnames=ids_by_tier['region' if kind=='region_gene' else 'gene'];dstnames=ids_by_tier['gene' if kind=='region_gene' else 'pathway']
            for cohort in COHORTS:
                ix=held[frame.iloc[held].cohort.eq(cohort).to_numpy()]
                for j,(s,t) in enumerate(zip(src,dst)):
                    edges.append(dict(seed=seed,cohort=cohort,kind=kind,source=srcnames[s],target=dstnames[t],
                        attention=float(local[att][ix,j].mean()),sensitivity=float(local[key][ix,j].mean())))
        # Total clinical permutation re-runs conditional preprocessing as well as model.
        rng=np.random.default_rng(seed+710)
        for cohort in COHORTS:
            ix=held[frame.iloc[held].cohort.eq(cohort).to_numpy()];f=frame.iloc[ix].copy();yy=f.label.to_numpy()
            baseauc=roc_auc_score(yy,pred[ix])
            cached=b['pre'].values(raw[ix])[:,b['pre'].indices]
            for feature in ['all_context','age','cell_composition']:
                for repeat in range(12):
                    ff=f.copy();order=rng.permutation(len(f));cols=['age',*CELLS] if feature=='all_context' else (['age'] if feature=='age' else CELLS)
                    ff.loc[:,cols]=f.iloc[order][cols].to_numpy();ccc=b['clinical']['pre'].transform(ff)
                    xxx=np.clip((cached-ccc@b['pre'].background[:,b['pre'].indices]-b['pre'].center)/b['pre'].scale,-4,4).astype('float32')
                    pp=[]
                    with torch.no_grad():
                        for k in range(0,len(ix),32):pp.extend(m(torch.tensor(xxx[k:k+32],device=device),torch.tensor(ccc[k:k+32],device=device)).sigmoid().cpu().numpy())
                    perms.append(dict(seed=seed,cohort=cohort,feature=feature,repeat=repeat,auc_drop=baseauc-roc_auc_score(yy,pp)))
        print(' seed audit',audits[-1],flush=True)
    pd.DataFrame(records).to_csv(out/'tables/node_by_seed.csv',index=False)
    pd.DataFrame(edges).to_csv(out/'tables/edges_by_seed.csv',index=False)
    pd.concat(parts).to_csv(out/'tables/predictions.csv',index=False)
    pd.DataFrame(perms).to_csv(out/'tables/context_permutation.csv',index=False)
    pd.DataFrame(audits).to_csv(out/'tables/audit.csv',index=False)
    (out/'provenance.json').write_text(json.dumps(dict(checkpoints=configs,data_manifest=manifest,
        input_root=str(data),steps=args.steps,device=device,torch=torch.__version__,numpy=np.__version__,
        node_methods={'region':'joint IG from x=0,c=0 (model input space)','clinical':'joint IG; conditional on transformed regions',
                      'gene':'exact gene direct readout contribution, excludes downstream pathway mediation',
                      'pathway':'exact pathway direct readout contribution'},
        edge_method='absolute message times gradient at observed input; attention is destination-normalized, not causal strength'),ensure_ascii=False,indent=2),encoding='utf-8')
    summarize(out,frame,symbols,pathnames)

def summarize(out,frame,symbols,pathnames):
    global COHORTS
    COHORTS=[co for co in ['GSE153712','ADNI','GSE144858'] if frame.cohort.eq(co).any()]
    rows=pd.read_csv(out/'tables/node_by_seed.csv');rr=[];matrices={};activation_matrices={}
    for tier in ['region','gene','pathway','clinical']:
        union=sorted(rows[rows.tier.eq(tier)].id.unique());look={x:i for i,x in enumerate(union)}
        contribution=np.zeros((len(frame),len(union)),float);count=np.zeros_like(contribution)
        acts=np.zeros_like(contribution);actcount=np.zeros_like(contribution)
        nmodels=np.zeros(len(frame))
        for seed in SEEDS:
            z=np.load(out/f'seed_{seed}_{tier}.npz');cols=[look[x] for x in z['ids']];ix=np.flatnonzero(z['eligible']);nmodels[ix]+=1
            contribution[np.ix_(ix,cols)]+=z['contribution'][ix];count[np.ix_(ix,cols)]+=1
            acts[np.ix_(ix,cols)]+=z['activation'][ix];actcount[np.ix_(ix,cols)]+=1
        contribution/=np.maximum(nmodels[:,None],1);acts/=np.maximum(actcount,1)
        contribution[nmodels==0]=np.nan;acts[actcount==0]=np.nan
        matrices[tier]=(union,contribution);activation_matrices[tier]=(union,acts)
        np.savez_compressed(out/f'ensemble_{tier}.npz',ids=np.array(union,str),contribution=contribution,activation=acts,sample_key=frame.sample_key.to_numpy(str),n_models=nmodels)
        for cohort in COHORTS:
            ix=np.flatnonzero(frame.cohort.eq(cohort)&(nmodels>0));yy=frame.iloc[ix].label.to_numpy()
            for j,nid in enumerate(union):
                v=contribution[ix,j];a=acts[ix,j];ok=np.isfinite(a)
                rho,p=spearmanr(a[ok],yy[ok]) if ok.sum()>4 and np.std(a[ok])>1e-10 and len(np.unique(yy[ok]))==2 else (0.,1.)
                # Statistical test pertains to activation, not contribution. Source is post selection.
                g=rows[rows.tier.eq(tier)&rows.cohort.eq(cohort)&rows.id.eq(nid)]
                rr.append(dict(tier=tier,id=nid,name=symbols.get(nid,pathnames.get(nid,nid)),cohort=cohort,
                    importance=float(g.mean_abs_contribution.sum()/5),selected_seeds=len(g),
                    contribution_ad_minus_cn=float(v[yy==1].mean()-v[yy==0].mean()),
                    activation_rho=float(rho),activation_p=float(p),n_activation=int(ok.sum()),n=len(ix),
                    activation_ad_minus_cn=float(np.nanmean(a[yy==1])-np.nanmean(a[yy==0])) if ok.any() else np.nan))
    rank=pd.DataFrame(rr);rank['activation_q']=rank.groupby(['tier','cohort']).activation_p.transform(lambda v:fdr(v.to_numpy()))
    rank.to_csv(out/'tables/node_rankings_by_cohort.csv',index=False)
    # Equal external-cohort weight; exploratory and not external-label-based model selection.
    summary=rank[rank.cohort.ne('GSE153712')].groupby(['tier','id','name'],as_index=False).agg(
        importance=('importance','mean'),selected_seeds=('selected_seeds','max'))
    summary=summary.sort_values('importance',ascending=False)
    summary.to_csv(out/'tables/node_rankings.csv',index=False)
    edge=pd.read_csv(out/'tables/edges_by_seed.csv');eg=edge[edge.cohort.ne('GSE153712')].groupby(['kind','source','target'],as_index=False).agg(
        sensitivity_sum=('sensitivity','sum'),attention=('attention','mean'),observed_rows=('seed','size'))
    eg['sensitivity']=eg.sensitivity_sum/(len(SEEDS)*(len(COHORTS)-1))
    eg.to_csv(out/'tables/edge_rankings.csv',index=False)
    frame.to_csv(out/'tables/patient_metadata.csv',index=False)
    adjusted_regions(out,frame,summary)
    cpg_mapping(out,summary)
    from figures import build
    build(out,frame,summary,rank,eg,matrices,activation_matrices)

def adjusted_regions(out,frame,summary):
    """Cohort-specific partial association using ORIGINAL regional beta values."""
    from scipy.stats import t as student_t
    data=DATA_ROOT
    raw=np.load(data/'regions.npy',mmap_mode='r');names=np.load(data/'region_names.npy')
    ids=summary[summary.tier.eq('region')].id.tolist();cols=pd.Index(names).get_indexer(ids)
    assert (cols>=0).all()
    result=[]
    for cohort in COHORTS:
        ix=np.flatnonzero(frame.cohort.eq(cohort));ff=frame.iloc[ix]
        cells=ff[CELLS].to_numpy();cells/=cells.sum(1,keepdims=True)
        cov=np.column_stack([ff.age,ff.sex.astype(str).str.lower().eq('female'),cells[:,:5]])
        cov=(cov-cov.mean(0))/np.maximum(cov.std(0),1e-8)
        d=np.column_stack([np.ones(len(ix)),ff.label,cov]);y=np.asarray(raw[np.ix_(ix,cols)],float)
        inv=np.linalg.pinv(d.T@d);coef=inv@d.T@y;res=y-d@coef;df=len(ix)-np.linalg.matrix_rank(d)
        leverage=np.einsum('ij,ji->i',d,inv@d.T)
        weights=(inv@d.T)[1]/np.maximum(1-leverage,1e-6)
        se=np.sqrt(((weights[:,None]*res)**2).sum(0));tval=coef[1]/np.maximum(se,1e-12);p=2*student_t.sf(abs(tval),df)
        # HC3 t-based standardized association; not classical Pearson partial r.
        partial=tval/np.sqrt(tval**2+df)
        for j,nid in enumerate(ids):result.append(dict(cohort=cohort,id=nid,n=len(ix),beta_ad_minus_cn=coef[1,j],
            ci_low=coef[1,j]-student_t.ppf(.975,df)*se[j],ci_high=coef[1,j]+student_t.ppf(.975,df)*se[j],hc3_t_based_r=partial[j],p=p[j]))
    table=pd.DataFrame(result);table['q']=table.groupby('cohort').p.transform(lambda v:fdr(v.to_numpy()))
    table.to_csv(out/'tables/adjusted_region_associations.csv',index=False)

def cpg_mapping(out,summary):
    # Original annotation reconstruction, explicitly structural rather than CpG attribution.
    nodepath=ANNOTATION;commonpath=COMMON_PROBES
    if nodepath is None or commonpath is None or not nodepath.exists() or not commonpath.exists():
        (out/'cpg_status.json').write_text(json.dumps({'available':False}),encoding='utf-8');return
    common=pd.read_csv(commonpath,sep='\t').probe_id.astype(str);commonset=set(common)
    nodes=pd.read_csv(nodepath,sep='\t',low_memory=False)
    selected=set(summary[summary.tier.eq('region')].id);rows=[]
    for r in nodes.itertuples(index=False):
        if r.cpg_id not in commonset:continue
        sy=str(r.gene_symbols_raw).split(';');gr=str(r.gene_groups_raw).split(';')
        if len(sy)!=len(gr):continue
        for s,g in zip(sy,gr):
            if g not in ['TSS200','TSS1500',"5'UTR",'1stExon','Body',"3'UTR"]:continue
            region=s+'|'+('promoter' if g in ['TSS200','TSS1500',"5'UTR",'1stExon'] else 'body')
            if region in selected:rows.append(dict(cpg=r.cpg_id,region=region,chr=r.chr,pos_hg19=r.pos_hg19))
    t=pd.DataFrame(rows).drop_duplicates(['cpg','region'])
    counts=t.groupby('region').size();t['members_in_annotation']=t.region.map(counts)
    importance=summary[summary.tier.eq('region')].set_index('id').importance
    t['region_importance']=t.region.map(importance)
    t['annotation_priority']=t.region_importance/t.members_in_annotation
    t.sort_values('annotation_priority',ascending=False).to_csv(out/'tables/cpg_region_memberships.csv',index=False)
    t.groupby('cpg',as_index=False).agg(annotation_priority=('annotation_priority','sum'),n_regions=('region','size'),
        regions=('region',lambda v:';'.join(v))).sort_values('annotation_priority',ascending=False).to_csv(out/'tables/cpg_annotation_candidates.csv',index=False)
    (out/'cpg_status.json').write_text(json.dumps(dict(available=True,n_cpg=t.cpg.nunique(),n_regions=t.region.nunique(),
        annotation_sha256=digest(nodepath),common_sha256=digest(commonpath),
        limitation='CpG candidates are annotation backtracking only. Local 02_common probe set and knowledge-base annotation have not been verified against the exact upstream regional aggregation membership. Portable model has no per-CpG values; equal division by member count is not IG, activation, or evidence of individual CpG disease association.'),indent=2),encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='bioco_interpretation/results_adni_labels_20261102');p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');p.add_argument('--steps',type=int,default=32)
    p.add_argument('--data',default=str(DATA_ROOT));p.add_argument('--run',required=True,help='Main experiment run root, containing experiment.json and bioco_gat/')
    p.add_argument('--annotation',type=Path);p.add_argument('--common-probes',type=Path)
    p.add_argument('--render-only',action='store_true');p.add_argument('--figures-only',action='store_true');a=p.parse_args()
    DATA_ROOT=Path(a.data).resolve();ANNOTATION=a.annotation;COMMON_PROBES=a.common_probes
    a.device=('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
    if a.steps<2:p.error('Use at least 2 integration steps')
    if a.figures_only:
        from figures import build
        out=ROOT/a.output;f=pd.read_csv(out/'tables/patient_metadata.csv');matrices={};activations={}
        for tier in ['region','gene','pathway','clinical']:
            z=np.load(out/f'ensemble_{tier}.npz');matrices[tier]=(z['ids'].tolist(),z['contribution']);activations[tier]=(z['ids'].tolist(),z['activation'])
        build(out,f,pd.read_csv(out/'tables/node_rankings.csv'),pd.read_csv(out/'tables/node_rankings_by_cohort.csv'),
              pd.read_csv(out/'tables/edge_rankings.csv'),matrices,activations)
    elif a.render_only:
        out=ROOT/a.output;f=pd.read_csv(out/'tables/patient_metadata.csv')
        kb=DATA_ROOT/'work/relational_multiscale_complete/knowledge_base/integrated_v1'
        xr=pd.read_csv(kb/'gene_xref.tsv',sep='\t',dtype=str)
        gp=pd.read_csv(kb/'edges_gene_pathway_leaf.tsv',sep='\t',dtype=str)
        summarize(out,f,xr.drop_duplicates('ensembl_gene_id').set_index('ensembl_gene_id').gene_symbol.to_dict(),
                  gp.drop_duplicates('reactome_pathway_id').set_index('reactome_pathway_id').pathway_name.to_dict())
    else:analyze(a)
