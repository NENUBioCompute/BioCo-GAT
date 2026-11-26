"""Region-traced CpG enrichment and KEGG--Reactome gene-set comparison.

Primary inference: region-score permutation null, keeping CpG memberships fixed.
This is NOT independent CpG attribution and does NOT run missMethyl.
"""
from pathlib import Path
from collections import defaultdict
import json,hashlib,sys,html,zipfile,warnings,joblib,os
import numpy as np,pandas as pd
from scipy import sparse
from scipy.stats import hypergeom,beta
from sklearn.metrics import pairwise_distances
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch

ROOT=Path(__file__).resolve().parents[1];BASE=Path(__file__).resolve().parent
OUT=Path(os.environ.get('BIOCO_KEGG_OUTPUT',str(BASE/'kegg_analysis_new')));CACHE=Path(os.environ.get('BIOCO_KEGG_CACHE',str(BASE/'kegg_analysis/cache')));T=OUT/'tables';FIG=OUT/'figures'
DATA=Path(os.environ.get('BIOCO_DATA',str(ROOT/'datasets/adni_labels_20261102/bioco_portable')))
INTERPRETATION=Path(os.environ.get('BIOCO_INTERPRETATION',str(BASE/'results_adni_labels_20261102')))
RUN=Path(os.environ.get('BIOCO_RUN',str(ROOT/'runs/adni_labels_20261102/main')))
sys.path.insert(0,str(BASE));from run import fdr
SEED=20261101;PERM=int(os.environ.get('BIOCO_KEGG_PERMUTATIONS','10000'));PRIMARY_N=500

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def prepare():
    names=np.load(DATA/'region_names.npy')
    # Use the code project's 372594-probe annotation, not the older 02_common universe.
    path=Path(os.environ.get('BIOCO_CPG_ANNOTATION',str(ROOT/'server/resources/nodes_cpg.tsv')))
    nodes=pd.read_csv(path,sep='\t',low_memory=False)
    regions=defaultdict(set);cpgsymbols=defaultdict(set)
    for row in nodes.itertuples(index=False):
        sy=str(row.gene_symbols_raw).split(';');gr=str(row.gene_groups_raw).split(';')
        if len(sy)!=len(gr):continue
        for symbol,group in zip(sy,gr):
            if symbol in ['nan','','NA'] or group not in ['TSS200','TSS1500',"5'UTR",'1stExon','Body',"3'UTR"]:continue
            name=symbol+'|'+('promoter' if group in ['TSS200','TSS1500',"5'UTR",'1stExon'] else 'body')
            regions[name].add(row.cpg_id);cpgsymbols[row.cpg_id].add(symbol)
    valid={k for k,v in regions.items() if len(v)>=2}
    audit=dict(annotation_path=str(path),annotation_sha256=sha(path),annotation_n_cpg=len(nodes),
        model_regions=len(names),reconstructed_regions=len(valid),missing_regions=sorted(set(names)-valid),extra_regions=sorted(valid-set(names)))
    (OUT/'mapping_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print('Mapping audit:',{k:v for k,v in audit.items() if k not in ['missing_regions','extra_regions']},'missing',len(audit['missing_regions']),'extra',len(audit['extra_regions']),flush=True)
    # A schema-exact region reconstruction is required; it still does not prove per-patient CpG means.
    assert not audit['missing_regions'] and not audit['extra_regions'],'Annotation does not reconstruct model region schema'
    ranks=pd.read_csv(INTERPRETATION/'tables/node_rankings_by_cohort.csv');ranks=ranks[ranks.tier.eq('region')]
    regnames=sorted(ranks.id.unique());size=np.array([len(regions[r]) for r in regnames])
    cpgs=sorted(set().union(*(regions[r] for r in regnames)));clook={c:i for i,c in enumerate(cpgs)}
    cr=[];rr=[]
    for j,r in enumerate(regnames):
        for c in regions[r]:cr.append(clook[c]);rr.append(j)
    M=sparse.csr_matrix((1/size[np.array(rr)],(cr,rr)),shape=(len(cpgs),len(regnames)))
    # Official KEGG gene names/synonyms; ambiguous aliases are excluded.
    aliases=defaultdict(set);canonical={}
    for line in (CACHE/'genes.tsv').read_text(encoding='utf-8').splitlines():
        fields=line.split('\t');gid=fields[0].removeprefix('hsa:');desc=fields[-1]
        if ';' not in desc:continue
        sy=desc.split(';',1)[0].split(', ');canonical[gid]=sy[0]
        for symbol in sy:aliases[symbol].add(gid)
    mapping={s:next(iter(v)) for s,v in aliases.items() if len(v)==1}
    paths={line.split('\t')[0]:line.split('\t')[1].replace(' - Homo sapiens (human)','') for line in (CACHE/'pathways.tsv').read_text().splitlines()}
    ksets=defaultdict(set)
    for line in (CACHE/'gene_pathway.tsv').read_text().splitlines():
        g,p=line.split('\t');ksets[p.removeprefix('path:')].add(g.removeprefix('hsa:'))
    allkgenes=set().union(*ksets.values())
    mapped={c:set().union(*(aliases.get(s,set()) if len(aliases.get(s,set()))==1 else set() for s in cpgsymbols[c]))&allkgenes for c in cpgs}
    genes=sorted(set().union(*mapped.values()));glook={g:i for i,g in enumerate(genes)}
    r=[];c=[]
    for i,cp in enumerate(cpgs):
        for g in mapped[cp]:r.append(glook[g]);c.append(i)
    G=sparse.csr_matrix((np.ones(len(r),np.int16),(r,c)),shape=(len(genes),len(cpgs)))
    kp=sorted(p for p in paths if 5<=len(ksets[p]&set(genes))<=500)
    H=np.array([[g in ksets[p] for g in genes] for p in kp],dtype=np.int16)
    pd.DataFrame([dict(cpg=cp,genes=';'.join(sorted(cpgsymbols[cp])),kegg_gene_ids=';'.join(sorted(mapped[cp]))) for cp in cpgs]).to_csv(T/'cpg_background_annotation.csv',index=False)
    memberships=pd.DataFrame({'cpg':[cpgs[i] for i in cr],'region':[regnames[j] for j in rr]})
    memberships.to_csv(T/'verified_schema_cpg_region_memberships.csv',index=False)
    scores={}
    external_cohorts=[co for co in ['ADNI','GSE144858'] if ranks.cohort.eq(co).any()]
    for name,cohorts in [('both_external',['ADNI','GSE144858']),('GSE144858_only',['GSE144858']),('ADNI_only',['ADNI']),('source_validation',['GSE153712'])]:
        if not ranks.cohort.isin(cohorts).any():continue
        scores[name]=ranks[ranks.cohort.isin(cohorts)].groupby('id').importance.mean().reindex(regnames).to_numpy()
    # Coarse structural matching: region type, CpG count and pathway degree.
    kb=DATA/'work/relational_multiscale_complete/knowledge_base/integrated_v1'
    xr=pd.read_csv(kb/'gene_xref.tsv',sep='\t',dtype=str);xr=xr[xr.symbol_to_ensembl_ambiguous.str.lower().eq('false')]
    sym2ens=xr.drop_duplicates('gene_symbol').set_index('gene_symbol').ensembl_gene_id.to_dict()
    gp=pd.read_csv(kb/'edges_gene_pathway_leaf.tsv',sep='\t',dtype=str);gp=gp[gp.species.eq('Homo sapiens')].drop_duplicates(['ensembl_id','reactome_pathway_id'])
    degree=gp.groupby('ensembl_id').size().to_dict();deg=np.array([degree.get(sym2ens.get(r.split('|')[0]),0) for r in regnames])
    strata=defaultdict(list)
    for j,name in enumerate(regnames):strata[(name.rsplit('|',1)[1],int(np.digitize(size[j],[4,10,25])),int(deg[j]>0))].append(j)
    blocks=[np.array(v) for v in strata.values()]
    audit.update(n_eligible_regions=len(regnames),n_background_cpg=len(cpgs),n_cpg_with_kegg_gene=sum(bool(mapped[c]) for c in cpgs),
        n_background_kegg_genes=len(genes),n_tested_kegg_paths=len(kp),stratum_sizes=[len(x) for x in blocks])
    ens2sym=defaultdict(set)
    for sym,ens in sym2ens.items():ens2sym[ens].add(sym)
    connected=defaultdict(set)
    sys.path.insert(0,str(ROOT/'bioco_comparison/vendor'))
    for seed in [0,17,42,123,666]:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');bundle=joblib.load(RUN/f'bioco_gat/seed_{seed}/model.joblib')
        graph=bundle['graph']
        for gi,pi in graph['gp'].T:
            for sym in ens2sym.get(graph['genes'][gi],set()):
                if sym in mapping:connected[graph['paths'][pi]].add(mapping[sym])
    return dict(audit=audit,regions=regnames,cpgs=cpgs,M=M,G=G,genes=genes,H=H,kp=kp,ksets=ksets,paths=paths,canonical=canonical,
        scores=scores,external_cohorts=external_cohorts,blocks=blocks,gp=gp,sym2ens=sym2ens,mapping=mapping,memberships=memberships,connected=connected)

def selected(score,n,G):
    # Stable deterministic tie policy, identical for observed and permutation samples.
    n=min(int(n),len(score))
    if n==0:order=np.empty(0,dtype=int)
    else:
        boundary=np.partition(score,len(score)-n)[len(score)-n]
        higher=np.flatnonzero(score>boundary);ties=np.flatnonzero(score==boundary)[:n-len(higher)]
        selected=np.concatenate([higher,ties]);order=selected[np.lexsort((selected,-score[selected]))]
    hit=np.asarray(G[:,order].sum(1)).ravel()>0
    return order,hit

def enrich(d,cohort,n,nperm):
    M,G,H=d['M'],d['G'],d['H'];weights=d['scores'][cohort];score=M@weights
    order,hit=selected(score,n,G);K=int(hit.sum());U=len(hit);counts=H@hit.astype(np.int16);sizes=H.sum(1)
    p=hypergeom.sf(counts-1,U,sizes,K)
    rng=np.random.default_rng(SEED+n)
    greater=np.zeros(len(p),int);foldsum=np.zeros(len(p));nullcounts=np.zeros((nperm,len(p)),np.uint16)
    for b in range(nperm):
        w=weights.copy()
        for ids in d['blocks']:w[ids]=weights[rng.permutation(ids)]
        oo,hh=selected(M@w,n,G);kk=int(hh.sum());cnt=H@hh.astype(np.int16)
        nullp=hypergeom.sf(cnt-1,U,sizes,kk)
        greater+=nullp<=p*(1+1e-12);nullcounts[b]=cnt
        if (b+1)%2500==0:print(cohort,n,'permutations',b+1,flush=True)
    emp=(greater+1)/(nperm+1);rows=[]
    for j,path in enumerate(d['kp']):
        overlap=[d['genes'][i] for i in np.flatnonzero(hit&(H[j]>0))]
        symbols=[d['canonical'].get(g,g) for g in overlap]
        rows.append(dict(analysis=cohort,top_cpg=n,kegg_id=path,kegg_name=d['paths'][path],background_genes=U,selected_genes=K,
            pathway_genes_in_background=int(sizes[j]),hit_genes=int(counts[j]),fold_enrichment=float((counts[j]/K)/(sizes[j]/U)),
            ora_p=float(p[j]),permutation_p=float(emp[j]),null_hits_mean=float(nullcounts[:,j].mean()),
            null_hits_q025=float(np.quantile(nullcounts[:,j],.025)),null_hits_q975=float(np.quantile(nullcounts[:,j],.975)),
            hit_gene_ids=';'.join(overlap),hit_genes_symbols=';'.join(symbols)))
    table=pd.DataFrame(rows);table['ora_q']=fdr(table.ora_p);table['permutation_q']=fdr(table.permutation_p)
    table=table.sort_values(['permutation_q','ora_q','fold_enrichment'],ascending=[True,True,False]);table.to_csv(T/f'kegg_{cohort}_top{n}.csv',index=False)
    cp=pd.DataFrame({'cpg':np.array(d['cpgs'])[order],'region_traced_score':score[order]});cp.to_csv(T/f'cpg_{cohort}_top{n}.csv',index=False)
    return table,cp,hit

def compare(d,table,cohort,hit):
    nr=pd.read_csv(INTERPRETATION/'tables/node_rankings_by_cohort.csv');coh=['ADNI','GSE144858'] if cohort=='both_external' else [cohort.replace('_only','')]
    mr=nr[nr.tier.eq('pathway')&nr.cohort.isin(coh)].groupby(['id','name'],as_index=False).agg(importance=('importance','mean'),selected_seeds=('selected_seeds','max')).sort_values('importance',ascending=False)
    mr.to_csv(T/f'model_pathway_rankings_{cohort}.csv',index=False);top=mr.head(20)
    ens2sym=defaultdict(set)
    for sym,ens in d['sym2ens'].items():ens2sym[ens].add(sym)
    reactsets={}
    for pid in top.id:
        enss=set(d['gp'][d['gp'].reactome_pathway_id.eq(pid)].ensembl_id)
        sy=set().union(*(ens2sym.get(e,set()) for e in enss))
        reactsets[pid]={d['mapping'][s] for s in sy if s in d['mapping']}
    universe=set(d['genes']);selectedgenes={d['genes'][i] for i in np.flatnonzero(hit)};rows=[]
    for k in table.itertuples():
        a=d['ksets'][k.kegg_id]
        for r in top.itertuples():
            b=reactsets[r.id];inter=a&b;aa=a&universe;bb=b&universe;ii=aa&bb
            rows.append(dict(kegg_id=k.kegg_id,kegg_name=k.kegg_name,kegg_ora_q=k.ora_q,kegg_permutation_q=k.permutation_q,
                model_reactome_id=r.id,model_pathway=r.name,model_rank=int(np.flatnonzero(top.id.to_numpy()==r.id)[0]+1),model_importance=r.importance,selected_seeds=r.selected_seeds,
                full_intersection=len(inter),full_jaccard=len(inter)/max(len(a|b),1),full_overlap_coefficient=len(inter)/max(min(len(a),len(b)),1),
                background_intersection=len(ii),background_overlap_p=float(hypergeom.sf(len(ii)-1,len(universe),len(aa),len(bb))) if aa and bb else 1.,
                shared_candidate_genes=';'.join(sorted(d['canonical'].get(g,g) for g in inter&selectedgenes)),
                n_connected_model_genes=len(d['connected'].get(r.id,set())),
                shared_connected_candidate_genes=';'.join(sorted(d['canonical'].get(g,g) for g in a&d['connected'].get(r.id,set())&selectedgenes)),
                shared_genes=';'.join(sorted(d['canonical'].get(g,g) for g in inter))))
    ct=pd.DataFrame(rows);ct['background_overlap_q']=fdr(ct.background_overlap_p)
    ct.to_csv(T/f'kegg_vs_model_{cohort}.csv',index=False)
    pd.DataFrame([dict(reactome_id=p,kegg_gene_ids=';'.join(sorted(v)),n_mapped_genes=len(v)) for p,v in reactsets.items()]).to_csv(T/f'reactome_gene_sets_{cohort}.csv',index=False)
    return ct,mr

def figures(d,tab,ct,mr,sensitivity):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,name):
        fig.savefig(FIG/f'{name}.png',dpi=180,bbox_inches='tight');fig.savefig(FIG/f'{name}.svg',bbox_inches='tight');plt.close(fig)
    top=tab.head(20).iloc[::-1];fig,ax=plt.subplots(figsize=(13,9))
    sc=ax.scatter(top.fold_enrichment,range(len(top)),s=top.hit_genes*12,c=-np.log10(top.permutation_q.clip(lower=1e-12)),cmap='viridis',edgecolor='white')
    ax.set_yticks(range(len(top)),top.kegg_name);ax.set_xlabel('Fold enrichment over eligible-gene background');ax.set_title('Region-traced top 500 CpGs: KEGG enrichment')
    fig.colorbar(sc,ax=ax,label='-log10(structure-matched permutation FDR)');fig.tight_layout();save(fig,'01_kegg_enrichment')
    kp=tab.head(20).kegg_id.tolist();rp=mr.head(15).id.tolist()
    mat=ct.pivot(index='kegg_id',columns='model_reactome_id',values='full_overlap_coefficient').reindex(index=kp,columns=rp)
    fig,ax=plt.subplots(figsize=(16,12));im=ax.imshow(mat,aspect='auto',vmin=0,vmax=1,cmap='YlGnBu')
    ax.set_yticks(range(len(kp)),[d['paths'][p] for p in kp]);mnames=mr.set_index('id')['name'].to_dict()
    ax.set_xticks(range(len(rp)),[mnames[p][:57] for p in rp],rotation=65,ha='right',fontsize=8)
    for i,k in enumerate(kp):
        for j,r in enumerate(rp):
            row=ct[ct.kegg_id.eq(k)&ct.model_reactome_id.eq(r)].iloc[0]
            if mat.iloc[i,j]>=.15:ax.text(j,i,f'{mat.iloc[i,j]:.2f}',ha='center',va='center',fontsize=7,color='white' if mat.iloc[i,j]>.6 else 'black')
    fig.colorbar(im,ax=ax,label='Shared genes / size of smaller full pathway');fig.tight_layout();save(fig,'02_kegg_reactome_overlap')
    # Shared candidate genes, not just full database pathway similarity.
    sub=ct[ct.kegg_id.isin(kp[:12])&ct.model_reactome_id.isin(rp[:10])].copy()
    sub['n_shared_candidates']=sub.shared_connected_candidate_genes.fillna('').map(lambda s:len(s.split(';')) if s else 0)
    sub=sub[sub.n_shared_candidates>0].nlargest(35,'n_shared_candidates')
    links=[]
    for row in sub.itertuples():
        for gene in str(row.shared_connected_candidate_genes).split(';'):
            links.extend([('KEGG::'+row.kegg_id,'GENE::'+gene),('GENE::'+gene,'MODEL::'+row.model_reactome_id)])
    links=sorted(set(links));groups=[sorted({a for a,b in links if a.startswith('KEGG::')}),sorted({n for a,b in links for n in [a,b] if n.startswith('GENE::')}),sorted({b for a,b in links if b.startswith('MODEL::')})]
    pos={n:(j,1-i/max(len(g)-1,1)) for j,g in enumerate(groups) for i,n in enumerate(g)}
    fig,ax=plt.subplots(figsize=(20,14));colors=['#299f9a','#df9d37','#a35aa8']
    for a,b in links:
        x,y=pos[a];xx,yy=pos[b];p=MPath([(x,y),(x+.45,y),(xx-.45,yy),(xx,yy)],[MPath.MOVETO,MPath.CURVE4,MPath.CURVE4,MPath.CURVE4]);ax.add_patch(PathPatch(p,fill=False,color='#9baac0',alpha=.45,lw=.8))
    for j,g in enumerate(groups):
        for n in g:
            x,y=pos[n];ax.scatter(x,y,s=45,color=colors[j]);pid=n.split('::',1)[1];name=d['paths'].get(pid,mnames.get(pid,pid));ax.text(x+.025,y,name[:65],va='center',fontsize=7)
        ax.text(j,1.05,['Enriched/ranked KEGG','Shared candidate genes','High-contribution model Reactome'][j],fontsize=13)
    ax.set_xlim(-.1,3.0);ax.set_ylim(-.04,1.1);ax.axis('off');save(fig,'03_shared_gene_network')
    ss=[]
    for name,t in sensitivity.items():
        ss.append(dict(analysis=name,n_ora_fdr=int((t.ora_q<.05).sum()),n_permutation_fdr=int((t.permutation_q<.05).sum())))
    pd.DataFrame(ss).to_csv(T/'sensitivity_summary.csv',index=False)
    keys=[name for name in sensitivity];alltop=list(dict.fromkeys([p for t in sensitivity.values() for p in t.head(10).kegg_id]))[:35]
    v=np.array([[-np.log10(sensitivity[k].set_index('kegg_id').loc[p,'permutation_q']) for k in keys] for p in alltop])
    fig,ax=plt.subplots(figsize=(11,12));im=ax.imshow(v,aspect='auto',cmap='magma_r',vmin=0);ax.set_xticks(range(len(keys)),keys,rotation=35,ha='right');ax.set_yticks(range(len(alltop)),[d['paths'][p] for p in alltop]);fig.colorbar(im,ax=ax,label='-log10(permutation FDR)');fig.tight_layout();save(fig,'04_sensitivity')

def report(d,table,ct,mr,sensitivity):
    sig=table[table.permutation_q<.05];ora=table[table.ora_q<.05]
    evidence=ct[ct.kegg_permutation_q.lt(.05)&ct.shared_connected_candidate_genes.fillna('').ne('')].copy()
    evidence.to_csv(T/'significant_kegg_with_model_shared_genes.csv',index=False)
    ranked_overlap=ct[ct.kegg_id.isin(table.head(20).kegg_id)&ct.shared_connected_candidate_genes.fillna('').ne('')].copy()
    ranked_overlap.to_csv(T/'ranked_top20_kegg_with_model_shared_genes.csv',index=False)
    combined=pd.concat([t.assign(analysis_key=k) for k,t in sensitivity.items()],ignore_index=True)
    combined['exploratory_all_analyses_q']=fdr(combined.permutation_p)
    # Precision intervals describe Monte Carlo tail estimation, not patient effect uncertainty.
    successes=np.rint(combined.permutation_p*(PERM+1)-1).astype(int)
    combined['permutation_mc_p_ci_low']=[0. if k==0 else beta.ppf(.025,k,PERM-k+1) for k in successes]
    combined['permutation_mc_p_ci_high']=[1. if k==PERM else beta.ppf(.975,k+1,PERM-k) for k in successes]
    combined.to_csv(T/'all_analyses_with_global_fdr_and_mc_precision.csv',index=False)
    gse=combined[combined.analysis_key.eq('GSE144858_only_top500')&combined.permutation_q.lt(.05)]
    summary_gse=gse[['kegg_id','kegg_name','ora_q','permutation_q','exploratory_all_analyses_q','permutation_mc_p_ci_low','permutation_mc_p_ci_high']]
    summary={'top_cpg':PRIMARY_N,'n_permutations':PERM,'n_kegg_ora_fdr05':len(ora),'n_kegg_permutation_fdr05':len(sig),
        'n_model_paths_top20_with_shared_candidates':int(evidence.model_reactome_id.nunique()),
        'n_significant_kegg_with_model_shared_candidates':int(evidence.kegg_id.nunique()),'audit':d['audit'],
        'n_ranked_top20_kegg_with_model_shared_candidates':int(ranked_overlap.kegg_id.nunique()),
        'n_model_top20_paths_overlapping_ranked_kegg':int(ranked_overlap.model_reactome_id.nunique()),
        'GSE144858_only_significant_by_conditional_method':summary_gse.to_dict('records'),
        'top_kegg':table.head(12).to_dict('records')}
    (OUT/'findings.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    methods=dict(primary='both_external_top500',external_cohorts=d['external_cohorts'],analysis_keys=list(sensitivity),background=f"CpGs annotating any of the {len(d['regions'])} union of model-selected regions; all KEGG-annotated genes linked to these CpGs",
        cpg_score='sum(region mean absolute IG / reconstructed CpG membership count)',
        threshold_policy='Top500 primary; top200/top1000 and GSE144858-only/ADNI-only/source-validation sensitivity; lexicographic ties',
        null='Permute region contribution scores within region type x CpG-count bins [<=4,5-10,11-25,>25] x any Reactome membership; memberships and gene aliases fixed. Re-score all CpGs and re-select topN each iteration.',
        statistic='negative log hypergeometric tail conditional on selected unique KEGG gene count; empirical >= tail with plus-one correction; BH across all tested KEGG pathways per analysis',
        multiple_analysis_note='Primary family fixed in advance; separate per-analysis FDR for sensitivity is exploratory. Combined BH over all declared analyses and exact binomial Monte Carlo tail precision intervals are also provided. A significance crossing near .05 in a sensitivity analysis is not independent confirmation.',
        not_run='missMethyl/gometh is not part of this pipeline. Structural permutation is a custom conditional enrichment test, not an equivalent implementation.',
        limitations=['No independent per-CpG IG or per-patient methylation was available; all CpG claims are region-traced.',
        'Region schema exactly reconstructed, but raw per-patient region means and exact upstream membership manifest are not verified.',
        'Clinical context contributions not part of this gene enrichment.',
        'KEGG--Reactome shared genes test annotation consistency, not independent validation, functional activation, or causality.',
        'Permutation accounts for specified regional strata, not every graph-degree, multi-gene or CpG correlation bias.',
        'Primary uses the declared external cohorts. Single-cohort summaries are exploratory and are not independent replication.'])
    (OUT/'methods.json').write_text(json.dumps(methods,ensure_ascii=False,indent=2),encoding='utf-8')
    md=['# 高贡献区域追溯CpG的KEGG富集与模型通路比较','',
        f"重建注释背景：{d['audit']['n_background_cpg']}枚CpG，{d['audit']['n_background_kegg_genes']}个KEGG背景基因；主分析取前500枚CpG。",'',
        f'共检验{len(table)}条KEGG通路；普通ORA FDR<0.05有{len(ora)}条；区域结构匹配置换FDR<0.05有{len(sig)}条。',
        f'置换显著KEGG中，有{evidence.kegg_id.nunique()}条与模型前20通路共享候选基因，涉及{evidence.model_reactome_id.nunique()}条模型通路。','',
        f'描述性对照：KEGG排名前20中有{ranked_overlap.kegg_id.nunique()}条与模型前20中的{ranked_overlap.model_reactome_id.nunique()}条通路共享实际入模候选基因；该结果不要求富集显著，不能当作显著性证据。','',
        '旧报告使用了另一版本公共探针集合，得到6119枚候选；本分析改用代码工程372594探针注释，并要求完整重建模型33502个区域名称。两版CpG列表不能混用。','',
        'CpG得分是区域贡献按成员均分后累加，不是独立CpG归因。普通ORA作为参照，主推断采用区域结构匹配置换。重叠是成员基因一致性，不是KEGG与Reactome通路严格等价，更不是通路激活或AD因果机制证据。','',
        '详见report.html、methods.json和tables中的完整结果。']
    (OUT/'REPORT_CN.md').write_text('\n'.join(md),encoding='utf-8')
    (OUT/'README_CN.md').write_text('''# 使用说明

直接打开 report.html 查看完整结果；图表可在 figures 中以PNG或SVG使用，完整统计在 tables 中。

复现代码位于原项目 bioco_interpretation/kegg_analysis.py、kegg_fetch.py。需要在原项目目录运行，保留原始模型、区域输入包、知识库和先前解释结果；压缩包不重复包含患者矩阵或模型权重。代码依赖NumPy、pandas、SciPy、scikit-learn、matplotlib、joblib以及读取原模型所需环境。

先运行 python bioco_interpretation/kegg_fetch.py 获取官方公开注释，再运行 python bioco_interpretation/kegg_analysis.py。已生成的富集表会被复用；改变置换次数、筛选规则或注释时应使用新输出目录，不能复用旧缓存。

CpG分数来自区域追溯；普通ORA、结构匹配置换和跨数据库基因重叠回答不同问题，必须分别阅读。ANALYSIS_PLAN_CN.md和methods.json说明固定主分析与敏感性分析。所有数据库数据只用于本地分析，没有上传患者数据。
''',encoding='utf-8')
    displays=['kegg_id','kegg_name','hit_genes','fold_enrichment','ora_q','permutation_q','hit_genes_symbols']
    cards=''
    for fn,title,desc in [('01_kegg_enrichment','KEGG富集','点大小为命中基因数；颜色为结构匹配置换FDR。未显著的结果保留显示，不把排名当显著性。'),
        ('02_kegg_reactome_overlap','KEGG与模型Reactome的成员重叠','完整数据库基因集合的覆盖系数；高覆盖可能是上下级关系，不代表通路等价或病例中的共激活。'),
        ('03_shared_gene_network','由候选基因连接的通路网络','只显示富集排名前列KEGG与高贡献模型通路间实际共享的候选基因；不要求所有展示通路显著。'),
        ('04_sensitivity','阈值和队列敏感性','主分析使用本批次提供的外部队列；不同TopN及队列分层结果为探索性分析。')]:
        cards+=f'<section><h2>{title}</h2><p>{desc}</p><a href="figures/{fn}.svg">下载SVG</a><img src="figures/{fn}.png"></section>'
    ev=evidence.sort_values(['kegg_permutation_q','full_overlap_coefficient'],ascending=[True,False]).head(30)
    described=ranked_overlap.sort_values(['model_rank','kegg_permutation_q']).groupby('model_reactome_id',sort=False).head(3)
    cp_table=pd.read_csv(T/'cpg_both_external_top500.csv').head(20)
    h=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>CpG KEGG与模型通路比较</title>
    <style>body{{font:15px/1.8 system-ui,"Microsoft YaHei";margin:0;background:#edf2f6;color:#20374b}}header{{padding:35px 5%;background:#183a55;color:white}}section{{max-width:1400px;padding:25px;margin:22px auto;background:white;border-radius:12px;overflow:auto}}img{{width:100%;display:block}}table{{border-collapse:collapse;font-size:12px}}td,th{{padding:8px;border-bottom:1px solid #ddd}}p,li{{max-width:1200px}}a{{color:#1677a8}}</style>
    <header><h1>区域追溯CpG：KEGG富集与模型Reactome通路对照</h1><p>Top500主分析 · 10,000次结构匹配置换 · 5种子冻结模型</p></header>
    <section><h2>主要结果</h2><p>{html.escape(' '.join(md[2:11]))}</p><p><strong>本分析不包含独立逐CpG归因。普通超几何检验显著不一定通过结构匹配置换；结果以两种FDR并列呈现。</strong></p>
    <p>此前6119枚CpG列表来自不完整的旧版公共探针背景；本次重新核对并生成完整的区域追溯背景，两版列表不能混用。</p><p><a href="REPORT_CN.md">中文摘要</a> · <a href="methods.json">完整方法与限制</a> · <a href="tables/kegg_both_external_top500.csv">完整KEGG结果</a> · <a href="tables/kegg_vs_model_both_external.csv">完整通路对照</a></p></section>
    <section><h2>前20枚区域追溯CpG候选</h2><p>候选按区域分配分数排序，并非独立CpG归因。<a href="tables/cpg_both_external_top500.csv">下载全部500枚候选与注释</a></p>{cp_table.to_html(index=False,float_format=lambda x:f'{x:.5g}')}</section>
    <section><h2>主分析KEGG排名前25</h2>{table.head(25)[displays].to_html(index=False,float_format=lambda x:f'{x:.4g}')}</section>
    <section><h2>置换显著KEGG与高贡献模型通路的候选基因交集</h2><p>候选交集进一步限制为五个冻结模型中实际连接该通路的基因，不把数据库中的未入模成员算作模型证据。有交集只说明功能一致性，不代表独立验证或因果关系。</p>{ev[['kegg_name','kegg_permutation_q','model_pathway','model_rank','full_overlap_coefficient','shared_connected_candidate_genes']].to_html(index=False,float_format=lambda x:f'{x:.4g}')}</section>
    <section><h2>描述性重叠：不要求KEGG富集显著</h2><p>下表展示排名靠前KEGG与模型通路的实际共同候选基因。GNB2、GNG13、ITPR3等可重复出现在多个信号通路中，因此多个通路重叠并非多份独立证据。特别不能由这些共享基因直接推断GLP1特异机制。</p>{described[['kegg_name','kegg_permutation_q','model_pathway','model_rank','shared_connected_candidate_genes']].to_html(index=False,float_format=lambda x:f'{x:.4g}')}</section>
    <section><h2>GSE144858 队列结果</h2><p>仅GSE144858的每分析FDR结果如下。它与主分析、普通ORA和全部分析联合校正应一起解读；接近0.05的结果还存在Monte Carlo误差，不能选择性将其称为稳定显著发现。区间是置换尾概率估计精度，不是患者效应区间。</p>{summary_gse.to_html(index=False,float_format=lambda x:f'{x:.5g}')}<p><a href="tables/all_analyses_with_global_fdr_and_mc_precision.csv">全部敏感性结果、联合校正和置换精度区间</a></p></section>
    {cards}<section><h2>方法与解释边界</h2><pre style="white-space:pre-wrap">{html.escape(json.dumps(methods,ensure_ascii=False,indent=2))}</pre>
    <p>数据：<a href="https://www.kegg.jp/kegg/rest/keggapi.html">KEGG官方API</a>；方法背景：<a href="https://www.bioconductor.org/packages/release/bioc/vignettes/missMethyl/inst/doc/missMethyl.html">missMethyl探针偏倚说明</a>。本分析没有运行missMethyl。</p></section></html>'''
    (OUT/'report.html').write_text(h,encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['top_kegg','audit']},ensure_ascii=False),flush=True)

def main():
    for p in [T,FIG]:p.mkdir(parents=True,exist_ok=True)
    d=prepare();(OUT/'mapping_audit.json').write_text(json.dumps(d['audit'],indent=2),encoding='utf-8')
    sensitivity={};primary=None
    for cohort,n,np_ in [('both_external',500,PERM),('both_external',200,PERM),('both_external',1000,PERM),
                         ('GSE144858_only',500,PERM),('ADNI_only',500,PERM),('source_validation',500,PERM)]:
        if cohort not in d['scores']:continue
        path=T/f'kegg_{cohort}_top{n}.csv'
        if path.exists():
            tab=pd.read_csv(path);cp=pd.read_csv(T/f'cpg_{cohort}_top{n}.csv');_,hit=selected(d['M']@d['scores'][cohort],n,d['G'])
        else:tab,cp,hit=enrich(d,cohort,n,np_)
        sensitivity[f'{cohort}_top{n}']=tab
        if n==500 and cohort in ['both_external','GSE144858_only']:
            ct,mr=compare(d,tab,cohort,hit)
            if cohort=='both_external':primary=(tab,ct,mr)
    annotations=pd.read_csv(T/'cpg_background_annotation.csv')
    regions=d['memberships'].groupby('cpg').region.agg(lambda x:';'.join(sorted(set(x)))).rename('model_regions')
    for path in T.glob('cpg_*_top*.csv'):
        cp=pd.read_csv(path)[['cpg','region_traced_score']].merge(annotations,on='cpg',validate='one_to_one').merge(regions,on='cpg',validate='one_to_one')
        cp.to_csv(path,index=False)
    tab,ct,mr=primary;figures(d,tab,ct,mr,sensitivity);report(d,tab,ct,mr,sensitivity)
    manifest={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='MANIFEST.json'}
    (OUT/'MANIFEST.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')

if __name__=='__main__':main()
