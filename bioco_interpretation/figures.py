"""Publication-size static figures and a self-contained offline interactive report."""
from pathlib import Path
import json,html
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MPath
from scipy.cluster.hierarchy import linkage,leaves_list
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

COL={'region':'#27a6a4','gene':'#527bd1','pathway':'#ab65af','clinical':'#e39a37','cpg':'#80939c'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})

def build(out,f,s,r,e,mats,acts):
    if not f.cohort.eq('ADNI').any():
        from public_figures import build as public_build
        return public_build(out,f,s,r,e,mats,acts)
    figdir=out/'figures';figdir.mkdir(exist_ok=True);cards=[];counter=0
    def label(n):
        hit=s[s.id.eq(n)]
        if len(hit):return str(hit.iloc[0]['name'])
        return str(n)
    def short(n,k=47):
        t=label(n);return t if len(t)<=k else t[:k-1]+'…'
    def save(fig,key,title,note):
        fig.savefig(figdir/f'{key}.png',dpi=200,bbox_inches='tight');fig.savefig(figdir/f'{key}.svg',bbox_inches='tight');plt.close(fig)
        cards.append(f'<section><h2>{title}</h2><p>{note}</p><a href="figures/{key}.svg">矢量 SVG</a><img src="figures/{key}.png"></section>')
    def interactive(fig,key,title,note):
        fig.update_layout(template='plotly_white',font=dict(family='Arial',size=12),margin=dict(l=30,r=30,t=40,b=35))
        keyid='plot_'+key
        (figdir/f'{key}.html').write_text(fig.to_html(full_html=True,include_plotlyjs=True),encoding='utf-8')
        payload=fig.to_json()
        cards.append(f'<section><h2>{title}</h2><p>{note}</p><div id="{keyid}" class="plot"></div><script>let d_{key}={payload};Plotly.newPlot("{keyid}",d_{key}.data,d_{key}.layout,{{responsive:true}});</script></section>')
    # 1 node importance, independently scaled panels; not additive across hierarchies.
    fig,axs=plt.subplots(2,2,figsize=(17,13))
    for ax,tier in zip(axs.flat,['region','gene','pathway','clinical']):
        top=s[s.tier.eq(tier)].nlargest(15,'importance').iloc[::-1]
        ax.barh(range(len(top)),top.importance,color=COL[tier]);ax.set_yticks(range(len(top)),[short(n) for n in top.id]);ax.set_title(tier.capitalize())
        ax.set_xlabel('Mean |logit contribution| (equal external-cohort weight)')
    fig.tight_layout(w_pad=4)
    save(fig,'01_importance','01 · 哪些节点最影响模型输出','区域／临床：联合积分梯度；基因／通路：精确直接读出贡献。各层含义不同，不能跨层相加。未入选的种子按零贡献计入五种子平均。')
    # 2 exact branch dominance by cohort and class.
    pred=pd.read_csv(out/'tables/predictions.csv');held=pred[pred.phase.ne('train')]
    branch=[]
    for cohort in ['GSE153712','ADNI','GSE144858']:
        for seed in [0,17,42,123,666]:
            ix=f.index[f.cohort.eq(cohort)];z=np.load(out/f'seed_{seed}_gene.npz');ok=z['eligible'][ix];ix=ix[ok]
            pz=np.load(out/f'seed_{seed}_pathway.npz');pp=held[held.seed.eq(seed)&held.cohort.eq(cohort)]
            branch.append(dict(cohort=cohort,seed=seed,clinical=float(pp.clinical_logit.abs().mean()),gene=float(np.abs(z['contribution'][ix].sum(1)).mean()),
                pathway=float(np.abs(pz['contribution'][ix].sum(1)).mean()),methylation=float(pp.delta.abs().mean())))
    bd=pd.DataFrame(branch);bd.to_csv(out/'tables/branch_magnitudes.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(14,5))
    for k,(col,color) in enumerate([('clinical',COL['clinical']),('methylation',COL['region'])]):
        mean=bd.groupby('cohort')[col].mean().reindex(['GSE153712','ADNI','GSE144858']);sd=bd.groupby('cohort')[col].std().reindex(mean.index)
        axs[0].bar(np.arange(3)+k*.35,mean,.35,yerr=sd,color=color,label=col,capsize=3)
    axs[0].set_xticks(np.arange(3)+.175,['Source validation','ADNI','GSE144858']);axs[0].set_ylabel('Mean |branch logit| ± seed SD');axs[0].legend()
    for cohort,color in [('ADNI','#527bd1'),('GSE144858','#ab65af')]:
        pp=held[held.cohort.eq(cohort)].groupby('sample_key').agg(delta=('delta','mean'),cl=('clinical_logit','mean'),label=('label','first'))
        axs[1].scatter(pp.cl,pp.delta,c=np.where(pp.label.eq(1),'#c65361','#527bd1'),s=13,alpha=.55,label=cohort)
    axs[1].axhline(0,c='#aaa',lw=.8);axs[1].axvline(0,c='#aaa',lw=.8);axs[1].set_xlabel('Clinical branch logit');axs[1].set_ylabel('Methylation correction logit');axs[1].set_title('External patients: red AD / blue CN')
    fig.tight_layout()
    save(fig,'02_branches','02 · 临床信号与甲基化修正','两支路在 logit 空间精确相加。幅度比较受截距及正负抵消影响，不等于独立预测能力或因果解释。')
    # 3 cohort-wise activation correlations.
    tops=[]
    for tier,k in [('region',12),('gene',10),('pathway',10),('clinical',7)]:tops.extend(s[s.tier.eq(tier)].nlargest(k,'importance').id.tolist())
    rho=r[r.id.isin(tops)].pivot(index='id',columns='cohort',values='activation_rho').reindex(tops)[['GSE153712','ADNI','GSE144858']]
    q=r[r.id.isin(tops)].pivot(index='id',columns='cohort',values='activation_q').reindex(tops)[rho.columns]
    fig,ax=plt.subplots(figsize=(9,15));im=ax.imshow(rho.to_numpy(),vmin=-1,vmax=1,cmap='RdBu_r',aspect='auto')
    ax.set_yticks(range(len(tops)),[short(n,58) for n in tops]);ax.set_xticks(range(3),['Source validation','ADNI','GSE144858'])
    for i in range(len(tops)):
        for j in range(3):
            val=rho.iloc[i,j];ax.text(j,i,f'{val:.2f}'+('*' if q.iloc[i,j]<.05 else ''),ha='center',va='center',fontsize=9,color='white' if abs(val)>.55 else '#202d3b')
    fig.colorbar(im,ax=ax,label='Spearman rho with AD=1',shrink=.6);fig.tight_layout()
    save(fig,'03_correlation_heatmap','03 · 分类相关性是否跨队列一致','相关对象：区域为标准化模型输入；基因／通路为潜在激活；临床为模型编码。* 为层内、队列内全部可用节点的 BH-FDR<0.05。来源验证结果受选模和预筛选影响。')
    # 4 external patients clustered by contributions (not forced by labels).
    top=s[s.tier.eq('region')].nlargest(35,'importance').id.tolist();ids,values=mats['region'];cols=[ids.index(n) for n in top]
    ix=np.flatnonzero(f.cohort.ne('GSE153712'));a=values[np.ix_(ix,cols)];a=(a-a.mean(0))/np.maximum(a.std(0),1e-8)
    ro=leaves_list(linkage(a,method='ward'));co=leaves_list(linkage(a.T,method='average'))
    fig=plt.figure(figsize=(15,10));grid=fig.add_gridspec(3,1,height_ratios=[.2,.2,8],hspace=.06)
    for k,vec in enumerate([f.iloc[ix].label.to_numpy(),f.iloc[ix].cohort.eq('ADNI').to_numpy().astype(int)]):
        ax=fig.add_subplot(grid[k]);ax.imshow(vec[ro][None],cmap='coolwarm' if k==0 else 'PiYG',aspect='auto');ax.set_yticks([0],['AD/CN' if k==0 else 'Cohort']);ax.set_xticks([])
    ax=fig.add_subplot(grid[2]);im=ax.imshow(a[ro][:,co].T,aspect='auto',cmap='RdBu_r',vmin=-2.5,vmax=2.5)
    ax.set_yticks(range(len(top)),[short(top[j]) for j in co]);ax.set_xlabel('439 external patients; Ward clustering, no label input');fig.colorbar(im,ax=ax,label='Contribution z score',shrink=.6)
    save(fig,'04_patient_cluster','04 · 患者聚类图','外部患者按区域贡献聚类；颜色条仅事后标注诊断和队列。图示特征按贡献筛选，不能据此证明独立诊断分离。')
    # 5 feature-feature correlation within external cohorts; no mixed-cohort correlation.
    features=s[s.tier.eq('region')].nlargest(20,'importance').id.tolist();ids,av=acts['region'];cols=[ids.index(n) for n in features]
    fig,axs=plt.subplots(1,2,figsize=(18,9))
    for ax,cohort in zip(axs,['ADNI','GSE144858']):
        ix=np.flatnonzero(f.cohort.eq(cohort));block=av[np.ix_(ix,cols)]
        valid=np.isfinite(block).all(0)&(np.nanstd(block,axis=0)>1e-8)
        localnames=[name for name,ok in zip(features,valid) if ok]
        corr=pd.DataFrame(block[:,valid]).corr(method='spearman').to_numpy();order=leaves_list(linkage(pdist(corr),method='average'))
        im=ax.imshow(corr[np.ix_(order,order)],cmap='RdBu_r',vmin=-1,vmax=1);ax.set_title(cohort);ax.set_yticks(range(len(localnames)),[short(localnames[j],32) for j in order]);ax.set_xticks(range(len(localnames)),[short(localnames[j],32) for j in order],rotation=90,fontsize=8)
    fig.colorbar(im,ax=axs,shrink=.5,label='Within-cohort Spearman correlation')
    save(fig,'05_feature_cluster','05 · 区域相互相关与模块聚类','分别在两个外部队列计算 Spearman 相关；各队列内恒定或无有效激活值的区域从此图剔除。相关边表示共同变化，不能视为分子之间的物理相互作用。')
    # Build a connected sparse interpretability subgraph.
    topgene=set(s[s.tier.eq('gene')].nlargest(12,'importance').id)
    toppath=set(s[s.tier.eq('pathway')].nlargest(8,'importance').id)
    incoming=e[e.kind.eq('gene_pathway')&e.target.isin(toppath)].sort_values('sensitivity',ascending=False).groupby('target').head(2)
    ge=pd.concat([e[e.kind.eq('gene_pathway')&e.source.isin(topgene)].nlargest(18,'sensitivity'),incoming]).drop_duplicates(['source','target'])
    genes=set(ge.source)|topgene;paths=set(ge.target)
    re=e[e.kind.eq('region_gene')&e.target.isin(genes)].sort_values('sensitivity',ascending=False).groupby('target').head(2)
    regions=set(re.source);network=pd.concat([re,ge]);network.to_csv(out/'tables/display_network_edges.csv',index=False)
    groups=[sorted(regions),sorted(genes),sorted(paths)];poses={n:(j,-i+(len(group)-1)/2) for j,group in enumerate(groups) for i,n in enumerate(group)}
    fig,ax=plt.subplots(figsize=(20,17));mx=network.sensitivity.max()
    for row in network.itertuples():
        x0,y0=poses[row.source];x1,y1=poses[row.target]
        ax.plot([x0,x1],[y0,y1],color='#9aacc1',lw=.5+4*row.sensitivity/max(mx,1e-9),alpha=.5,zorder=1)
    for group,tier in zip(groups,['region','gene','pathway']):
        for n in group:
            x0,y0=poses[n];ax.scatter(x0,y0,s=130,color=COL[tier],zorder=3)
            ax.text(x0+(.04 if tier!='pathway' else -.04),y0,short(n,49),ha='left' if tier!='pathway' else 'right',va='center',fontsize=8)
    for j,tier in enumerate(['Regions','Genes','Reactome pathways']):ax.text(j,max(len(g) for g in groups)/2+1,tier,ha='center',fontsize=15,color=COL[['region','gene','pathway'][j]])
    ax.set_xlim(-.2,2.25);ax.set_ylim(-max(len(g) for g in groups)/2-1,max(len(g) for g in groups)/2+3);ax.axis('off')
    save(fig,'06_network','06 · 区域—基因—通路节点与边网络','显示高贡献基因、通路及部分实际相邻节点；线宽为 |消息×梯度| 局部敏感度。缺乏通路映射的高贡献基因保留为无下游边节点。边来自模型注释拓扑，非实验确认的物理相互作用。完整边排名另见 CSV。')
    # Interactive network with detailed hover.
    fig=go.Figure()
    for row in network.itertuples():
        x0,y0=poses[row.source];x1,y1=poses[row.target]
        fig.add_trace(go.Scatter(x=[x0,x1],y=[y0,y1],mode='lines',line=dict(color='#adb9cb',width=1+5*row.sensitivity/max(mx,1e-9)),showlegend=False,
            text=f'{label(row.source)} → {label(row.target)}<br>attention={row.attention:.4f}<br>local sensitivity={row.sensitivity:.4g}',hoverinfo='text'))
    for group,tier in zip(groups,['region','gene','pathway']):
        fig.add_trace(go.Scatter(x=[poses[n][0] for n in group],y=[poses[n][1] for n in group],mode='markers',name=tier,
            marker=dict(size=15,color=COL[tier]),text=[label(n)+'<br>'+n for n in group],hoverinfo='text'))
    fig.update_layout(height=700,xaxis=dict(visible=False),yaxis=dict(visible=False))
    interactive(fig,'network','交互网络 · 悬停查看节点和边','注意力按目标节点归一化；只有一个输入边时注意力恒为 1，因此不能用注意力本身判断重要性。')
    # Conserved Sankey of actual complete annotated chains (unit count, not attribution).
    cpgpath=out/'tables/cpg_region_memberships.csv';chainrows=[]
    if cpgpath.exists():
        cm=pd.read_csv(cpgpath);cm=cm[cm.region.isin(regions)].sort_values('annotation_priority',ascending=False).groupby('region').head(2)
        rg=re[['source','target']].rename(columns={'source':'region','target':'gene'})
        gg=ge[['source','target']].rename(columns={'source':'gene','target':'pathway'})
        chain=cm.merge(rg,on='region').merge(gg,on='gene');chain.to_csv(out/'tables/sankey_complete_chains.csv',index=False)
        nodes=sorted(set(chain.cpg)|set(chain.region)|set(chain.gene)|set(chain.pathway));look={n:i for i,n in enumerate(nodes)}
        links=[]
        for left,right in [('cpg','region'),('region','gene'),('gene','pathway')]:
            for (a,b),num in chain.groupby([left,right]).size().items():links.append((look[a],look[b],int(num)))
        fig=go.Figure(go.Sankey(node=dict(label=[short(n,65) for n in nodes],pad=12,thickness=14,
            color=[COL['cpg'] if n.startswith('cg') else COL['region'] if n in regions else COL['gene'] if n in genes else COL['pathway'] for n in nodes]),
            link=dict(source=[v[0] for v in links],target=[v[1] for v in links],value=[v[2] for v in links])))
        fig.update_layout(height=1000)
        interactive(fig,'sankey','07 · CpG—区域—基因—通路桑基图','每个选定区域最多显示两个注释 CpG。宽度为所显示完整注释链的条数，保证中间节点流量守恒；不是信息量、贡献传播或因果效应。')
        # Static compact Sankey-equivalent alluvial line diagram.
        cg=sorted(set(chain.cpg));layers=[cg,sorted(set(chain.region)),sorted(set(chain.gene)),sorted(set(chain.pathway))]
        pos={n:(j,1-i/max(len(group)-1,1)) for j,group in enumerate(layers) for i,n in enumerate(group)}
        fig,ax=plt.subplots(figsize=(20,14))
        for left,right in [('cpg','region'),('region','gene'),('gene','pathway')]:
            for (a,b),num in chain.groupby([left,right]).size().items():
                x0,y0=pos[a];x1,y1=pos[b];path=MPath([(x0,y0),(x0+.45,y0),(x1-.45,y1),(x1,y1)],[MPath.MOVETO,MPath.CURVE4,MPath.CURVE4,MPath.CURVE4]);ax.add_patch(PathPatch(path,fill=False,lw=.7+num*.4,alpha=.22,color='#527bd1'))
        for j,(group,tier) in enumerate(zip(layers,['cpg','region','gene','pathway'])):
            for n in group:
                x0,y0=pos[n];ax.plot([x0,x0],[y0-.005,y0+.005],lw=5,color=COL[tier]);ax.text(x0+.025,y0,short(n,40),fontsize=6,va='center')
            ax.text(j,1.04,tier.capitalize(),fontsize=14)
        ax.set_xlim(-.1,4);ax.set_ylim(-.04,1.1);ax.axis('off')
        save(fig,'07_alluvial','07b · 注释链静态流向图','与交互桑基图相同的完整链子集；该图用于追溯候选 CpG，不作为逐 CpG 模型归因。')
    # 8 circular chord-like sensitivity diagram, explicit structural edge meaning.
    chord=ge.nlargest(24,'sensitivity');ns=sorted(set(chord.source))+sorted(set(chord.target));angles=np.linspace(0,2*np.pi,len(ns),endpoint=False);pos={n:np.array([np.cos(a),np.sin(a)]) for n,a in zip(ns,angles)}
    fig,ax=plt.subplots(figsize=(14,14));maximum=chord.sensitivity.max()
    for row in chord.itertuples():
        a,b=pos[row.source],pos[row.target];path=MPath([a,a*.22,b*.22,b],[MPath.MOVETO,MPath.CURVE4,MPath.CURVE4,MPath.CURVE4]);ax.add_patch(PathPatch(path,fill=False,lw=.5+6*row.sensitivity/max(maximum,1e-9),alpha=.35,color=COL['gene']))
    for n,a in zip(ns,angles):
        xy=pos[n];ax.scatter(*xy,s=150,color=COL['gene' if n in genes else 'pathway']);ax.text(*(xy*1.06),short(n,52),rotation=np.degrees(a) if xy[0]>=0 else np.degrees(a)+180,ha='left' if xy[0]>=0 else 'right',va='center',fontsize=8)
    ax.set_aspect('equal');ax.set_xlim(-1.9,1.9);ax.set_ylim(-1.5,1.5);ax.axis('off')
    save(fig,'08_chord','08 · 环状基因—通路关系图','弦线对应已训练模型的实际基因—通路边，宽度表示局部消息敏感度；不表示基因表达强度或真实通路激活。')
    # 9 clinical raw associations, compositional cells, age provenance.
    raw=[]
    for cohort in ['GSE153712','ADNI','GSE144858']:
        ff=f[f.cohort.eq(cohort)]
        for name in ['age',*['B','NK','CD4T','CD8T','Mono','Neutro']]:
            rho,p=spearmanr(ff[name],ff.label);raw.append(dict(cohort=cohort,feature=name,rho=rho,p=p,n=len(ff)))
    raw=pd.DataFrame(raw);raw.to_csv(out/'tables/clinical_raw_associations.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(14,6));cr=raw.pivot(index='feature',columns='cohort',values='rho').reindex(['age','B','NK','CD4T','CD8T','Mono','Neutro'])
    im=axs[0].imshow(cr,vmin=-1,vmax=1,cmap='RdBu_r');axs[0].set_yticks(range(7),cr.index);axs[0].set_xticks(range(3),cr.columns,rotation=20);axs[0].set_title('Raw context vs diagnosis (descriptive)')
    for i in range(7):
        for j in range(3):axs[0].text(j,i,f'{cr.iloc[i,j]:.2f}',ha='center',va='center')
    perm=pd.read_csv(out/'tables/context_permutation.csv');pv=perm.groupby(['cohort','feature','seed']).auc_drop.mean().reset_index()
    for i,name in enumerate(['age','cell_composition','all_context']):
        g=pv[pv.feature.eq(name)].groupby('cohort').auc_drop
        means=g.mean().reindex(['GSE153712','ADNI','GSE144858']);sd=g.std().reindex(means.index)
        axs[1].bar(np.arange(3)+i*.24,means,.24,yerr=sd,capsize=3,label=name)
    axs[1].set_xticks(np.arange(3)+.24,['Source val.','ADNI','GSE144858']);axs[1].axhline(0,color='#999',lw=.7);axs[1].set_ylabel('AUC drop after permutation');axs[1].set_title('Full preprocessing + frozen-model sensitivity');axs[1].legend(fontsize=8)
    fig.tight_layout()
    save(fig,'09_clinical','09 · 临床信息与完整流程敏感度','血细胞按六类组成整组置换，保持组内组成关系；年龄单独置换。每种子重复12次，误差线为种子间标准差，不是置信区间。置换会打破与甲基化的相关结构，不能解释为独立或因果效应。原始相关性使用各队列全体样本，属于描述性结果。')
    # 10 PCA shows cohort confounding as well as diagnosis.
    ids,v=mats['region'];ix=np.flatnonzero(f.cohort.ne('GSE153712'));cols=[ids.index(n) for n in s[s.tier.eq('region')].nlargest(60,'importance').id]
    a=v[np.ix_(ix,cols)];a=(a-a.mean(0))/np.maximum(a.std(0),1e-8);pca=PCA(n_components=2);pc=pca.fit_transform(a)
    fig,axs=plt.subplots(1,2,figsize=(13,5))
    for ax,vec,names,colors in [(axs[0],f.iloc[ix].label.to_numpy(),['CN','AD'],['#527bd1','#c65361']),
                              (axs[1],f.iloc[ix].cohort.eq('ADNI').astype(int).to_numpy(),['GSE144858','ADNI'],['#ab65af','#27a6a4'])]:
        for k in range(2):ax.scatter(pc[vec==k,0],pc[vec==k,1],s=20,alpha=.65,label=names[k],color=colors[k])
        ax.legend();ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})');ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
    fig.tight_layout();save(fig,'10_pca','10 · 患者贡献空间与队列效应','同一 PCA 空间分别按诊断和队列着色，用于检查分类差异是否伴随队列结构。PCA仅用于展示，不参与模型训练。')
    # 11 seed stability.
    by=pd.read_csv(out/'tables/node_by_seed.csv');top=s[s.tier.eq('region')].nlargest(25,'importance').id.tolist()
    piv=by[by.tier.eq('region')&by.cohort.ne('GSE153712')&by.id.isin(top)].groupby(['id','seed']).mean_abs_contribution.mean().unstack().reindex(top).fillna(0)
    fig,ax=plt.subplots(figsize=(9,10));im=ax.imshow(piv,aspect='auto',cmap='YlGnBu');ax.set_yticks(range(len(top)),top);ax.set_xticks(range(5),piv.columns);ax.set_xlabel('Seed');fig.colorbar(im,ax=ax,label='Mean |IG|; absent = zero');fig.tight_layout()
    save(fig,'11_seed_stability','11 · 五个模型的稳定性','同一区域在不同模型中可能未被选入。此处保留零贡献，不用仅在入选模型中的均值掩盖不稳定性。五个种子是重复留出，并非五个独立队列。')
    # Activation and importance are deliberately shown as separate rankings.
    actrank=by.copy();actrank['activation_percentile']=actrank.groupby(['seed','cohort','tier']).mean_abs_activation.rank(pct=True)
    ar=actrank[actrank.cohort.ne('GSE153712')].groupby(['tier','id'],as_index=False).agg(
        mean_activation_percentile=('activation_percentile','mean'),mean_abs_activation=('mean_abs_activation','mean'),n_seed_cohort=('seed','size'))
    ar=ar.merge(s,on=['tier','id']);ar.to_csv(out/'tables/high_activation_rankings.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(15,6))
    for ax,tier in zip(axs,['gene','pathway']):
        g=ar[ar.tier.eq(tier)];ax.scatter(g.mean_activation_percentile,g.importance,s=22,alpha=.5,color=COL[tier])
        for row in g.nlargest(6,'importance').itertuples():ax.annotate(short(row.id,36),(row.mean_activation_percentile,row.importance),fontsize=7,xytext=(4,4),textcoords='offset points')
        ax.set_title(tier.capitalize());ax.set_xlabel('Mean within-model absolute activation percentile');ax.set_ylabel('Mean |direct contribution|')
    fig.tight_layout();save(fig,'12_activation','12 · 高激活是否就是高贡献','激活的尺度依赖模型，因此先在各模型、各层级、各队列内转为百分位，再平均。高潜在激活不等于高分类贡献；基因和通路激活都不是实测表达量。')
    adjpath=out/'tables/adjusted_region_associations.csv'
    if adjpath.exists():
        adj=pd.read_csv(adjpath);top=s[s.tier.eq('region')].nlargest(18,'importance').id.tolist()
        fig,axs=plt.subplots(1,2,figsize=(14,9),sharey=True)
        for ax,cohort in zip(axs,['ADNI','GSE144858']):
            g=adj[adj.cohort.eq(cohort)].set_index('id').reindex(top);pos=np.arange(len(top));
            ax.errorbar(g.beta_ad_minus_cn,pos,xerr=np.vstack([g.beta_ad_minus_cn-g.ci_low,g.ci_high-g.beta_ad_minus_cn]),fmt='o',color=COL['region'],capsize=3)
            ax.axvline(0,color='#999',lw=.8);ax.set_yticks(pos,top);ax.set_ylim(len(top)-.5,-.5);ax.set_title(cohort);ax.set_xlabel('Adjusted AD − CN regional beta (95% CI)')
            for i,row in enumerate(g.itertuples()):
                if row.q<.05:ax.annotate('*',(row.ci_high,i),xytext=(4,-3),textcoords='offset points')
        fig.tight_layout();save(fig,'13_adjusted_associations','13 · 校正临床组成后的区域甲基化关联','在原始区域甲基化均值上分别进行回归，校正年龄、性别和五类血细胞比例（Neutro为参照），图为AD−CN系数与HC3稳健标准误计算的95%区间。*为所有入模候选区域内BH-FDR<0.05。年龄可能是甲基化时钟预测值，校正不能消除全部混杂。')
    # Text conclusions and searchable tables.
    audits=pd.read_csv(out/'tables/audit.csv');configs=json.loads((out/'provenance.json').read_text(encoding='utf-8'))
    performance=[]
    for (cohort,seed),pp in held.groupby(['cohort','seed']):performance.append(dict(cohort=cohort,seed=seed,auc=roc_auc_score(pp.label,pp.probability)))
    perf=pd.DataFrame(performance).groupby('cohort').auc.agg(['mean','std']);perf.to_csv(out/'tables/heldout_auc.csv')
    clinical_age=f.groupby(['cohort','age_source']).size().rename('n').reset_index();clinical_age.to_csv(out/'tables/age_provenance.csv',index=False)
    toptext={t:s[s.tier.eq(t)].nlargest(8,'importance')[['id','name','importance','selected_seeds']].to_dict('records') for t in ['region','gene','pathway','clinical']}
    # Replication flag is descriptive, post hoc: both external correlations q<.05 and concordant.
    ex=r[r.cohort.ne('GSE153712')].copy();rep=[]
    for (tier,nid),g in ex.groupby(['tier','id']):
        if len(g)==2 and (g.activation_q<.05).all() and np.prod(np.sign(g.activation_rho))>0:rep.append((tier,nid))
    rep=pd.DataFrame(rep,columns=['tier','id']);rep=rep.merge(s,on=['tier','id'],how='left') if len(rep) else rep
    rep.to_csv(out/'tables/external_concordant_associations.csv',index=False)
    saturation=[]
    for seed in [0,17,42,123,666]:
        z=np.load(out/f'seed_{seed}_region.npz')
        for cohort in ['GSE153712','ADNI','GSE144858']:
            ix=np.flatnonzero(f.cohort.eq(cohort)&z['eligible']);a=z['activation'][ix]
            saturation.append(dict(seed=seed,cohort=cohort,clip_fraction=float((abs(a)>=3.9999).mean()),
                constant_regions=int((a.std(0)<1e-8).sum()),n_regions=a.shape[1]))
    pd.DataFrame(saturation).to_csv(out/'tables/input_saturation.csv',index=False)
    adjusted_n=None
    if adjpath.exists():
        adj=pd.read_csv(adjpath);ap=adj.pivot(index='id',columns='cohort',values=['q','beta_ad_minus_cn'])
        keep=(ap.q.ADNI<.05)&(ap.q.GSE144858<.05)&(ap.beta_ad_minus_cn.ADNI*ap.beta_ad_minus_cn.GSE144858>0)
        adjusted_n=int(keep.sum());ap.loc[keep].to_csv(out/'tables/external_concordant_adjusted_regions.csv')
    stats=dict(auc=perf.reset_index().to_dict('records'),top=toptext,concordant_by_tier=rep.tier.value_counts().to_dict(),
        external_concordant_activation_count=len(rep),external_concordant_adjusted_region_count=adjusted_n,
        prediction_max_error=float(audits.prediction_max_error.max()),ig_max_error=float(audits.ig_completeness_max_error.max()))
    (out/'findings.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
    tableblocks=''
    for tier,title in [('region','区域'),('gene','基因'),('pathway','通路'),('clinical','临床编码')]:
        tt=s[s.tier.eq(tier)].nlargest(20,'importance').copy();tableblocks+=f'<section><h2>{title}贡献前20</h2>'+tt.to_html(index=False,float_format=lambda v:f'{v:.5f}',escape=True)+'</section>'
    for tier,title in [('gene','基因'),('pathway','通路')]:
        tt=ar[ar.tier.eq(tier)].nlargest(15,'mean_activation_percentile')[['id','name','mean_activation_percentile','selected_seeds','importance']]
        tableblocks+=f'<section><h2>{title}潜在绝对激活百分位前15</h2><p>按入选模型内的激活排名汇总；必须同时查看入选种子数。高激活并不代表AD方向，也不等于实测生物活性。</p>'+tt.to_html(index=False,float_format=lambda v:f'{v:.5f}',escape=True)+'</section>'
    cp=out/'tables/cpg_annotation_candidates.csv'
    if cp.exists():
        tableblocks+='<section><h2>CpG注释追溯候选前15</h2><p>仅为查找优先级：未验证精确上游成员清单，没有逐CpG甲基化关联或模型归因证据。</p>'+pd.read_csv(cp).head(15).to_html(index=False,float_format=lambda v:f'{v:.5f}',escape=True)+'</section>'
    notes='''<section><h2>如何解释结果</h2><ul>
    <li>这是冻结模型的事后解释：不重训、不改变阈值。主排序等权汇总 ADNI 与 GSE144858，属于外部结果探索，不能重新称为全新盲验证。</li>
    <li>区域和临床 IG 从 x=0,c=0 积分，解释相对参考点的 AD logit；正值支持 AD，负值支持 CN。零参考点是标准化模型输入的中心，不一定对应真实患者。</li>
    <li>临床 IG 在模型输入空间计算，未把临床对条件残差预处理的间接影响归入临床。完整流程的临床敏感度通过另行置换分析呈现。ILR 坐标是细胞组成对比，不能当作单一细胞百分比。</li>
    <li>基因贡献只含基因直接读出；通路贡献含其上游基因传播。两项之和精确等于甲基化修正。区域 IG 与这两项属于替代解释层次，不能重复相加。截距及临床校准偏移不归属于任何单一临床变量。</li>
    <li>潜在节点激活不是实测基因表达或生物学通路活性；高激活不保证高模型贡献。关注跨种子稳定性、外部方向一致性及 FDR，而非仅看图形大小。</li>
    <li>CpG 来自本地 02_common 公共探针集合和知识库注释的结构追溯，尚未与生成区域输入时的逐 CpG 成员清单核对。按区域重要性均分的 annotation_priority 仅帮助查找，不是逐 CpG 归因、激活或疾病关联。尚不能从这些数据确认哪个 CpG 单独驱动分类。</li>
    <li>六类细胞是相对组成并可能来自甲基化估计；年龄可能是 PerSEClock 预测值。模型未输入 MMSE、APOE、性别等变量，不能为这些未输入变量生成模型贡献。</li>
    <li>相关性按队列分别计算；基因／通路激活仅对入选且具有留出预测的患者平均，区域输入在不同模型预处理后再平均。未入选节点仅在贡献中记零，不在激活中记零。BH 校正在每个层级×队列的全部可用节点上执行。</li>
    <li>来源只使用各次留出的验证患者进行贡献排序和节点相关分析；多次出现的患者先平均，每人只算一次。来源验证参与过选模，不是独立验证；未被任何种子留出的来源患者不进入节点统计。</li>
    <li>模型训练拟合很强，外部性能有限时，解释应作为候选机制线索。统计显著、模型重要性、机制证据和临床可用性是不同问题。</li>
    </ul></section>'''
    intro=f'''<header><small>FROZEN MODEL · MULTISCALE INTERPRETATION</small><h1>BioCo-GAT：CN–AD 分类的多尺度解释</h1>
    <p>5 个冻结模型 · {len(f)} 位受试者 · 区域、基因、通路与临床支路 · 注释追溯 CpG</p></header>
    <section><h2>当前批次的贡献与关联</h2>
    <p>候选排名与性能均由本批次冻结预测和归因计算，完整候选见下方各层级结果表。</p>
    <p><strong>两个外部队列中，同方向且双方激活关联BH-FDR&lt;0.05的节点为 {len(rep)} 个；校正年龄、性别和血细胞组成后同样达到两队列标准的原始区域为 {adjusted_n} 个。</strong>该描述性统计不建立疾病因果机制或临床可用性。</p>
    <p>性能按下表的当前批次统计解读；通路图不能替代泛化证据。</p>
    <h2>核验与性能边界</h2><p>已核对数据清单、模型 SHA256 与已保存预测。最大概率误差 {audits.prediction_max_error.max():.2g}；IG 完整性最大误差 {audits.ig_completeness_max_error.max():.2g} logit。</p>
    {perf.to_html(float_format=lambda v:f'{v:.4f}')}<p>AUC 为五次种子的均值与标准差。来源为重复留出的选模验证集；外部队列有既往架构开发使用历史。</p>
    <h3>年龄来源</h3>{clinical_age.to_html(index=False)}<p>完整节点、边、相关性与核验数据见 <a href="tables/node_rankings_by_cohort.csv">队列分层结果 CSV</a>、<a href="tables/edge_rankings.csv">边排名 CSV</a>、<a href="tables/audit.csv">核验 CSV</a>。</p></section>'''
    doc='<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>BioCo-GAT 多尺度解释</title><style>body{margin:0;background:#eef2f6;color:#1c3149;font:15px/1.75 system-ui,"Microsoft YaHei",sans-serif}header{background:#173450;color:white;padding:45px 5%}h1{font-size:34px;margin:12px 0}section{margin:24px auto;background:white;padding:28px;border-radius:13px;max-width:1300px;overflow:auto}h2{margin-top:0}p,li{color:#4c6277}img{display:block;width:100%;height:auto;margin-top:15px}table{border-collapse:collapse;font-size:13px;width:100%}td,th{padding:8px;border-bottom:1px solid #e0e7ef;text-align:left}a{color:#2776b5}.plot{width:100%;min-height:650px}small{letter-spacing:2px}</style><script>'+get_plotlyjs()+'</script>'+intro+notes+tableblocks+''.join(cards)+'</html>'
    (out/'report.html').write_text(doc,encoding='utf-8')
    md=['# BioCo-GAT 多尺度解释结果','', '模型来源：本批次 provenance.json 中记录的冻结检查点，种子0、17、42、123、666。',
        '',f'两个外部队列均满足激活关联方向一致且BH-FDR<0.05的节点：{len(rep)}个。原始区域在校正年龄、性别和血细胞组成后满足同一标准：{adjusted_n}个。',
        '', '本批次 AUC：\n'+perf.to_string(),
        '', '## 主要候选（按两个外部队列等权平均贡献排序）']
    for tier in toptext:
        md+=['',f'### {tier}','']+[f"- {v['name']}（{v['id']}）：{v['importance']:.5f}；入选 {v['selected_seeds']}/5 种子" for v in toptext[tier]]
    md+=['','## 方法与边界','', '详细方法、预测核验、FDR、年龄来源及图表解释见同目录 report.html。CpG仅为注释候选，不是逐CpG归因；高模型贡献不等于因果机制、基因表达或真实通路激活。','', '## 复现','', '`python bioco_interpretation/run.py`；只读取冻结模型和数据，全部产物写入 bioco_interpretation/results。']
    (out/'REPORT_CN.md').write_text('\n'.join(md),encoding='utf-8')
    print('Report saved:',out/'report.html',flush=True)
