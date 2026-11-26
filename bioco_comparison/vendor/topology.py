from pathlib import Path
import numpy as np
import pandas as pd

def topology(root,names,path_budget=96):
    folder=Path(root)/'work/relational_multiscale_complete/knowledge_base/integrated_v1'
    xref=pd.read_csv(folder/'gene_xref.tsv',sep='\t',dtype=str)
    counts=xref.groupby('gene_symbol').ensembl_gene_id.nunique()
    xref=xref[xref.gene_symbol.isin(counts[counts==1].index)].drop_duplicates('gene_symbol')
    mapping=dict(zip(xref.gene_symbol,xref.ensembl_gene_id))
    region_genes=[mapping.get(str(name).split('|')[0],'UNMAPPED::'+str(name).split('|')[0]) for name in names]
    genes=np.array(sorted(set(region_genes)),str); gene_map={s:i for i,s in enumerate(genes)}
    rg=np.array([np.arange(len(names)),[gene_map[g] for g in region_genes]],np.int64)
    gp=pd.read_csv(folder/'edges_gene_pathway_leaf.tsv',sep='\t',dtype=str)
    gp=gp[gp.species.eq('Homo sapiens')].drop_duplicates(['ensembl_id','reactome_pathway_id'])
    size=gp.groupby('reactome_pathway_id').size()
    gp=gp[gp.ensembl_id.isin(genes)].copy()
    if gp.empty: raise ValueError('Selected gene contexts have no pathway overlap')
    number=gp.groupby('reactome_pathway_id').size()
    relevance=number/np.sqrt(size.loc[number.index])
    keep=relevance.sort_values(ascending=False,kind='stable').index[:path_budget]
    gp=gp[gp.reactome_pathway_id.isin(keep)]
    paths=np.array(sorted(keep),str); path_map={s:i for i,s in enumerate(paths)}
    edges=np.array([[gene_map[g] for g in gp.ensembl_id],[path_map[p] for p in gp.reactome_pathway_id]],np.int64)
    frozen=Path(root)/'results/relational_multiscale_complete/graph/hyperedge_embeddings.npz'
    with np.load(frozen,allow_pickle=False) as z:
        look={s:i for i,s in enumerate(z['hyperedge_ids'].astype(str))}; values=z['embeddings'].astype(np.float32)
    def keys(kind,identifiers):
        result=[]
        for identifier in identifiers:
            indices=[look[f'{kind}_{r}::{identifier}'] for r in ['eqtm','positional'] if f'{kind}_{r}::{identifier}' in look]
            z=values[indices].mean(0) if indices else np.zeros(values.shape[1],np.float32)
            result.append(np.r_[z,float(bool(indices))])
        return np.asarray(result,np.float32)
    return dict(rg=rg,gp=edges,gene_keys=keys('gene',genes),path_keys=keys('pathway',paths),genes=genes,paths=paths,
                metadata=dict(n_regions=len(names),n_genes=len(genes),n_paths=len(paths),gene_path_edges=edges.shape[1],
                              orphan_regions=sum(s.startswith('UNMAPPED::') for s in region_genes),reactome_release='97'))

