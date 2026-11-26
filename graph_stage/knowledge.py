"""Assemble the external-only KB, then apply the original multirelation builder."""
import importlib.util,json
from pathlib import Path
import numpy as np
import pandas as pd
from .common import HERE,RELATIONS,check,write

def vendor(name):
    spec=importlib.util.spec_from_file_location('bioco_graph_'+name,HERE/'vendor'/f'{name}.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def build_knowledge(root,raw):
    k=vendor('knowledgebase');raw=Path(raw);out=root/'knowledgebase';out.mkdir(parents=True,exist_ok=True)
    def table(name,columns=None):return k.read_tsv(raw/name,columns)
    anno=table('illumina_cpg_annotation.tsv',['cpg_id']);universe=table('cpg_universe.tsv',['cpg_id']).cpg_id.astype(str).tolist()
    check(len(universe)==len(set(universe)),'Duplicate CpG universe')
    illumina=table('illumina_cpg_gene_edges.tsv',['cpg_id','gene_symbol'])
    fhs=table('fhs_cis_cpg_gene_edges.tsv',['cpg_id','egene_ensembl_base','egene_gene_symbol'])
    xref=k.build_gene_xref(table('gene_symbol_ensembl.tsv'),fhs)
    edges=k.build_cpg_gene_edges(set(universe),illumina,fhs,xref)
    adsp,unmapped=k.build_gene_ad_edges(table('adsp_gene_support_summary.tsv'),xref)
    anno['cpg_id']=anno.cpg_id.map(k.norm_cpg);anno=anno[anno.cpg_id.isin(universe)]
    nodes=pd.DataFrame({'cpg_id':universe,'node_index':np.arange(len(universe))}).merge(anno.drop_duplicates('cpg_id'),on='cpg_id',how='left')
    prior=k.add_indirect_features(pd.DataFrame({'cpg_id':universe}),edges,adsp,fhs,anno)
    metadata={'cpg_id','chr','pos_hg19','island_relation','in_450k','in_epic','annotation_chr_conflict','annotation_pos_conflict','fhs_cis_min_p'}
    columns=[name for name in prior if name not in metadata and not name.startswith('miami_')]
    check(columns and not any('diagnosis' in name.lower() or 'label' in name.lower() for name in columns),'Unsafe model feature names')
    leaf=table('reactome_gene_pathway_edges_leaf.tsv');leaf['ensembl_id']=leaf.ensembl_id.map(k.norm_ensg)
    tables={'nodes_cpg.tsv':nodes,'gene_xref.tsv':xref,'edges_cpg_gene.tsv':edges,'edges_gene_ad.tsv':adsp,
            'edges_gene_pathway_leaf.tsv':leaf,'adsp_unmapped_genes.tsv':unmapped,'cpg_prior_features_global.tsv':prior}
    for name,frame in tables.items():frame.to_csv(out/name,sep='\t',index=False)
    write(out/'prior_feature_columns.json',columns)
    write(out/'knowledgebase_manifest.json',dict(schema_version='BioCo-external-KB-v1',cpg_universe_size=len(nodes),n_cpg_gene_edges=len(edges),
          feature_policy='external_only',model_features=columns,patient_labels_used=False,miami_evidence_used=False,
          limitations='External prior attributes include full-KB degree/evidence summaries; link tests are transductive conditional-prior tests, not independent biological replication.'))
    print('Built KB:',len(nodes),'CpGs;',len(edges),'CpG-gene edges;',len(columns),'external attributes',flush=True)

def build_hypergraph(root,cfg):
    h=vendor('hypergraph');kb=root/'knowledgebase';out=root/'hypergraph';out.mkdir(parents=True,exist_ok=True)
    nodes=h.read_tsv(kb/'nodes_cpg.tsv')
    # The upstream TSV reader returns strings; numeric indices must sort numerically.
    nodes['node_index']=pd.to_numeric(nodes['node_index'],errors='raise').astype(np.int64)
    nodes=nodes.sort_values('node_index').reset_index(drop=True)
    check(np.array_equal(nodes.node_index,np.arange(len(nodes))),'Non-contiguous knowledge-base node indices')
    lookup=dict(zip(nodes.cpg_id.astype(str),nodes.node_index.astype(int)))
    edges=h.read_tsv(kb/'edges_cpg_gene.tsv');edges['cpg_id']=edges.cpg_id.str.lower()
    attrs=h.summarize_adsp_gene_attrs(h.read_tsv(kb/'edges_gene_ad.tsv'));react=h.read_tsv(kb/'edges_gene_pathway_leaf.tsv')
    members=[];hyperedges=[];settings=cfg['knowledge']
    for suffix,relation in [('eqtm','cis_eqtm'),('positional','positional_annotation')]:
        groups=h.build_groups_from_cpg_gene(edges,relation)
        h.add_group_hyperedges(members,hyperedges,'gene_'+suffix,groups,lookup,settings['gene_min_members'],settings['gene_max_members'],gene_attrs=attrs)
    for suffix,relation in [('eqtm','cis_eqtm'),('positional','positional_annotation')]:
        groups,names=h.build_pathway_groups(edges,react,relation)
        h.add_group_hyperedges(members,hyperedges,'pathway_'+suffix,groups,lookup,settings['pathway_min_members'],settings['pathway_max_members'],name_map=names)
    frame=pd.DataFrame(hyperedges);incidence=pd.DataFrame(members)
    check(not frame.empty and set(frame.relation_type)==set(RELATIONS),'Missing graph relation')
    frame.to_csv(out/'hyperedges.tsv',sep='\t',index=False);incidence.to_csv(out/'incidence.tsv',sep='\t',index=False)
    nodes[['cpg_id','node_index']].to_csv(out/'cpg_node_index.tsv',sep='\t',index=False)
    from scipy import sparse
    indices=incidence[['cpg_node_index','hyperedge_index']].to_numpy(np.int64).T
    matrix=sparse.coo_matrix((np.ones(len(incidence),np.float32),(indices[0],indices[1])),shape=(len(nodes),len(frame))).tocsr()
    sparse.save_npz(out/'incidence_binary.npz',matrix);np.save(out/'pyg_hyperedge_index.npy',indices)
    relmap={name:i for i,name in enumerate(RELATIONS)}
    np.save(out/'hyperedge_relation_type.npy',frame.relation_type.map(relmap).to_numpy(np.int64));write(out/'relation_type_map.json',relmap)
    frame.groupby('relation_type').agg(n_hyperedges=('hyperedge_id','size'),min_members=('n_members','min'),max_members=('n_members','max'),median_members=('n_members','median')).to_csv(out/'hypergraph_qc.tsv',sep='\t')
    write(out/'hypergraph_manifest.json',dict(schema_version='BioCo-Hypergraph-v1',n_nodes=len(nodes),n_hyperedges=len(frame),n_memberships=len(incidence),pathway_scope='leaf',
          relation_types={name:i for i,name in enumerate(RELATIONS)},patient_labels_used=False))
    print('Built hypergraph:',len(frame),'hyperedges;',len(incidence),'memberships',flush=True)

def synthetic_inputs(folder):
    """Small harmonized-prior fixture: no clinical data or diagnostic labels."""
    folder.mkdir(parents=True,exist_ok=True);n=160;ids=[f'cg{i:08d}' for i in range(n)];symbols=[f'GENE{i}' for i in range(8)];genes=[f'ENSG{i:011d}' for i in range(8)]
    pd.DataFrame({'cpg_id':ids}).to_csv(folder/'cpg_universe.tsv',sep='\t',index=False)
    pd.DataFrame({'cpg_id':ids,'chr':['1']*n,'pos_hg19':np.arange(n),'in_450k':[True]*n,'in_epic':[True]*n,'island_relation':['Island']*n}).to_csv(folder/'illumina_cpg_annotation.tsv',sep='\t',index=False)
    pd.DataFrame({'cpg_id':ids,'gene_symbol':[symbols[i%8] for i in range(n)]}).to_csv(folder/'illumina_cpg_gene_edges.tsv',sep='\t',index=False)
    pd.DataFrame({'gene_symbol':symbols,'ensembl_gene_id':genes}).to_csv(folder/'gene_symbol_ensembl.tsv',sep='\t',index=False)
    pd.DataFrame({'cpg_id':ids,'egene_gene_symbol':[symbols[i%8] for i in range(n)],'egene_ensembl_base':[genes[i%8] for i in range(n)],'fhs_p_value':np.tile(np.linspace(1e-8,1e-5,20),8),'r_squared':np.tile(np.linspace(.1,.9,20),8)}).to_csv(folder/'fhs_cis_cpg_gene_edges.tsv',sep='\t',index=False)
    pd.DataFrame({'gene_symbol_standard':symbols[:4],'cross_analysis_support':[True]*4,'cross_ancestry_support':[False]*4,'n_support_profiles':[2]*4}).to_csv(folder/'adsp_gene_support_summary.tsv',sep='\t',index=False)
    pd.DataFrame({'ensembl_id':genes,'reactome_pathway_id':[f'R-HSA-{i}' for i in range(8)],'pathway_name':[f'Pathway {i}' for i in range(8)],'species':['Homo sapiens']*8}).to_csv(folder/'reactome_gene_pathway_edges_leaf.tsv',sep='\t',index=False)
