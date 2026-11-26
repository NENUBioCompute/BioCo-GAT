"""Mathematical checks of candidate scoring and the permutation tail statistic."""
from pathlib import Path
import sys
import numpy as np
from scipy import sparse
from scipy.stats import hypergeom
sys.path.insert(0,str(Path(__file__).resolve().parent))
from kegg_analysis import selected

def test_region_score_mass_conserved_with_multiregion_cpgs():
    # A belongs to region1 and region2; B only to region1; C only to region2.
    matrix=sparse.csr_matrix([[.5,.5],[.5,0],[0,.5]])
    weights=np.array([2.,4.]);score=matrix@weights
    np.testing.assert_allclose(score,[3,1,2]);assert score.sum()==weights.sum()

def test_unique_gene_selection_does_not_double_count_shared_probes():
    mapping=sparse.csr_matrix([[1,1,0],[0,1,1]])
    order,hit=selected(np.array([2.,2.,0.]),2,mapping)
    np.testing.assert_array_equal(order,[0,1]);np.testing.assert_array_equal(hit,[True,True])

def test_tail_comparison_matches_log_tail_ordering():
    u=660;sizes=np.array([5,20,100]);counts=np.array([3,6,20]);selected_n=80
    p=hypergeom.sf(counts-1,u,sizes,selected_n)
    np.testing.assert_allclose(np.log(p),hypergeom.logsf(counts-1,u,sizes,selected_n),rtol=1e-9)
    nullcounts=np.array([1,6,25]);nullp=hypergeom.sf(nullcounts-1,u,sizes,selected_n)
    np.testing.assert_array_equal(nullp<=p*(1+1e-12),np.array([False,True,True]))
