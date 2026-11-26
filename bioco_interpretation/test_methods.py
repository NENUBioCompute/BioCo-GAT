"""Small mathematical checks; real-checkpoint replay audit is saved with results."""
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run import fdr,ig,attention
from gat import PackedGATv2

def test_bh_known_values():
    np.testing.assert_allclose(fdr([.01,.04,.03,.002]),[.02,.04,.04,.008])

def test_integrated_gradients_linear_closed_form():
    class Linear(torch.nn.Module):
        def forward(self,x,c):return (x*torch.tensor([2.,-3.])).sum(1)+c[:,0]*4+7
    x=torch.tensor([[1.,2.],[-1.,3.]]);c=torch.tensor([[2.],[-4.]])
    a,b=ig(Linear(),x,c,8)
    torch.testing.assert_close(a,x*torch.tensor([2.,-3.]));torch.testing.assert_close(b,c*4)
    torch.testing.assert_close(a.sum(1)+b.sum(1),Linear()(x,c)-7)

def test_attention_matches_original_and_normalizes_per_destination():
    torch.manual_seed(42);layer=PackedGATv2(4,5,4,heads=2)
    x=torch.randn(3,4,4);c=torch.randn(3,3,5);edges=torch.tensor([[0,1,2,3,0],[0,0,1,1,2]])
    out,alpha,msg=attention(layer,x,c,edges)
    torch.testing.assert_close(out,layer(x,c,edges))
    for dst in range(3):torch.testing.assert_close(alpha[:,edges[1]==dst].sum(1),torch.ones(3,2))
