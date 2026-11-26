"""Original context-conditioned GATv2 backbone; initialization order preserved."""
import torch
from torch import nn
from gat import PackedGATv2


class ContextGATBackbone(nn.Module):
    def __init__(self,graph,sign,coef,intercept,width=16,heads=2):
        super().__init__();nc=len(coef);n=len(sign)
        self.register_buffer('clinical_coef',torch.as_tensor(coef,dtype=torch.float32))
        self.register_buffer('clinical_intercept',torch.tensor(float(intercept),dtype=torch.float32))
        for name in ['rg','gp']:self.register_buffer(name,torch.as_tensor(graph[name],dtype=torch.long))
        for name in ['gene_keys','path_keys']:self.register_buffer(name,torch.as_tensor(graph[name],dtype=torch.float32))
        self.slope=nn.Parameter(torch.randn(n,width)*.03)
        with torch.no_grad():self.slope[:,0]=torch.as_tensor(sign)*.1
        self.front=PackedGATv2(width,self.gene_keys.shape[1]+nc,width,heads)
        self.up=PackedGATv2(width,self.path_keys.shape[1]+nc,width,heads)
        self.gene_ff=nn.Sequential(nn.Linear(width,2*width,bias=False),nn.SiLU(),nn.Linear(2*width,width,bias=False))
        self.path_ff=nn.Sequential(nn.Linear(width,2*width,bias=False),nn.SiLU(),nn.Linear(2*width,width,bias=False))
        self.gene_direction=nn.Parameter(torch.randn(len(graph['gene_keys']),width)*.1)
        self.path_direction=nn.Parameter(torch.randn(len(graph['path_keys']),width)*.1)
        self.gene_read=nn.Linear(len(graph['gene_keys']),8,bias=False)
        self.path_read=nn.Linear(len(graph['path_keys']),8,bias=False)
        self.film=nn.Linear(nc,width,bias=False)
        self.read=nn.Linear(16,1,bias=False);nn.init.zeros_(self.read.weight)
        self.context_gate=nn.Linear(nc,16,bias=False)
