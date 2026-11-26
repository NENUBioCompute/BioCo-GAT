import torch
from torch import nn
from torch.nn import functional as F

class PackedGATv2(nn.Module):
    """Native GATv2 on a shared topology, with independent patient attention.

    No dense adjacency, repeated graph construction, or B copies of edge indices.
    Max subtraction is detached because it is only a softmax stabilizer.
    """
    # [LEARN L7] PackedGATv2.__init__
    # 输入：源/目标特征维、输出维、heads、可选证据开关
    # 输出：高效稀疏GATv2层
    # 设计：context_paired未开启显式evidence网络；目标键来自冻结Z
    def __init__(self, source_dim, target_dim, dim, heads=2, relations=1, evidence=False):
        super().__init__()
        if dim % heads:
            raise ValueError('hidden_dim must be divisible by heads')
        self.heads, self.width, self.dim = heads, dim // heads, dim
        self.source = nn.Linear(source_dim, dim, bias=False)
        self.target = nn.Linear(target_dim, dim, bias=False)
        self.relation = nn.Parameter(torch.zeros(relations, heads, self.width))
        self.attention = nn.Parameter(torch.empty(heads, self.width))
        nn.init.xavier_uniform_(self.attention)
        self.evidence = evidence
        if evidence:
            self.edge_net = nn.Sequential(nn.Linear(9, 8), nn.SiLU(), nn.Linear(8, heads))
            nn.init.zeros_(self.edge_net[-1].weight)
            nn.init.zeros_(self.edge_net[-1].bias)
            self.log_prior_strength = nn.Parameter(torch.full((relations, heads), -1.1))

    # [LEARN L7] PackedGATv2.forward
    # 输入：source(B,Ns,H), target(B,Nt,K), edges(2,E)
    # 输出：target messages(B,Nt,H)
    # 设计：按目标节点和注意力头softmax；用scatter/index_add聚合患者源消息，不复制全图
    def forward(self, source, target, edges, relation=None, features=None):
        b, nt = source.shape[0], target.shape[1]
        s = self.source(source).reshape(b, -1, self.heads, self.width)
        t = self.target(target).reshape(b, nt, self.heads, self.width)
        src, dst = edges
        rel = torch.zeros_like(src) if relation is None else relation
        logits = (F.leaky_relu(s[:, src] + t[:, dst] + self.relation[rel], .2)
                  * self.attention).sum(-1)
        if self.evidence:
            strength = 2 * torch.sigmoid(self.log_prior_strength[rel])
            logits = logits + strength * features[:, :1].clamp_min(.05).log()
            logits = logits + .5 * self.edge_net(features).tanh()
        index = dst[None, :, None].expand(b, -1, self.heads)
        maxima = logits.new_full((b, nt, self.heads), -torch.inf)
        maxima.scatter_reduce_(1, index, logits.detach(), reduce='amax', include_self=True)
        exponential = (logits - maxima[:, dst]).exp()
        denominator = logits.new_zeros((b, nt, self.heads))
        denominator.scatter_add_(1, index, exponential)
        alpha = exponential / denominator[:, dst].clamp_min(1e-12)
        message = s[:, src] * alpha[..., None]
        result = message.new_zeros((b, nt, self.heads, self.width))
        result.index_add_(1, dst, message)
        return result.reshape(b, nt, self.dim)

