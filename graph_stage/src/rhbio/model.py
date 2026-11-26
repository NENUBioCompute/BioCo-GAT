from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


class RelationalBipartiteLayer(nn.Module):
    def __init__(
        self,
        relations: list[str],
        hidden_dim: int,
        conv_type: str,
        heads: int,
        dropout: float,
        gate_temperature: float,
    ) -> None:
        super().__init__()
        from torch_geometric.nn import GATv2Conv, SAGEConv

        self.relations = relations
        self.dropout = nn.Dropout(dropout)
        self.gate_temperature = float(gate_temperature)
        self.node_to_edge = nn.ModuleDict()
        self.edge_to_node = nn.ModuleDict()
        for relation in relations:
            if conv_type == "gatv2":
                out_per_head = hidden_dim // heads
                self.node_to_edge[relation] = GATv2Conv(
                    (hidden_dim, hidden_dim),
                    out_per_head,
                    heads=heads,
                    dropout=dropout,
                    add_self_loops=False,
                    bias=False,
                )
                self.edge_to_node[relation] = GATv2Conv(
                    (hidden_dim, hidden_dim),
                    out_per_head,
                    heads=heads,
                    dropout=dropout,
                    add_self_loops=False,
                    bias=False,
                )
            else:
                self.node_to_edge[relation] = SAGEConv(
                    (hidden_dim, hidden_dim),
                    hidden_dim,
                    aggr="mean",
                    root_weight=False,
                    bias=False,
                )
                self.edge_to_node[relation] = SAGEConv(
                    (hidden_dim, hidden_dim),
                    hidden_dim,
                    aggr="mean",
                    root_weight=False,
                    bias=False,
                )
        self.forward_gates = nn.Parameter(torch.zeros(len(relations)))
        self.reverse_gates = nn.Parameter(torch.zeros(len(relations)))
        self.edge_norm = nn.LayerNorm(hidden_dim)
        self.node_norm = nn.LayerNorm(hidden_dim)
        self.edge_ffn = _feed_forward(hidden_dim, dropout)
        self.node_ffn = _feed_forward(hidden_dim, dropout)

    def forward(
        self,
        cpg: torch.Tensor,
        hyperedge: torch.Tensor,
        edge_index_dict: dict[Any, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        edge_message = torch.zeros_like(hyperedge)
        forward_weights = F.softmax(self.forward_gates / self.gate_temperature, dim=0)
        for idx, relation in enumerate(self.relations):
            edge_type = ("cpg", relation, "hyperedge")
            if (
                edge_type not in edge_index_dict
                or edge_index_dict[edge_type].numel() == 0
            ):
                continue
            message = self.node_to_edge[relation](
                (cpg, hyperedge), edge_index_dict[edge_type]
            )
            edge_message = edge_message + forward_weights[idx] * message
        hyperedge = self.edge_norm(hyperedge + self.dropout(edge_message))
        hyperedge = self.edge_norm(hyperedge + self.edge_ffn(hyperedge))
        node_message = torch.zeros_like(cpg)
        reverse_weights = F.softmax(self.reverse_gates / self.gate_temperature, dim=0)
        for idx, relation in enumerate(self.relations):
            edge_type = ("hyperedge", f"rev_{relation}", "cpg")
            if (
                edge_type not in edge_index_dict
                or edge_index_dict[edge_type].numel() == 0
            ):
                continue
            message = self.edge_to_node[relation](
                (hyperedge, cpg), edge_index_dict[edge_type]
            )
            node_message = node_message + reverse_weights[idx] * message
        cpg = self.node_norm(cpg + self.dropout(node_message))
        cpg = self.node_norm(cpg + self.node_ffn(cpg))
        return cpg, hyperedge


class RelationalHypergraphEncoder(nn.Module):
    def __init__(
        self,
        cpg_input_dim: int,
        hyperedge_input_dim: int,
        relations: list[str],
        model_cfg: dict[str, Any],
    ) -> None:
        super().__init__()
        hidden = int(model_cfg["hidden_dim"])
        output = int(model_cfg["output_dim"])
        layers = int(model_cfg["num_layers"])
        dropout = float(model_cfg["dropout"])
        self.relations = list(relations)
        self.cpg_input_dim = int(cpg_input_dim)
        self.cpg_input = nn.Sequential(
            nn.Linear(cpg_input_dim, hidden), nn.LayerNorm(hidden), nn.GELU()
        )
        self.edge_input = nn.Sequential(
            nn.Linear(hyperedge_input_dim, hidden), nn.LayerNorm(hidden), nn.GELU()
        )
        self.layers = nn.ModuleList(
            [
                RelationalBipartiteLayer(
                    self.relations,
                    hidden,
                    str(model_cfg["conv_type"]),
                    int(model_cfg.get("heads", 1)),
                    dropout,
                    float(model_cfg.get("relation_gate_temperature", 1.0)),
                )
                for _ in range(layers)
            ]
        )
        jk_dim = hidden * (layers + 1)
        self.cpg_output = nn.Sequential(nn.Linear(jk_dim, output), nn.LayerNorm(output))
        self.edge_output = nn.Sequential(
            nn.Linear(jk_dim, output), nn.LayerNorm(output)
        )
        self.relation_decoders = nn.ModuleDict(
            {
                relation: nn.Linear(output, output, bias=False)
                for relation in self.relations
            }
        )
        self.attribute_decoder = nn.Sequential(
            nn.Linear(output, hidden), nn.GELU(), nn.Linear(hidden, cpg_input_dim)
        )
        self.contrastive_head = nn.Sequential(
            nn.Linear(output, output), nn.GELU(), nn.Linear(output, output)
        )

    def forward(
        self,
        x_dict: dict[str, torch.Tensor],
        edge_index_dict: dict[Any, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        cpg = self.cpg_input(x_dict["cpg"])
        edge = self.edge_input(x_dict["hyperedge"])
        cpg_states = [cpg]
        edge_states = [edge]
        for layer in self.layers:
            cpg, edge = layer(cpg, edge, edge_index_dict)
            cpg_states.append(cpg)
            edge_states.append(edge)
        return {
            "cpg": self.cpg_output(torch.cat(cpg_states, dim=-1)),
            "hyperedge": self.edge_output(torch.cat(edge_states, dim=-1)),
        }

    def score_pairs(
        self,
        embeddings: dict[str, torch.Tensor],
        relation: str,
        pair_index: torch.Tensor,
    ) -> torch.Tensor:
        cpg = embeddings["cpg"][pair_index[0]]
        edge = embeddings["hyperedge"][pair_index[1]]
        return (self.relation_decoders[relation](cpg) * edge).sum(dim=-1)

    def decode_attributes(self, cpg_embedding: torch.Tensor) -> torch.Tensor:
        return self.attribute_decoder(cpg_embedding)

    def project_contrastive(self, edge_embedding: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.contrastive_head(edge_embedding), dim=-1)


def _feed_forward(hidden_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(hidden_dim, hidden_dim * 2),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim * 2, hidden_dim),
        nn.Dropout(dropout),
    )
