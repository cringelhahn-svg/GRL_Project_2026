"""
GCN and Graph Transformer for the barbell long-range task.
Rewiring is handled in data_gen, not in the model forward pass.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class GCN(nn.Module):
    """Stack of GCNConv layers with ReLU and a linear node-level readout."""
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(in_dim, hidden_dim))
        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
        self.readout = nn.Linear(hidden_dim, out_dim)

    def forward(self, x, edge_index):
        h = x
        for conv in self.convs:
            h = F.relu(conv(h, edge_index))
        return self.readout(h)


class GraphTransformer(nn.Module):
    """
    Fully-adjacent transformer: all nodes attend to all others,
    ignoring edge_index. Corresponds to the fully adjacent layer
    from Lecture 7 — no bottleneck by design.
    """
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers, num_heads=4):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.attn_layers = nn.ModuleList([
            nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
            for _ in range(num_layers)
        ])
        self.ffn_layers = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden_dim, hidden_dim * 2),
                          nn.ReLU(),
                          nn.Linear(hidden_dim * 2, hidden_dim))
            for _ in range(num_layers)
        ])
        self.norms1 = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.norms2 = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.readout = nn.Linear(hidden_dim, out_dim)

    def forward(self, x, edge_index, batch=None):
        h = self.input_proj(x)
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        out_list = []
        for g in batch.unique():
            mask = batch == g
            hg = h[mask].unsqueeze(0)
            for attn, ffn, n1, n2 in zip(self.attn_layers, self.ffn_layers,
                                          self.norms1, self.norms2):
                hg = n1(hg + attn(hg, hg, hg)[0])
                hg = n2(hg + ffn(hg))
            out_list.append(hg.squeeze(0))

        h_out = torch.cat(out_list, dim=0)
        order = torch.argsort(torch.cat([torch.where(batch == g)[0]
                                          for g in batch.unique()]))
        return self.readout(h_out[order])
