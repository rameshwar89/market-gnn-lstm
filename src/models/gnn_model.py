import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class StockGNN(nn.Module):
    """
    Graph Attention Network conditioned on multi-attribute edge features.

    GATConv with edge_dim=2 lets each node attend selectively to its
    neighbours, weighted by [corr_30d, news_cooccurrence]. This keeps
    price correlation as the dominant graph signal while news links remain
    a weak auxiliary cue.

    Each node  = one company
    Node feat  = 32-dim LSTM embedding
    Edge feat  = [corr_30d, news_cooccurrence]  (2-dim)

    Input  : x [num_companies, 32], edge_index [2, E], edge_attr [E, 2]
    Output : [num_companies, 1]  — correction term per company
    """

    def __init__(self, input_dim: int = 32, edge_attr_dim: int = 2, heads: int = 4):
        super(StockGNN, self).__init__()

        # Multi-head attention: 32 → 16 per head, concat → 64
        self.conv1 = GATConv(
            input_dim, 16, heads=heads,
            edge_dim=edge_attr_dim, concat=True, dropout=0.1,
        )
        # Single head to merge: 64 → 32
        self.conv2 = GATConv(
            16 * heads, 32, heads=1,
            edge_dim=edge_attr_dim, concat=False, dropout=0.1,
        )
        self.fc = nn.Linear(32, 1)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        x = F.elu(self.conv1(x, edge_index, edge_attr))   # [nodes, 64]
        x = F.elu(self.conv2(x, edge_index, edge_attr))   # [nodes, 32]
        return self.fc(x)                                   # [nodes, 1]
