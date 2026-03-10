import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class StockGNN(nn.Module):
    """
    Graph Convolutional Network that aggregates LSTM embeddings across
    companies using a stock-correlation graph.

    Each node  = one company
    Node feat  = 32-dim LSTM embedding (temporal behaviour)
    Edge       = correlation between two companies (from stock_graph.gpickle)

    Input  : x [num_companies, 32], edge_index [2, num_edges]
    Output : [num_companies, 1]  — one prediction per company
    """

    def __init__(self, input_dim: int = 32):
        super(StockGNN, self).__init__()

        self.conv1 = GCNConv(input_dim, 64)   # 32 → 64
        self.conv2 = GCNConv(64, 32)           # 64 → 32

        self.fc = nn.Linear(32, 1)             # 32 → final scalar prediction

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        # Graph convolution layer 1 — gather neighbour info
        x = F.relu(self.conv1(x, edge_index))  # [nodes, 64]

        # Graph convolution layer 2 — refine
        x = F.relu(self.conv2(x, edge_index))  # [nodes, 32]

        out = self.fc(x)                        # [nodes, 1]
        return out
