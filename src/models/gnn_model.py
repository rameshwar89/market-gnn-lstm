import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class StockGNN(nn.Module):
    """
    Graph Attention Network conditioned on multi-attribute edge features.

    Architecture upgrade (v2)
    ─────────────────────────
    • Accepts 64-dim node embeddings from the upgraded LSTM (was 32).
    • Wider intermediate channels: conv1 outputs 32×4 heads = 128-dim (was 16×4=64).
    • conv2 compresses back to 64-dim with a single head.
    • Skip / residual connection: projects input directly to 64-dim and adds it
      to the GNN output, stabilising gradients in early training.

    Each node  = one company
    Node feat  = 64-dim LSTM embedding
    Edge feat  = [corr_30d, news_cooccurrence, volume_correlation]  (3-dim)

    Input  : x [num_companies, 64], edge_index [2, E], edge_attr [E, 3]
    Output : [num_companies, 1]  — correction term per company
    """

    def __init__(self, input_dim: int = 64, edge_attr_dim: int = 3, heads: int = 4):
        super(StockGNN, self).__init__()

        self.conv1 = GATConv(
            input_dim, 32, heads=heads,
            edge_dim=edge_attr_dim, concat=True, dropout=0.1,
        )
        self.conv2 = GATConv(
            32 * heads, 64, heads=1,
            edge_dim=edge_attr_dim, concat=False, dropout=0.1,
        )

        # Residual skip: map input directly to output dimension
        self.skip = nn.Linear(input_dim, 64, bias=False)

        self.fc = nn.Linear(64, 1)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        residual = self.skip(x)                            # [N, 64]
        x = F.elu(self.conv1(x, edge_index, edge_attr))   # [N, 128]
        x = F.elu(self.conv2(x, edge_index, edge_attr))   # [N, 64]
        x = x + residual                                   # residual connection
        return self.fc(x)                                  # [N, 1]
