import torch
import torch.nn as nn

from .lstm_model import StockLSTM
from .gnn_model import StockGNN


class HybridModel(nn.Module):
    """
    Hybrid LSTM + GAT-GNN model for stock trend prediction.

    Architecture (v2 — upgraded embedding dim: 32 → 64)
    ────────────
    1. LSTM reads each company's enriched time-series → 32-dim embedding.
    2. Direct linear head produces an LSTM baseline prediction (skip connection).
    3. GAT-GNN takes LSTM embeddings + edge features
       [corr_30d, news_cooccurrence, volume_correlation] and outputs a neighbourhood
       correction term per company.
    4. Learnable gate (conditioned on LSTM embedding) controls how much
       GNN correction to apply per company. Bias initialised to -2 so
       sigmoid(-2) ≈ 0.12 — training starts near pure-LSTM and the GNN
       correction earns its contribution gradually.
    5. Final prediction = LSTM baseline + sigmoid(gate) × GNN correction.

    Args
    ────
    num_companies : number of stocks in the graph

    Input
    ─────
    time_series_data : Tensor [batch, num_companies, seq_len, input_size]
    edge_index       : Tensor [2, num_edges]
    edge_attr        : Tensor [num_edges, 3]

    Output
    ──────
    Tensor [batch, num_companies, 1]
    """

    def __init__(self, num_companies: int = 5, input_size: int = 8, edge_attr_dim: int = 2):
        super(HybridModel, self).__init__()
        self.num_companies = num_companies
        self.lstm = StockLSTM(input_size=input_size)

        self.lstm_head = nn.Linear(64, 1)

        self.gnn = StockGNN(edge_attr_dim=edge_attr_dim)

        self.gate = nn.Linear(64, 1)
        nn.init.constant_(self.gate.bias, -2.0)

    def forward(
        self,
        time_series_data: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, num_companies, seq_len, input_size = time_series_data.shape

        x = time_series_data.view(batch_size * num_companies, seq_len, input_size)
        embeddings = self.lstm(x)
        embeddings = embeddings.view(batch_size, num_companies, -1)

        predictions = []
        for i in range(batch_size):
            lstm_pred      = self.lstm_head(embeddings[i])
            gate           = torch.sigmoid(self.gate(embeddings[i]))
            gnn_correction = self.gnn(embeddings[i], edge_index, edge_attr)
            predictions.append(lstm_pred + gate * gnn_correction)

        return torch.stack(predictions)
