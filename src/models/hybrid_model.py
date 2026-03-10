import torch
import torch.nn as nn

from .lstm_model import StockLSTM
from .gnn_model import StockGNN


class HybridModel(nn.Module):
    """
    Hybrid LSTM + GAT-GNN model for stock trend prediction.

    Architecture
    ────────────
    1. LSTM reads each company's enriched time-series → 32-dim embedding.
    2. Direct linear head produces an LSTM baseline prediction (skip connection).
    3. GAT-GNN takes LSTM embeddings + 2-attribute edge features
       [corr_30d, news_cooccurrence] and outputs a neighbourhood
       correction term per company.
    4. Learnable gate (conditioned on LSTM embedding) controls how much
       GNN correction to apply per company. Bias initialised to -2 so
       sigmoid(-2) ≈ 0.12 — training starts near pure-LSTM and the GNN
       correction earns its contribution gradually.
    5. Final prediction = LSTM baseline + sigmoid(gate) × GNN correction.

    Args
    ────
    num_companies : number of stocks in the graph  (default 5)

    Input
    ─────
    time_series_data : Tensor [batch, num_companies, seq_len, input_size]
    edge_index       : Tensor [2, num_edges]
    edge_attr        : Tensor [num_edges, 2]  — (corr_30d, news_cooccurrence)

    Output
    ──────
    Tensor [batch, num_companies, 1]
    """

    def __init__(self, num_companies: int = 5, input_size: int = 8, edge_attr_dim: int = 2):
        super(HybridModel, self).__init__()
        self.num_companies = num_companies
        self.lstm = StockLSTM(input_size=input_size)  # temporal encoder → 32-dim

        # Direct LSTM bypass head (skip connection)
        self.lstm_head = nn.Linear(32, 1)

        # GAT-GNN: computes neighbourhood correction using edge features
        self.gnn = StockGNN(edge_attr_dim=edge_attr_dim)

        # Learnable gate: per-company scalar ∈ (0,1) from LSTM embedding.
        # sigmoid(-2) ≈ 0.12 — starts suppressed, opens as GNN proves useful.
        self.gate = nn.Linear(32, 1)
        nn.init.constant_(self.gate.bias, -2.0)

    def forward(
        self,
        time_series_data: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, num_companies, seq_len, input_size = time_series_data.shape

        # ── Step 1: LSTM — process all companies in one batched call ──
        x = time_series_data.view(batch_size * num_companies, seq_len, input_size)
        embeddings = self.lstm(x)                               # [B*C, 32]
        embeddings = embeddings.view(batch_size, num_companies, -1)  # [B, C, 32]

        # ── Step 2: Gated residual = LSTM baseline + gate * GAT correction ──
        predictions = []
        for i in range(batch_size):
            lstm_pred      = self.lstm_head(embeddings[i])                    # [C, 1]
            gate           = torch.sigmoid(self.gate(embeddings[i]))          # [C, 1]
            gnn_correction = self.gnn(embeddings[i], edge_index, edge_attr)   # [C, 1]
            predictions.append(lstm_pred + gate * gnn_correction)

        return torch.stack(predictions)  # [B, C, 1]
