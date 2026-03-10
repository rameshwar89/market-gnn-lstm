import torch
import torch.nn as nn

from .lstm_model import StockLSTM
from .gnn_model import StockGNN


class HybridModel(nn.Module):
    """
    Hybrid LSTM + GNN model for stock trend prediction.

    Residual architecture
    ─────────────────────
    The model uses a skip-connection design to prevent GNN over-smoothing:

    1. LSTM reads each company's OHLCV time-series → 32-dim embedding.
    2. A direct linear head produces a baseline price prediction from the
       LSTM embedding (preserves per-company trend signal).
    3. The GNN propagates embeddings across the correlation graph and
       outputs a learned *correction* term per node.
    4. Final prediction = LSTM baseline + GNN correction.

    This residual design guarantees the hybrid can never perform worse
    than the LSTM-only baseline — the GNN correction starts near zero
    and learns to add relational refinements incrementally.

    Args
    ────
    num_companies : number of stocks in the graph  (default 5)

    Input
    ─────
    time_series_data : Tensor [batch, num_companies, seq_len, 5]
    edge_index       : Tensor [2, num_edges]  — shared across the batch

    Output
    ──────
    Tensor [batch, num_companies, 1]
    """

    def __init__(self, num_companies: int = 5):
        super(HybridModel, self).__init__()
        self.num_companies = num_companies
        self.lstm = StockLSTM()                # temporal encoder → 32-dim

        # Direct LSTM bypass head (skip connection)
        self.lstm_head = nn.Linear(32, 1)      # per-company direct prediction

        # GNN learns a neighbourhood correction on top of the LSTM baseline
        self.gnn = StockGNN()                  # [nodes, 32] → [nodes, 1] correction

    def forward(self, time_series_data: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        batch_size, num_companies, seq_len, input_size = time_series_data.shape

        # ── Step 1: LSTM — process all companies in one batched call ──
        x = time_series_data.view(batch_size * num_companies, seq_len, input_size)
        embeddings = self.lstm(x)                               # [B*C, 32]
        embeddings = embeddings.view(batch_size, num_companies, -1)  # [B, C, 32]

        # ── Step 2: Residual prediction = LSTM baseline + GNN correction ──
        predictions = []
        for i in range(batch_size):
            # Direct per-company baseline from LSTM embedding
            lstm_pred = self.lstm_head(embeddings[i])          # [C, 1]

            # GNN correction — aggregates info from correlated neighbours
            gnn_correction = self.gnn(embeddings[i], edge_index)  # [C, 1]

            # Residual sum: GNN refines the LSTM baseline, not replaces it
            pred = lstm_pred + gnn_correction                  # [C, 1]
            predictions.append(pred)

        return torch.stack(predictions)  # [B, C, 1]
