import torch
import torch.nn as nn


class StockLSTM(nn.Module):
    """
    LSTM encoder with temporal attention for per-company time-series embedding.

    Architecture
    ────────────
    • 3-layer LSTM (hidden=128) for richer temporal modelling vs the old 2-layer/64.
    • Bahdanau-style temporal attention — scores each of the 30 time-steps so
      early signals (e.g. a news spike 3 weeks ago) are not discarded.
    • LayerNorm + ReLU projection to a stable 64-dim compact embedding.

    Input  : [batch, seq_len, input_size]
    Output : [batch, 64]
    """

    def __init__(self, input_size: int = 17, hidden_size: int = 128, num_layers: int = 3):
        super(StockLSTM, self).__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3 if num_layers > 1 else 0.0,
        )

        # Temporal attention: one scalar score per time-step
        self.attn = nn.Linear(hidden_size, 1)

        # Project to 64-dim embedding with LayerNorm stability
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)                        # [B, seq_len, hidden]

        # Temporal attention pooling over all 30 time-steps
        attn_scores  = self.attn(lstm_out)                # [B, seq_len, 1]
        attn_weights = torch.softmax(attn_scores, dim=1)  # normalise across time
        context      = (attn_weights * lstm_out).sum(dim=1)  # [B, hidden]

        return self.fc(context)                           # [B, 64]
