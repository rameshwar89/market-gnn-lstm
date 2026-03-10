import torch
import torch.nn as nn


class StockLSTM(nn.Module):
    """
    LSTM encoder that reads a time series of OHLCV values for one company
    and outputs a fixed-size embedding representing its temporal behaviour.

    Input  shape : [batch, seq_len, input_size]   (input_size = 5 for OHLCV)
    Output shape : [batch, 32]                     (compact temporal embedding)
    """

    def __init__(self, input_size: int = 5, hidden_size: int = 64, num_layers: int = 2):
        super(StockLSTM, self).__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0.0,  # dropout between stacked layers
        )

        # Project the last hidden state down to a 32-dim embedding
        self.fc = nn.Linear(hidden_size, 32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq_len, input_size]

        lstm_out, _ = self.lstm(x)          # [batch, seq_len, hidden_size]
        last_hidden = lstm_out[:, -1, :]    # take only the LAST timestep → [batch, hidden_size]
        embedding = self.fc(last_hidden)    # [batch, 32]

        return embedding
