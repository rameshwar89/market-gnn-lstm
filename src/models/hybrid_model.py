import torch
import torch.nn as nn

from .lstm_model import StockLSTM
from .gnn_model import StockGNN


class HybridModel(nn.Module):
    """
    Hybrid LSTM + GAT-GNN model for stock trend prediction.
    Outputs the PREDICTED RETURN (%) for the next day.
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
            
            # ── Stabilization ──
            # Our target is a Return (±0.05). Scaling by 0.1 ensures the 
            # initial model outputs match the target scale exactly, 
            # preventing gradient explosion / nan loss.
            res = 0.1 * (lstm_pred + gate * gnn_correction)
            predictions.append(res)

        return torch.stack(predictions)
