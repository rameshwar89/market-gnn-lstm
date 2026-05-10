"""
src/evaluate.py
───────────────
Phase 4 – Evaluation module for the Hybrid LSTM + GNN stock predictor.

Compilers three model configurations on the same validation split.
All models now predict NEXT-DAY RETURN (%) instead of absolute Close price.
Predictions are then converted back to Price levels for visualization.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

_EVAL_JSON = Path(__file__).resolve().parent.parent / "data" / "processed" / "evaluation_results.json"

def compute_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean squared error across all companies and time steps."""
    return float(mean_squared_error(y_true.flatten(), y_pred.flatten()))

def compute_trend_accuracy(y_true_rets: np.ndarray, y_pred_rets: np.ndarray) -> float:
    """Fraction of correct up/down calls based on return sign."""
    # Ensure we are comparing signs of returns
    return float((np.sign(y_true_rets) == np.sign(y_pred_rets)).mean())

def compute_volatility_error(y_true_prices: np.ndarray, y_pred_prices: np.ndarray) -> float:
    """|std(actual_moves) - std(pred_moves)| averaged over stocks."""
    true_diff = np.diff(y_true_prices, axis=0)
    pred_diff = np.diff(y_pred_prices, axis=0)
    true_vol = np.std(true_diff, axis=0)
    pred_vol = np.std(pred_diff, axis=0)
    return float(np.abs(true_vol - pred_vol).mean())

def _convert_returns_to_price(rets: np.ndarray, X_ref: np.ndarray, close_idx: int) -> np.ndarray:
    """Price(t+1) = Price(t) * (1 + Return(t+1))"""
    prev_close = X_ref[:, :, -1, close_idx]
    return prev_close * (1.0 + rets)

class _LSTMOnlyPredictor(nn.Module):
    def __init__(self, num_companies: int = 5, input_size: int = 8):
        super().__init__()
        from src.models.lstm_model import StockLSTM
        self.lstm = StockLSTM(input_size=input_size)
        self.head = nn.Linear(64, 1)
        self.num_companies = num_companies
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, S, F = x.shape
        x = x.view(B * C, S, F)
        emb = self.lstm(x)
        # Apply 0.1x scaling to keep initial predictions in the return range
        return (self.head(emb) * 0.1).view(B, C, 1)

class _GNNOnlyPredictor(nn.Module):
    def __init__(self, raw_feature_dim: int = 8, edge_attr_dim: int = 2):
        super().__init__()
        from src.models.gnn_model import StockGNN
        self.proj = nn.Linear(raw_feature_dim, 64)
        self.gnn = StockGNN(edge_attr_dim=edge_attr_dim)
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        B, C, S, F = x.shape
        pooled = x.mean(dim=2).view(B * C, F)
        node_feat = torch.relu(self.proj(pooled)).view(B, C, 64)
        # Apply 0.1x scaling
        preds = [self.gnn(node_feat[i], edge_index, edge_attr) * 0.1 for i in range(B)]
        return torch.stack(preds)

def _train_baseline(model, X_train, y_train, edge_index, edge_attr, mode, epochs=30, batch_size=16):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=False)
    model.train()
    for e in range(epochs):
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            preds = model(X_batch).squeeze(-1) if mode == "lstm" else model(X_batch, edge_index, edge_attr).squeeze(-1)
            loss = criterion(preds, y_batch)
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

def evaluate_all(X_train, y_train, X_val, y_val, hybrid_model, edge_index, edge_attr, device, 
                 baseline_epochs=30, num_price_features=5, close_idx=3, max_scaled_daily_move=0.1):
    num_companies = X_train.shape[1]
    input_size = X_train.shape[-1]
    X_train_t, y_train_t = torch.from_numpy(X_train).to(device), torch.from_numpy(y_train).to(device)
    X_val_t = torch.from_numpy(X_val).to(device)
    # y_val is returns. We convert it to prices for MSE/Volatility metrics.
    y_val_prices = _convert_returns_to_price(y_val, X_val, close_idx)
    results = {}

    # 1. Hybrid Model (Already trained)
    hybrid_model.eval()
    with torch.no_grad():
        hybrid_rets = hybrid_model(X_val_t, edge_index, edge_attr).squeeze(-1).cpu().numpy()
    hybrid_preds = _convert_returns_to_price(hybrid_rets, X_val, close_idx)
    results["LSTM + GNN"] = {
        "preds": hybrid_preds,
        "mse": compute_mse(y_val_prices, hybrid_preds),
        "trend_acc": compute_trend_accuracy(y_val, hybrid_rets),
        "vol_err": compute_volatility_error(y_val_prices, hybrid_preds),
    }

    # 2. LSTM only
    print("  Training LSTM-only baseline ...", end=" ", flush=True)
    lstm_model = _LSTMOnlyPredictor(num_companies, input_size).to(device)
    _train_baseline(lstm_model, X_train_t, y_train_t, edge_index, edge_attr, "lstm", baseline_epochs)
    lstm_model.eval()
    with torch.no_grad():
        lstm_rets = lstm_model(X_val_t).squeeze(-1).cpu().numpy()
    lstm_preds = _convert_returns_to_price(lstm_rets, X_val, close_idx)
    results["LSTM"] = {
        "preds": lstm_preds,
        "mse": compute_mse(y_val_prices, lstm_preds),
        "trend_acc": compute_trend_accuracy(y_val, lstm_rets),
        "vol_err": compute_volatility_error(y_val_prices, lstm_preds),
    }
    print("done")

    # 3. GNN only
    print("  Training GNN-only baseline  ...", end=" ", flush=True)
    gnn_model = _GNNOnlyPredictor(input_size, edge_attr.shape[1]).to(device)
    _train_baseline(gnn_model, X_train_t, y_train_t, edge_index, edge_attr, "gnn", baseline_epochs)
    gnn_model.eval()
    with torch.no_grad():
        gnn_rets = gnn_model(X_val_t, edge_index, edge_attr).squeeze(-1).cpu().numpy()
    gnn_preds = _convert_returns_to_price(gnn_rets, X_val, close_idx)
    results["GNN"] = {
        "preds": gnn_preds,
        "mse": compute_mse(y_val_prices, gnn_preds),
        "trend_acc": compute_trend_accuracy(y_val, gnn_rets),
        "vol_err": compute_volatility_error(y_val_prices, gnn_preds),
    }
    print("done")

    # 4. No-News Ablation
    print("  Training no-news ablation   ...", end=" ", flush=True)
    X_train_nn, X_val_nn = X_train.copy(), X_val.copy()
    X_train_nn[..., num_price_features:], X_val_nn[..., num_price_features:] = 0, 0
    edge_attr_nn = edge_attr.clone()
    if edge_attr_nn.shape[1] > 1: edge_attr_nn[:, 1] = 0
    from src.models.hybrid_model import HybridModel
    nn_model = HybridModel(num_companies, input_size, edge_attr.shape[1]).to(device)
    _train_baseline(nn_model, torch.from_numpy(X_train_nn).to(device), y_train_t, edge_index, edge_attr_nn, "gnn", baseline_epochs)
    nn_model.eval()
    with torch.no_grad():
        nn_rets = nn_model(torch.from_numpy(X_val_nn).to(device), edge_index, edge_attr_nn).squeeze(-1).cpu().numpy()
    nn_preds = _convert_returns_to_price(nn_rets, X_val_nn, close_idx)
    results["LSTM+GNN (no news)"] = {
        "preds": nn_preds,
        "mse": compute_mse(y_val_prices, nn_preds),
        "trend_acc": compute_trend_accuracy(y_val, nn_rets),
        "vol_err": compute_volatility_error(y_val_prices, nn_preds),
    }
    print("done")

    ORDER = ["LSTM", "GNN", "LSTM+GNN (no news)", "LSTM + GNN"]
    rows = []
    serialisable = {}
    for label in ORDER:
        r = results[label]
        serialisable[label] = {"mse": float(r["mse"]), "trend_acc": float(r["trend_acc"]), "vol_err": float(r["vol_err"])}
        rows.append({"Model": label, "MSE": round(r["mse"], 6), "Trend Accuracy": f"{r['trend_acc']:.1%}", "Volatility Error": round(r["vol_err"], 6)})
    
    summary_df = pd.DataFrame(rows).set_index("Model")
    _EVAL_JSON.write_text(json.dumps(serialisable, indent=2), encoding="utf-8")
    return summary_df, results, y_val_prices

def print_table(df: pd.DataFrame) -> None:
    print("\n" + "="*80 + "\n  Phase 4 - Model Evaluation (Return-Based Targets)\n" + "="*80)
    print(df.to_string())
    print("="*80 + "\n")
