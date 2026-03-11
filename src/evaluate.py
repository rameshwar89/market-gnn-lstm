"""
src/evaluate.py
───────────────
Phase 4 – Evaluation module for the Hybrid LSTM + GNN stock predictor.

Compares three model configurations on the same validation split:
  • LSTM only  – temporal features, direct linear head (no graph propagation)
  • GNN  only  – graph propagation on mean-pooled raw features (no LSTM)
  • LSTM + GNN – full hybrid pipeline (primary model, already trained)

Metrics reported
────────────────
  • Mean Squared Error (MSE)         – raw prediction error
  • Trend Prediction Accuracy (%)    – fraction of correct up/down calls
  • Volatility Error                 – |std(Δpred) − std(Δactual)| averaged
                                       over companies; lower = better

Usage (called from src/train.py after the main training run)
─────
    from src.evaluate import evaluate_all, print_table

    summary_df, results = evaluate_all(
        X_train, y_train, X_val, y_val,
        hybrid_model, edge_index, device,
    )
    print_table(summary_df)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ═══════════════════════════════════════════════════════════════════════════════
#  Metric helpers
# ═══════════════════════════════════════════════════════════════════════════════

def compute_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean squared error across all companies and time steps."""
    return float(mean_squared_error(y_true.flatten(), y_pred.flatten()))


def compute_trend_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Fraction of consecutive time-step pairs where the predicted price direction
    (up / flat / down) matches the actual direction.

    Works on arrays of shape [N, num_companies]; direction is computed across
    the N (time) axis.
    """
    true_diff = np.diff(y_true, axis=0)          # [N-1, companies]
    pred_diff = np.diff(y_pred, axis=0)
    return float((np.sign(true_diff) == np.sign(pred_diff)).mean())


def compute_volatility_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Measures how accurately the model captures market volatility.

    Computed as the mean (over companies) of:
        |std(Δpred_company) − std(Δactual_company)|

    where Δ denotes consecutive differences.  Lower is better.
    """
    true_vol = np.std(np.diff(y_true, axis=0), axis=0)   # [companies]
    pred_vol = np.std(np.diff(y_pred, axis=0), axis=0)
    return float(np.abs(true_vol - pred_vol).mean())


# ═══════════════════════════════════════════════════════════════════════════════
#  Baseline model wrappers
# ═══════════════════════════════════════════════════════════════════════════════

class _LSTMOnlyPredictor(nn.Module):
    """
    LSTM encoder with a direct linear prediction head.
    No graph convolution — pure temporal modelling.

    Input  : [batch, num_companies, seq_len, input_features]
    Output : [batch, num_companies, 1]
    """

    def __init__(self, num_companies: int = 5, input_size: int = 8):
        super().__init__()
        from src.models.lstm_model import StockLSTM   # avoid circular at module level
        self.lstm = StockLSTM(input_size=input_size)  # outputs [B*C, 32]
        self.head = nn.Linear(32, 1)
        self.num_companies = num_companies

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, S, F = x.shape
        x = x.view(B * C, S, F)
        emb = self.lstm(x)             # [B*C, 32]
        out = self.head(emb)           # [B*C, 1]
        return out.view(B, C, 1)


class _GNNOnlyPredictor(nn.Module):
    """
    GNN applied directly on mean-pooled enriched features.
    No LSTM — pure graph-based spatial modelling.

    Input  : [batch, num_companies, seq_len, input_features], edge_index
    Output : [batch, num_companies, 1]
    """

    def __init__(self, raw_feature_dim: int = 8, edge_attr_dim: int = 2):
        super().__init__()
        from src.models.gnn_model import StockGNN
        # Project enriched mean-pooled features to the 32-dim space StockGNN expects
        self.proj = nn.Linear(raw_feature_dim, 32)
        self.gnn = StockGNN(edge_attr_dim=edge_attr_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        B, C, S, F = x.shape
        # Mean-pool over sequence dimension → [B, C, F]
        pooled = x.mean(dim=2)
        pooled = pooled.view(B * C, F)
        node_feat = torch.relu(self.proj(pooled))   # [B*C, 32]
        node_feat = node_feat.view(B, C, 32)

        preds = []
        for i in range(B):
            preds.append(self.gnn(node_feat[i], edge_index, edge_attr))   # [C, 1]
        return torch.stack(preds)                               # [B, C, 1]


# ═══════════════════════════════════════════════════════════════════════════════
#  Training helper for baseline models
# ═══════════════════════════════════════════════════════════════════════════════

def _train_baseline(
    model: nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    mode: str,            # "lstm" | "gnn"
    epochs: int = 30,
    batch_size: int = 16,
) -> None:
    """
    Quick training loop for a baseline model.

    Uses a mini-batch DataLoader so large validation sets do not OOM.
    `mode` selects whether `edge_index` and `edge_attr` are forwarded.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=False,
    )

    model.train()
    for _ in range(epochs):
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            if mode == "lstm":
                preds = model(X_batch).squeeze(-1)                        # [B, C]
            else:
                preds = model(X_batch, edge_index, edge_attr).squeeze(-1) # [B, C]
            loss = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()


# ═══════════════════════════════════════════════════════════════════════════════
#  Main evaluation function
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_all(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    hybrid_model: nn.Module,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    device: torch.device,
    baseline_epochs: int = 30,
    num_price_features: int = 5,
) -> tuple[pd.DataFrame, dict]:
    """
    Train and evaluate four model variants using the same data splits.

    Baselines (LSTM-only, GNN-only, LSTM+GNN no-news) are trained from scratch
    on the training split so the comparison is fair.  The hybrid model is
    assumed to be already trained.

    Parameters
    ──────────
    X_train, y_train    : training data  (numpy arrays)
    X_val,   y_val      : validation data (numpy arrays)
    hybrid_model        : already-trained HybridModel instance
    edge_index          : graph connectivity tensor on `device`
    device              : torch device
    baseline_epochs     : epochs used for the quick-train of baseline models
    num_price_features  : number of leading OHLCV columns in the feature axis.
                          Everything beyond this index is treated as a news
                          feature and zeroed for the no-news ablation.

    Returns
    ───────
    summary_df : pd.DataFrame  — comparison table (indexed by model name)
    results    : dict          — per-model dict with keys
                                 {"preds": np.ndarray [N, C], "mse": float, …}
    """
    num_companies = X_train.shape[1]
    input_size = X_train.shape[-1]

    X_train_t = torch.from_numpy(X_train).to(device)
    y_train_t = torch.from_numpy(y_train).to(device)
    X_val_t   = torch.from_numpy(X_val).to(device)

    results: dict[str, dict] = {}

    # ── 1. Hybrid LSTM + GNN (primary model, already trained) ────────────────
    hybrid_model.eval()
    with torch.no_grad():
        hybrid_preds = (
            hybrid_model(X_val_t, edge_index, edge_attr).squeeze(-1).cpu().numpy()
        )   # [N_val, C]
    results["LSTM + GNN"] = {
        "preds":     hybrid_preds,
        "mse":       compute_mse(y_val, hybrid_preds),
        "trend_acc": compute_trend_accuracy(y_val, hybrid_preds),
        "vol_err":   compute_volatility_error(y_val, hybrid_preds),
    }

    # ── 2. LSTM-only baseline ─────────────────────────────────────────────────
    print("  Training LSTM-only baseline ...", end=" ", flush=True)
    lstm_model = _LSTMOnlyPredictor(
        num_companies=num_companies,
        input_size=input_size,
    ).to(device)
    _train_baseline(
        lstm_model, X_train_t, y_train_t, edge_index, edge_attr,
        mode="lstm", epochs=baseline_epochs,
    )
    lstm_model.eval()
    with torch.no_grad():
        lstm_preds = lstm_model(X_val_t).squeeze(-1).cpu().numpy()
    results["LSTM"] = {
        "preds":     lstm_preds,
        "mse":       compute_mse(y_val, lstm_preds),
        "trend_acc": compute_trend_accuracy(y_val, lstm_preds),
        "vol_err":   compute_volatility_error(y_val, lstm_preds),
    }
    print("done")

    # ── 3. GNN-only baseline ──────────────────────────────────────────────────
    print("  Training GNN-only baseline  ...", end=" ", flush=True)
    gnn_model = _GNNOnlyPredictor(
        raw_feature_dim=input_size,
        edge_attr_dim=edge_attr.shape[1],
    ).to(device)
    _train_baseline(
        gnn_model, X_train_t, y_train_t, edge_index, edge_attr,
        mode="gnn", epochs=baseline_epochs,
    )
    gnn_model.eval()
    with torch.no_grad():
        gnn_preds = gnn_model(X_val_t, edge_index, edge_attr).squeeze(-1).cpu().numpy()
    results["GNN"] = {
        "preds":     gnn_preds,
        "mse":       compute_mse(y_val, gnn_preds),
        "trend_acc": compute_trend_accuracy(y_val, gnn_preds),
        "vol_err":   compute_volatility_error(y_val, gnn_preds),
    }
    print("done")

    # ── 4. Ablation: LSTM+GNN with news features zeroed out ───────────────────
    # Trains the same hybrid architecture from scratch but with every feature
    # column beyond `num_price_features` set to zero.  The MSE/trend-accuracy
    # gap vs the full model shows the news features' direct contribution.
    print("  Training no-news ablation   ...", end=" ", flush=True)
    X_train_no_news = X_train.copy()
    X_train_no_news[..., num_price_features:] = 0.0
    X_val_no_news = X_val.copy()
    X_val_no_news[..., num_price_features:] = 0.0
    X_train_no_news_t = torch.from_numpy(X_train_no_news).to(device)
    X_val_no_news_t   = torch.from_numpy(X_val_no_news).to(device)

    from src.models.hybrid_model import HybridModel  # local import to avoid circular
    no_news_model = HybridModel(
        num_companies=num_companies,
        input_size=input_size,
        edge_attr_dim=edge_attr.shape[1],
    ).to(device)
    _train_baseline(
        no_news_model, X_train_no_news_t, y_train_t, edge_index, edge_attr,
        mode="gnn", epochs=baseline_epochs,
    )
    no_news_model.eval()
    with torch.no_grad():
        no_news_preds = no_news_model(X_val_no_news_t, edge_index, edge_attr).squeeze(-1).cpu().numpy()
    results["LSTM+GNN (no news)"] = {
        "preds":     no_news_preds,
        "mse":       compute_mse(y_val, no_news_preds),
        "trend_acc": compute_trend_accuracy(y_val, no_news_preds),
        "vol_err":   compute_volatility_error(y_val, no_news_preds),
    }
    print("done")

    # ── Build summary DataFrame ───────────────────────────────────────────────
    ORDER = ["LSTM", "GNN", "LSTM+GNN (no news)", "LSTM + GNN"]
    rows = []
    for label in ORDER:
        r = results[label]
        news_delta = ""
        if label == "LSTM + GNN":
            # Show improvement over the no-news ablation
            delta_mse = results["LSTM+GNN (no news)"]["mse"] - r["mse"]
            delta_acc = r["trend_acc"] - results["LSTM+GNN (no news)"]["trend_acc"]
            news_delta = f"MSE Δ {delta_mse:+.6f}  Acc Δ {delta_acc:+.1%}"
        rows.append({
            "Model":            label,
            "MSE":              round(r["mse"], 6),
            "Trend Accuracy":   f"{r['trend_acc']:.1%}",
            "Volatility Error": round(r["vol_err"], 6),
            "News Contribution": news_delta,
        })
    summary_df = pd.DataFrame(rows).set_index("Model")

    return summary_df, results


# ═══════════════════════════════════════════════════════════════════════════════
#  Console display
# ═══════════════════════════════════════════════════════════════════════════════

def print_table(df: pd.DataFrame) -> None:
    """Pretty-print the evaluation comparison table to stdout."""
    line = "═" * 80
    print(f"\n{line}")
    print("  Phase 4 — Model Evaluation Results")
    print(line)
    print(f"  {'Model':<22} {'MSE':>10} {'Trend Acc':>12} {'Vol Error':>12}  News Contribution")
    print("─" * 80)
    for model_name, row in df.iterrows():
        news = row.get("News Contribution", "")
        print(
            f"  {model_name:<22} "
            f"{row['MSE']:>10} "
            f"{row['Trend Accuracy']:>12} "
            f"{row['Volatility Error']:>12}"
            + (f"  ← {news}" if news else "")
        )
    print(f"{line}\n")
