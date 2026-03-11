"""
src/train.py
────────────
End-to-end training script for the Hybrid LSTM + GNN model.

Run from the project root:
    python src/train.py

What this script does
─────────────────────
Phase 3 – Model training
  1. Loads processed stock data  (data/processed/stock_processed.csv)
  2. Builds sliding-window sequences for each company
  3. Loads the correlation graph  (data/processed/stock_graph.gpickle)
  4. Trains the HybridModel (LSTM + GNN) for 50 epochs
  5. Saves the trained model to  data/processed/hybrid_model.pt

Phase 4 – Evaluation & Visualisation
  6. Evaluates three model variants on the held-out validation set:
       • LSTM only   → MSE, Trend Accuracy, Volatility Error
       • GNN only    → MSE, Trend Accuracy, Volatility Error
       • LSTM + GNN  → MSE, Trend Accuracy, Volatility Error  (primary model)
  7. Prints a formatted comparison table to stdout
  8. Saves four figures to data/processed/:
       • market_graph.png      – company correlation graph
       • prediction_plots.png  – actual victed price per company
       • evaluation_chart.png  – bar-chart comparison of all metrics
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from sklearn.metrics import mean_squared_error
from torch.utils.data import DataLoader, TensorDataset

# Allow running as `python src/train.py` from the project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.hybrid_model import HybridModel  # noqa: E402
from src.evaluate import evaluate_all, print_table  # noqa: E402
from src.visualize import (  # noqa: E402
    visualize_market_graph,
    plot_predictions,
    plot_evaluation_table,
)

# ── Hyper-parameters ────────────────────────────────────────────────────────
SEQ_LEN = 30          # days of history fed to the LSTM
BATCH_SIZE = 16
EPOCHS = 50
LR = 0.001
CORR_THRESHOLD = 0.3  # minimum correlation to draw an edge
COMPANIES = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]
FEATURES = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "avg_sentiment",
    "news_count",
    "positive_ratio",
    "sentiment_momentum",  # short-term vs medium-term sentiment divergence
    "news_spike",          # rolling z-score of news volume (event signal)
]
# Number of pure price/volume features that appear first in FEATURES.
# Everything from this index onward is a news-derived feature and will be
# zeroed out in the no-news ablation study.
N_PRICE_FEATURES = 5  # Open, High, Low, Close, Volume

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"


# ── Data helpers ─────────────────────────────────────────────────────────────

def build_sequences(df: pd.DataFrame, seq_len: int):
    """
    Create sliding-window input/target pairs aligned across all companies.

    For each time step t (starting at seq_len):
      X[t] = enriched daily features for all companies over the window [t-seq_len, t)
      y[t] = next-day Close price for every company  (t+1)

    Returns
    ───────
    X : ndarray  [N, num_companies, seq_len, num_features]
    y : ndarray  [N, num_companies]
    """
    missing = [feature for feature in FEATURES if feature not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns in processed stock data: {missing}")

    # One pivot table per feature → easy column alignment per company
    pivots = {
        feat: df.pivot_table(index="Date", columns="company", values=feat)
               .reindex(columns=COMPANIES)
               .ffill()
               .fillna(0)
        for feat in FEATURES
    }
    close_pivot = pivots["Close"]
    n_dates = len(close_pivot)

    X_list, y_list = [], []
    for t in range(seq_len, n_dates - 1):
        # Stack features for each company → [num_companies, seq_len, num_features]
        sample = np.stack(
            [
                np.stack(
                    [pivots[f][comp].values[t - seq_len: t] for f in FEATURES],
                    axis=1,
                )
                for comp in COMPANIES
            ]
        )  # [companies, seq_len, num_features]

        X_list.append(sample)
        y_list.append(close_pivot.iloc[t + 1].values)  # [companies]

    X = np.array(X_list, dtype=np.float32)  # [N, companies, seq_len, num_features]
    y = np.array(y_list, dtype=np.float32)  # [N, companies]
    return X, y


def build_graph_tensors(
    graph_path: Path, threshold: float = CORR_THRESHOLD
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Load the NetworkX graph and return PyG-compatible edge tensors.

    Returns
    -------
    edge_index : LongTensor  [2, E]
    edge_attr  : FloatTensor [E, 2]  -- (corr_30d, news_cooccurrence)
    """
    with graph_path.open("rb") as f:
        G = pickle.load(f)

    company_to_idx = {c: i for i, c in enumerate(COMPANIES)}
    edges, attrs = [], []

    for u, v, data in G.edges(data=True):
        u_idx = company_to_idx.get(u)
        v_idx = company_to_idx.get(v)
        if u_idx is None or v_idx is None:
            continue
        weight = abs(data.get("weight", 1.0))
        if weight >= threshold:
            attr = [
                data.get("corr_30d", weight),
                data.get("news_cooccurrence", 0.0),
            ]
            edges += [[u_idx, v_idx], [v_idx, u_idx]]
            attrs  += [attr, attr]  # undirected -- same features both directions

    if not edges:
        # Fallback: fully connected graph
        for i in range(len(COMPANIES)):
            for j in range(len(COMPANIES)):
                if i != j:
                    edges.append([i, j])
                    attrs.append([1.0, 0.0])

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()  # [2, E]
    edge_attr  = torch.tensor(attrs, dtype=torch.float32)                 # [E, 2]
    return edge_index, edge_attr


# ── Metric helpers ────────────────────────────────────────────────────────────

def trend_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Fraction of time steps where the predicted price direction
    matches the true direction (up vs. down vs. flat).
    Uses consecutive differences across the validation sequence.
    """
    true_diff = np.diff(y_true, axis=0)   # [N-1, companies]
    pred_diff = np.diff(y_pred, axis=0)
    correct = np.sign(true_diff) == np.sign(pred_diff)
    return float(correct.mean())





# ── Main training function ────────────────────────────────────────────────────

def train() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # ── 1. Load & prepare data ────────────────────────────────────────────────
    df = pd.read_csv(DATA_DIR / "stock_processed.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date")

    X, y = build_sequences(df, SEQ_LEN)
    print(f"Sequences built:  {X.shape[0]} samples | "
          f"{len(COMPANIES)} companies | seq_len={SEQ_LEN}")

    # Temporal split — no shuffle to preserve time order
    split = int(0.8 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    print(f"Train: {len(X_train)} samples   Val: {len(X_val)} samples\n")

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    # ── 2. Build graph ────────────────────────────────────────────────────────
    edge_index, edge_attr = build_graph_tensors(DATA_DIR / "stock_graph.gpickle")
    edge_index = edge_index.to(device)
    edge_attr  = edge_attr.to(device)
    print(f"Graph edges: {edge_index.shape[1]} | edge features: {edge_attr.shape[1]} (threshold={CORR_THRESHOLD})\n")

    # ── 3. Model / optimiser / loss ───────────────────────────────────────────
    model = HybridModel(
        num_companies=len(COMPANIES),
        input_size=len(FEATURES),
        edge_attr_dim=edge_attr.shape[1],
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10
    )
    criterion = torch.nn.MSELoss()

    # ── 4. Training loop ──────────────────────────────────────────────────────
    print("-" * 50)
    print(f"{'Epoch':>6}  {'Train Loss':>12}  {'LR':>10}")
    print("-" * 50)

    model.train()
    for epoch in range(1, EPOCHS + 1):
        epoch_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)   # [B, companies, seq_len, num_features]
            y_batch = y_batch.to(device)   # [B, companies]

            optimizer.zero_grad()
            predictions = model(X_batch, edge_index, edge_attr)   # [B, companies, 1]
            predictions = predictions.squeeze(-1)      # [B, companies]
            loss = criterion(predictions, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        scheduler.step(avg_loss)          # reduce LR when loss plateaus
        current_lr = optimizer.param_groups[0]["lr"]
        if epoch % 10 == 0 or epoch == 1:
            print(f"{epoch:>6}  {avg_loss:>12.6f}  {current_lr:>10.6f}")

    print("-" * 50)

    # ── 5. Evaluation (quick sanity check on hybrid model) ──────────────────
    model.eval()
    X_val_t = torch.from_numpy(X_val).to(device)
    with torch.no_grad():
        val_preds = model(X_val_t, edge_index, edge_attr).squeeze(-1).cpu().numpy()

    mse = mean_squared_error(y_val.flatten(), val_preds.flatten())
    t_acc = trend_accuracy(y_val, val_preds)

    print(f"\nHybrid model — Validation MSE            : {mse:.6f}")
    print(f"Hybrid model — Trend Prediction Accuracy : {t_acc:.2%}")

    # ── 6. Save model ─────────────────────────────────────────────────────────
    model_path = DATA_DIR / "hybrid_model.pt"
    torch.save(model.state_dict(), model_path)
    print(f"\nModel saved → {model_path}")

    # ══════════════════════════════════════════════════════════════════════════
    #  Phase 4 – Full evaluation + visualisation
    # ══════════════════════════════════════════════════════════════════════════
    print("\n" + "═" * 55)
    print(" Phase 4 – Model Comparison & Visualisation")
    print("═" * 55)

    # 7. Compare LSTM / GNN / LSTM+GNN (no news) / LSTM+GNN on the same validation split
    print("\nTraining baseline models for comparison…")
    summary_df, results = evaluate_all(
        X_train, y_train,
        X_val,   y_val,
        model, edge_index, edge_attr, device,
        num_price_features=N_PRICE_FEATURES,
    )
    print_table(summary_df)

    # 8. Visualisations
    print("Generating visualisations…")
    visualize_market_graph(DATA_DIR / "stock_graph.gpickle", out_dir=DATA_DIR)
    plot_predictions(y_val, results, companies=COMPANIES, out_dir=DATA_DIR)
    plot_evaluation_table(summary_df, out_dir=DATA_DIR)

    print("\nPhase 4 complete. Output figures saved to:", DATA_DIR)


if __name__ == "__main__":
    train()
