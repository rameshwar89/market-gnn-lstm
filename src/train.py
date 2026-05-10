import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.hybrid_model import HybridModel
from src.evaluate import evaluate_all, print_table
from src.config import COMPANIES
from src.visualize import (
    visualize_market_graph,
    plot_predictions,
    plot_evaluation_table,
)

SEQ_LEN = 30
BATCH_SIZE = 16
EPOCHS = 90
LR = 0.001
CORR_THRESHOLD = 0.15
EARLY_STOP_PATIENCE = 15
CLOSE_IDX = 3             # index of 'Close' inside FEATURES list (OHLCV order)
DELTA_ALPHA = 1.0
SOFT_DIRECTION_ALPHA = 0.40
SOFT_DIRECTION_SCALE = 10.0
NEWS_DROPOUT_PROB = 0.25
MAX_SCALED_DAILY_MOVE = 0.15
N_PRICE_FEATURES = 12       # OHLCV + Technical indicators (all non-sentiment)
FEATURES = [
    # OHLCV
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    # Technical indicators (computed in process_stock_data)
    "return_1d",
    "volatility_7d",
    "moving_avg_7d",
    "market_return",
    # Momentum indicators (RSI, MACD, Volume Change)
    "rsi_14",
    "macd",
    "volume_change_1d",
    # Sentiment features (merged in sentiment_analysis)
    "avg_sentiment",
    "news_count",
    "news_weight",
    "direct_news_count",
    "sector_news_count",
    "macro_news_count",
    "has_news",
    "positive_ratio",
    "sentiment_momentum",
    "news_spike",
]
N_PRICE_FEATURES = 12  # OHLCV + 4 derived + RSI + MACD + vol_chg; everything beyond is news

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
MODEL_PATH = DATA_DIR / "hybrid_model.pt"
MODEL_META_PATH = DATA_DIR / "hybrid_model.meta.json"
MODEL_SOURCE_FILES = [
    Path(__file__).resolve().parent / "models" / "hybrid_model.py",
    Path(__file__).resolve().parent / "models" / "lstm_model.py",
    Path(__file__).resolve().parent / "models" / "gnn_model.py",
]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _training_signature() -> dict:
    required_files = [DATA_DIR / "stock_processed.csv", DATA_DIR / "stock_graph.gpickle", *MODEL_SOURCE_FILES]
    missing_files = [str(path) for path in required_files if not path.exists()]
    if missing_files:
        raise FileNotFoundError(f"Missing files required for training cache validation: {missing_files}")

    return {
        "companies": COMPANIES,
        "features": FEATURES,
        "seq_len": SEQ_LEN,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LR,
        "corr_threshold": CORR_THRESHOLD,
        "price_feature_count": N_PRICE_FEATURES,
        "files": {
            str(path.relative_to(Path(__file__).resolve().parent.parent)): _sha256_file(path)
            for path in required_files
        },
    }


def _load_cached_signature(meta_path: Path) -> dict | None:
    if not meta_path.exists():
        return None

    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    return payload.get("signature")


def _save_model_metadata(
    meta_path: Path,
    signature: dict,
    validation_mse: float,
    trend_acc: float,
) -> None:
    payload = {
        "signature": signature,
        "validation_mse": validation_mse,
        "trend_accuracy": trend_acc,
    }
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _load_model_state(path: Path, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)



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
    present_companies = set(df["company"].astype(str).unique())
    missing_companies = [company for company in COMPANIES if company not in present_companies]
    if missing_companies:
        raise ValueError(
            "Processed stock data is missing configured companies: "
            f"{missing_companies}. Re-run the stock download before training."
        )

    pivots = {
        feat: df.pivot_table(index="Date", columns="company", values=feat)
               .reindex(columns=COMPANIES)
               .ffill()
               .fillna(0)
        for feat in FEATURES
    }
    close_pivot_orig = df.pivot_table(index="Date", columns="company", values="Close")
    n_dates = len(close_pivot_orig)

    # Calculate Next-Day Returns directly for the target
    # This prevents the "right-shift" lag by forcing the model to predict change
    # y = (Price[t+1] - Price[t]) / Price[t]
    return_pivot = close_pivot_orig.pct_change().shift(-1).reindex(columns=COMPANIES).fillna(0)

    X_list, y_list = [], []
    for t in range(seq_len, n_dates - 1):
        sample = np.stack(
            [
                np.stack(
                    [pivots[f][comp].values[t - seq_len: t] for f in FEATURES],
                    axis=1,
                )
                for comp in COMPANIES
            ]
        )

        X_list.append(sample)
        y_list.append(return_pivot.iloc[t].values)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)
    return X, y


def build_latest_sequence(df: pd.DataFrame, seq_len: int) -> np.ndarray:
    """
    Build one inference sample from the most recent seq_len dates.

    Unlike build_sequences(), this does not reserve the final date as a known
    target, so it is the correct input for next-trading-day prediction.
    """
    missing = [feature for feature in FEATURES if feature not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns in processed stock data: {missing}")

    pivots = {
        feat: df.pivot_table(index="Date", columns="company", values=feat)
               .reindex(columns=COMPANIES)
               .ffill()
               .fillna(0)
        for feat in FEATURES
    }
    n_dates = len(pivots["Close"])
    if n_dates < seq_len:
        raise ValueError(f"Need at least {seq_len} dates for inference; found {n_dates}.")

    sample = np.stack(
        [
            np.stack(
                [pivots[f][comp].values[n_dates - seq_len: n_dates] for f in FEATURES],
                axis=1,
            )
            for comp in COMPANIES
        ]
    )
    return sample.astype(np.float32)[None, ...]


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
                data.get("volume_correlation", 0.0),
            ]
            edges += [[u_idx, v_idx], [v_idx, u_idx]]
            attrs  += [attr, attr]

    if not edges:
        for i in range(len(COMPANIES)):
            for j in range(len(COMPANIES)):
                if i != j:
                    edges.append([i, j])
                    attrs.append([1.0, 0.0, 0.0])

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    edge_attr  = torch.tensor(attrs, dtype=torch.float32)
    return edge_index, edge_attr



def trend_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Fraction of time steps where the predicted price direction
    matches the true direction (up vs. down vs. flat).
    Uses consecutive differences across the validation sequence.
    """
    true_diff = np.diff(y_true, axis=0)
    pred_diff = np.diff(y_pred, axis=0)
    correct = np.sign(true_diff) == np.sign(pred_diff)
    return float(correct.mean())


def prediction_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    direction_alpha: float = SOFT_DIRECTION_ALPHA,
) -> torch.Tensor:
    """
    Combined return-level and soft-direction loss.
    """
    # Pure Return Loss
    loss = torch.nn.functional.smooth_l1_loss(preds, targets)
    
    # direction_margin amplifies penalty near 0
    # we clamp it to 50.0 to prevent exp() overflow in softplus (inf/nan)
    direction_margin = torch.clamp(SOFT_DIRECTION_SCALE * preds * targets, max=50.0)
    direction_loss = torch.nn.functional.softplus(-direction_margin).mean()
    
    total_loss = loss + direction_alpha * direction_loss
    
    if not torch.isfinite(total_loss):
        return torch.tensor(0.001, device=preds.device, requires_grad=True)
    return total_loss


def clamp_daily_move(preds: torch.Tensor, prev_close: torch.Tensor) -> torch.Tensor:
    return prev_close + torch.clamp(
        preds - prev_close,
        min=-MAX_SCALED_DAILY_MOVE,
        max=MAX_SCALED_DAILY_MOVE,
    )


def apply_news_dropout(X_batch: torch.Tensor) -> torch.Tensor:
    if not NEWS_DROPOUT_PROB or NEWS_DROPOUT_PROB <= 0:
        return X_batch
    if X_batch.shape[-1] <= N_PRICE_FEATURES:
        return X_batch
    keep = (
        torch.rand(
            X_batch.shape[0],
            X_batch.shape[1],
            1,
            1,
            device=X_batch.device,
        )
        > NEWS_DROPOUT_PROB
    ).float()
    X_aug = X_batch.clone()
    X_aug[..., N_PRICE_FEATURES:] = X_aug[..., N_PRICE_FEATURES:] * keep
    return X_aug






def train(force_retrain: bool = False, run_full_evaluation: bool | None = None) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    df = pd.read_csv(DATA_DIR / "stock_processed.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df["company"] = df["company"].astype(str).str.upper().str.strip()
    df = df[df["company"].isin(COMPANIES)].copy()
    if df.empty:
        raise ValueError("No processed stock rows match the configured company universe.")
    if "has_news" not in df.columns and "news_count" in df.columns:
        df["has_news"] = (pd.to_numeric(df["news_count"], errors="coerce").fillna(0) > 0).astype(int)
    df = df.sort_values("Date")

    print("Using event-day news features without stale sentiment carry-forward.")

    # Normalise all training features to [0, 1] per-company so that unscaled
    # sentiment columns (news_count, news_spike, etc.) don't dominate the LSTM.
    scale_at_train = [f for f in FEATURES if f in df.columns]
    df[scale_at_train] = df[scale_at_train].astype(float)
    
    scalers = {}
    for company in df["company"].unique():
        mask = df["company"] == company
        scaler = MinMaxScaler()
        df.loc[mask, scale_at_train] = scaler.fit_transform(df.loc[mask, scale_at_train])
        scalers[company] = scaler
        
    with open(DATA_DIR / "scalers.pkl", "wb") as f:
        pickle.dump(scalers, f)

    X, y = build_sequences(df, SEQ_LEN)
    print(f"Sequences built:  {X.shape[0]} samples | "
          f"{len(COMPANIES)} companies | seq_len={SEQ_LEN}")

    split = int(0.8 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    print(f"Train: {len(X_train)} samples   Val: {len(X_val)} samples\n")

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    edge_index, edge_attr = build_graph_tensors(DATA_DIR / "stock_graph.gpickle")
    edge_index = edge_index.to(device)
    edge_attr  = edge_attr.to(device)
    print(f"Graph edges: {edge_index.shape[1]} | edge features: {edge_attr.shape[1]} (threshold={CORR_THRESHOLD})\n")

    signature = _training_signature()
    model = HybridModel(
        num_companies=len(COMPANIES),
        input_size=len(FEATURES),
        edge_attr_dim=edge_attr.shape[1],
    ).to(device)
    cached_signature = _load_cached_signature(MODEL_META_PATH)
    cache_valid = (
        not force_retrain
        and MODEL_PATH.exists()
        and cached_signature == signature
    )
    trained_now = True

    if cache_valid:
        try:
            state_dict = _load_model_state(MODEL_PATH, device)
            model.load_state_dict(state_dict)
            trained_now = False
            print(f"Reusing cached model -> {MODEL_PATH}")
        except Exception as exc:
            print(f"Cached model could not be loaded ({exc}); retraining.\n")

    if trained_now:
        if force_retrain and MODEL_PATH.exists():
            print("Forced retraining requested; ignoring cached model.\n")

        optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
        # CosineAnnealingLR smoothly reduces LR to near-zero over EPOCHS,
        # avoiding abrupt plateaus from ReduceLROnPlateau.
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=EPOCHS, eta_min=1e-5
        )

        print("-" * 65)
        print(f"{'Epoch':>6}  {'Train Loss':>12}  {'Val Loss':>10}  {'LR':>10}")
        print("-" * 65)

        best_val_loss = float("inf")
        epochs_no_improve = 0

        for epoch in range(1, EPOCHS + 1):
            model.train()
            epoch_loss = 0.0
            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)

                # Last observed Close in the window, used for move-size loss.
                prev_close = X_batch[:, :, -1, CLOSE_IDX]  # [B, num_companies]

                optimizer.zero_grad()
                model_input = apply_news_dropout(X_batch)
                predictions = model(model_input, edge_index, edge_attr).squeeze(-1)
                loss = prediction_loss(predictions, y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(train_loader)

            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for X_batch, y_batch in val_loader:
                    X_batch = X_batch.to(device)
                    y_batch = y_batch.to(device)
                    prev_close_val = X_batch[:, :, -1, CLOSE_IDX]
                    preds = model(X_batch, edge_index, edge_attr).squeeze(-1)
                    val_loss += prediction_loss(preds, y_batch).item()
            val_loss /= len(val_loader)

            scheduler.step()   # CosineAnnealingLR: no metric argument needed
            current_lr = optimizer.param_groups[0]["lr"]
            if epoch % 10 == 0 or epoch == 1:
                print(f"{epoch:>6}  {avg_loss:>12.6f}  {val_loss:>10.6f}  {current_lr:>10.6f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_no_improve = 0
                torch.save(model.state_dict(), MODEL_PATH)  # save best checkpoint
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= EARLY_STOP_PATIENCE:
                    print(f"\n  Early stopping at epoch {epoch} (no val improvement for {EARLY_STOP_PATIENCE} epochs)")
                    break

        print("-" * 65)
        # Restore best weights
        model.load_state_dict(_load_model_state(MODEL_PATH, device))

    model.eval()
    X_val_t = torch.from_numpy(X_val).to(device)
    with torch.no_grad():
        val_preds_rets = model(X_val_t, edge_index, edge_attr).squeeze(-1).cpu().numpy()

    prev_close_val = X_val[:, :, -1, CLOSE_IDX]
    val_preds_prices = prev_close_val * (1.0 + val_preds_rets)
    y_val_prices = prev_close_val * (1.0 + y_val)

    mse = mean_squared_error(y_val_prices.flatten(), val_preds_prices.flatten())
    t_acc = trend_accuracy(y_val, val_preds_rets)

    print(f"\nHybrid model - Validation MSE            : {mse:.6f}")
    print(f"Hybrid model - Trend Prediction Accuracy : {t_acc:.2%}")

    if trained_now:
        _save_model_metadata(MODEL_META_PATH, signature, mse, t_acc)
        print(f"\nBest model saved -> {MODEL_PATH}")

    if run_full_evaluation is None:
        run_full_evaluation = trained_now

    if not run_full_evaluation:
        print(
            "\nSkipping baseline retraining and visualisation refresh because the cached model matches the current inputs."
        )
        print("Use `--full-eval` to rerun the slower comparison stage.")
        return

    print("\n" + "=" * 55)
    print(" Phase 4 - Model Comparison & Visualisation")
    print("=" * 55)

    print("\nTraining baseline models for comparison...")
    summary_df, results, y_val_prices_eval = evaluate_all(
        X_train, y_train,
        X_val,   y_val,
        model, edge_index, edge_attr, device,
        num_price_features=N_PRICE_FEATURES,
        close_idx=CLOSE_IDX,
        max_scaled_daily_move=MAX_SCALED_DAILY_MOVE,
    )
    print_table(summary_df)

    print("Generating visualisations...")
    visualize_market_graph(DATA_DIR / "stock_graph.gpickle", out_dir=DATA_DIR)
    plot_predictions(y_val_prices_eval, results, companies=COMPANIES, out_dir=DATA_DIR)
    plot_evaluation_table(summary_df, out_dir=DATA_DIR)

    print("\nPhase 4 complete. Output figures saved to:", DATA_DIR)

 
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train or reuse the hybrid stock model.")
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Force a fresh training run even if a matching cached checkpoint exists.",
    )
    parser.add_argument(
        "--full-eval",
        action="store_true",
        help="Run the slower baseline comparison and regenerate plots.",
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Skip the baseline comparison even after a fresh training run.",
    )
    args = parser.parse_args()
    
    # Logic: if skip_eval is true, we explicitly pass False. 
    # Otherwise pass True if full_eval is true, else None (default behavior).
    run_eval = False if args.skip_eval else (True if args.full_eval else None)
    
    train(force_retrain=args.retrain, run_full_evaluation=run_eval)
