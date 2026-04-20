"""
main.py
───────
Full pipeline for the Market GNN-LSTM project.

Phases
──────
Phase 1 – Data Collection
    • Download OHLCV stock prices via yfinance
    • Scrape financial news headlines

Phase 2 – Pre-processing
    • Clean and normalise stock data
    • Run BERT-based sentiment analysis on headlines

Phase 3 – Graph Construction + Model Training
    • Build company correlation graph (NetworkX → PyG)
    • Train the Hybrid LSTM + GNN model

Phase 4 – Evaluation & Visualisation  ← NEW
    • Compare LSTM / GNN / LSTM+GNN on MSE, Trend Accuracy, Volatility Error
    • Produce market graph, prediction plots, and evaluation bar charts

Run from the project root:
    python main.py
"""

import argparse

from datetime import datetime, timedelta

from src.data_collection.get_stock_data import download_stock_data
from src.data_collection.news_scraper import fetch_news
from src.data_collection.gdelt_bulk import fetch_news_bulk
from src.data_collection.india_rss import fetch_india_rss_news
from src.preprocessing.process_stock_data import process_stock_data
from src.preprocessing.sentiment_analysis import run_sentiment_analysis
from src.graph_builder.build_graph import build_correlation_graph
from src.train import (
    train,
    build_graph_tensors,
    build_latest_sequence,
    clamp_daily_move,
    _load_model_state,
    CLOSE_IDX,
)
from src.train import DATA_DIR, FEATURES, COMPANIES, SEQ_LEN
import numpy as np
import torch
from src.models.hybrid_model import HybridModel
import pandas as pd


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Market GNN-LSTM pipeline.")
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Force model retraining even if the saved checkpoint still matches the current inputs.",
    )
    parser.add_argument(
        "--full-eval",
        action="store_true",
        help="Run the slower baseline comparison and visualisation refresh after training or cache reuse.",
    )
    parser.add_argument(
        "--skip-news",
        action="store_true",
        help="Skip the news scraping phase (use existing news_headlines.csv if available).",
    )
    parser.add_argument(
        "--refresh-news",
        action="store_true",
        help="Reprocess the full news date range even if cached bulk news rows already exist.",
    )
    parser.add_argument(
        "--bulk-news",
        action="store_true",
        help="Use bulk GDELT GKG file download instead of the DOC 2.0 API (recommended for 3+ year ranges).",
    )
    parser.add_argument(
        "--rss-news",
        action="store_true",
        help="Also fetch recent Indian market RSS feeds and merge matched headlines.",
    )
    parser.add_argument(
        "--skip-stock",
        action="store_true",
        help="Skip stock download — use existing data/raw/stock_prices.csv.",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=1095,
        help="Number of days of historical data to fetch (default: 1095, i.e., 3 years).",
    )
    parser.add_argument(
        "--predict",
        action="store_true",
        help="After executing pipeline, run inference on the latest 30-day window and output the next day's price predictions.",
    )
    args = parser.parse_args()

    start_date = (datetime.now() - timedelta(days=args.days)).strftime("%Y-%m-%d")

    print(f"\n─── Phase 1: Data Collection (from {start_date}) ──────────────────")
    if args.skip_stock:
        print("  [Skipping stock download - using existing stock_prices.csv]")
    else:
        print(download_stock_data(start=start_date))
    if args.skip_news:
        print("  [Skipping news scraping - using existing news_headlines.csv]")
    elif args.bulk_news:
        print("  [Using bulk GDELT GKG download - no API rate limits]")
        print(fetch_news_bulk(start=start_date, force_refresh=args.refresh_news))
    else:
        print(fetch_news(start=start_date))
    if args.rss_news and not args.skip_news:
        print("  [Fetching recent Indian RSS market news]")
        print(fetch_india_rss_news())

    print("\n─── Phase 2: Pre-processing ─────────────────────────────────")
    print(process_stock_data())
    print(run_sentiment_analysis())

    print("\n─── Phase 3: Graph Construction ─────────────────────────────")
    print(build_correlation_graph())

    print("\n─── Phase 3 + 4: Training · Evaluation · Visualisation ──────")
    train(force_retrain=args.retrain, run_full_evaluation=args.full_eval or None)
    
    if args.predict:
        print("\n─── Next-Day Predictions ────────────────────────────────────")
        # Ensure we have the model available
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        df = pd.read_csv(DATA_DIR / "stock_processed.csv")
        df["Date"] = pd.to_datetime(df["Date"])
        if "has_news" not in df.columns and "news_count" in df.columns:
            df["has_news"] = (pd.to_numeric(df["news_count"], errors="coerce").fillna(0) > 0).astype(int)
        df = df.sort_values("Date")
        
        import pickle
        scale_at_train = [f for f in FEATURES if f in df.columns]
        
        with open(DATA_DIR / "scalers.pkl", "rb") as f:
            scalers = pickle.load(f)
            
        # Apply strict scaling using original fitted scalers
        for company in df["company"].unique():
            mask = df["company"] == company
            scaler = scalers[company]
            df.loc[mask, scale_at_train] = scaler.transform(df.loc[mask, scale_at_train])
            
        X_latest = build_latest_sequence(df, SEQ_LEN)
        edge_index, edge_attr = build_graph_tensors(DATA_DIR / "stock_graph.gpickle")
        edge_index = edge_index.to(device)
        edge_attr = edge_attr.to(device)
        
        model = HybridModel(
            num_companies=len(COMPANIES),
            input_size=len(FEATURES),
            edge_attr_dim=edge_attr.shape[1],
        ).to(device)
        model.load_state_dict(_load_model_state(DATA_DIR / "hybrid_model.pt", device))
        model.eval()
        
        recent_seq = torch.from_numpy(X_latest).to(device)
        
        with torch.no_grad():
            preds_t = model(recent_seq, edge_index, edge_attr).squeeze(-1)
            prev_close = recent_seq[:, :, -1, CLOSE_IDX]
            preds = clamp_daily_move(preds_t, prev_close).cpu().numpy()[0]
            
        print(f"Prediction context ends at: {df['Date'].max().strftime('%Y-%m-%d')}")
        print("Normalized Next Day Predicted Values (scaled 0-1):")
        for i, company in enumerate(COMPANIES):
            print(f"  {company}: {preds[i]:.4f}")
        
        close_idx = scale_at_train.index("Close")
        print("\nPredicted Next-Day Close Price (INR):")
        for i, company in enumerate(COMPANIES):
            dummy = np.zeros((1, len(scale_at_train)))
            dummy[0, close_idx] = preds[i]
            actual_price = scalers[company].inverse_transform(dummy)[0, close_idx]
            print(f"  {company}: INR {actual_price:.2f}")

