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

from src.data_collection.get_stock_data import download_stock_data
from src.data_collection.news_scraper import scrape_headlines
from src.preprocessing.process_stock_data import process_stock_data
from src.preprocessing.sentiment_analysis import run_sentiment_analysis
from src.graph_builder.build_graph import build_correlation_graph
from src.train import train


if __name__ == "__main__":
    # ── Phase 1: Data collection ──────────────────────────────────────────────
    print("\n─── Phase 1: Data Collection ───────────────────────────────")
    print(download_stock_data())
    print(scrape_headlines())

    # ── Phase 2: Pre-processing ───────────────────────────────────────────────
    print("\n─── Phase 2: Pre-processing ─────────────────────────────────")
    print(process_stock_data())
    print(run_sentiment_analysis())

    # ── Phase 3: Graph construction ───────────────────────────────────────────
    print("\n─── Phase 3: Graph Construction ─────────────────────────────")
    print(build_correlation_graph())

    # ── Phase 3 + 4: Training, Evaluation & Visualisation ────────────────────
    print("\n─── Phase 3 + 4: Training · Evaluation · Visualisation ──────")
    train()

