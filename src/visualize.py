"""
src/visualize.py
────────────────
Phase 4 – Visualization module for the Market GNN-LSTM project.

Produces four saved figures and shows them interactively:

  1. market_graph.png        – Company relationship / correlation graph
  2. prediction_plots.png    – Actual vs predicted price overlay per company
  3. evaluation_chart.png    – Side-by-side bar charts for all three metrics
  4. (Inline)                – Trend-accuracy comparison across models

Usage (called from src/train.py after evaluation)
─────
    from src.visualize import (
        visualize_market_graph,
        plot_predictions,
        plot_evaluation_table,
    )

    visualize_market_graph(graph_path)
    plot_predictions(y_val, results, companies=COMPANIES)
    plot_evaluation_table(summary_df)
"""

from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — avoids blocking plt.show()
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import numpy as np
import pandas as pd

# Default paths (can be overridden by callers)
_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
_COMPANIES = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]

# Consistent colour palette for the three models
_MODEL_COLORS = {
    "Actual":     "#4472C4",   # blue
    "LSTM":       "#ED7D31",   # orange
    "GNN":        "#70AD47",   # green
    "LSTM + GNN": "#FF0000",   # red  (primary model — stands out)
}


# ═══════════════════════════════════════════════════════════════════════════════
#  1. Market graph visualization
# ═══════════════════════════════════════════════════════════════════════════════

def visualize_market_graph(
    graph_path: Path = _DATA_DIR / "stock_graph.gpickle",
    out_dir: Path = _DATA_DIR,
) -> None:
    """
    Draw the stock correlation graph.

    Nodes  = companies
    Edges  = correlation strength (thicker / darker = stronger relationship)
    Labels = correlation coefficient printed on each edge
    """
    with graph_path.open("rb") as f:
        G = pickle.load(f)

    pos = nx.spring_layout(G, seed=42)
    weights = np.array([abs(G[u][v].get("weight", 0.5)) for u, v in G.edges()])

    fig, ax = plt.subplots(figsize=(9, 7))

    # Nodes
    nx.draw_networkx_nodes(
        G, pos,
        node_color="#2E75B6",
        node_size=1600,
        ax=ax,
    )
    nx.draw_networkx_labels(G, pos, font_color="white", font_size=11, ax=ax)

    # Edges — width and alpha scale with correlation strength
    nx.draw_networkx_edges(
        G, pos,
        width=weights * 5,
        edge_color="gray",
        alpha=0.65,
        ax=ax,
    )

    # Edge weight labels
    edge_labels = {
        (u, v): f"{G[u][v].get('weight', 0):.2f}"
        for u, v in G.edges()
    }
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=8, ax=ax)

    ax.set_title(
        "Market Graph – Company Correlation Structure",
        fontsize=14, fontweight="bold", pad=15,
    )
    ax.axis("off")

    # Legend
    legend_elements = [
        mpatches.Patch(color="#2E75B6", label="Company (node)"),
        plt.Line2D([0], [0], color="gray", linewidth=2, label="Correlation (edge)"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=9)

    plt.tight_layout()
    out_path = out_dir / "market_graph.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Graph saved → {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
#  2. Actual vs predicted price plots
# ═══════════════════════════════════════════════════════════════════════════════

def plot_predictions(
    y_val: np.ndarray,
    results: dict,
    companies: list[str] = _COMPANIES,
    out_dir: Path = _DATA_DIR,
) -> None:
    """
    Plot actual vs predicted closing prices for every company.

    Parameters
    ──────────
    y_val     : actual prices  [N_val, num_companies]
    results   : dict returned by evaluate_all() — keys are model names,
                values have a "preds" key with shape [N_val, num_companies]
    companies : list of company ticker symbols (same order as axis 1)
    out_dir   : directory to save the figure
    """
    n = len(companies)
    fig, axes = plt.subplots(n, 1, figsize=(13, 3.5 * n), sharex=True)
    if n == 1:
        axes = [axes]

    time_steps = np.arange(y_val.shape[0])

    for i, (company, ax) in enumerate(zip(companies, axes)):
        # Actual prices
        ax.plot(
            time_steps, y_val[:, i],
            label="Actual",
            color=_MODEL_COLORS["Actual"],
            linewidth=2.0,
            zorder=3,
        )
        # Each model's predictions
        for model_name, res in results.items():
            ax.plot(
                time_steps, res["preds"][:, i],
                label=model_name,
                color=_MODEL_COLORS.get(model_name, "#888888"),
                linewidth=1.1,
                linestyle="--",
                alpha=0.85,
            )

        ax.set_title(f"{company} – Actual vs Predicted", fontsize=11, fontweight="bold")
        ax.set_ylabel("Close Price ($)")
        ax.legend(loc="upper left", fontsize=8, framealpha=0.7)
        ax.grid(True, alpha=0.25)

    axes[-1].set_xlabel("Validation Time Step")
    fig.suptitle(
        "Phase 4 – Stock Price Predictions (Validation Set)",
        fontsize=14, fontweight="bold", y=1.005,
    )
    plt.tight_layout()

    out_path = out_dir / "prediction_plots.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Prediction plots saved → {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
#  3. Evaluation metrics bar charts
# ═══════════════════════════════════════════════════════════════════════════════

def plot_evaluation_table(
    summary_df: pd.DataFrame,
    out_dir: Path = _DATA_DIR,
) -> None:
    """
    Three-panel bar chart comparing MSE, Trend Accuracy, and Volatility Error
    across all model variants.

    Parameters
    ──────────
    summary_df : DataFrame returned by evaluate_all()  (indexed by model name)
    out_dir    : directory to save the figure
    """
    models = summary_df.index.tolist()   # ["LSTM", "GNN", "LSTM + GNN"]

    # Parse values from the DataFrame
    mse_vals = summary_df["MSE"].astype(float).values
    trend_vals = np.array([
        float(v.strip("%")) / 100.0
        for v in summary_df["Trend Accuracy"].values
    ])
    vol_vals = summary_df["Volatility Error"].astype(float).values

    bar_colors = [
        _MODEL_COLORS.get("LSTM", "#ED7D31"),
        _MODEL_COLORS.get("GNN",  "#70AD47"),
        _MODEL_COLORS.get("LSTM + GNN", "#FF0000"),
    ]

    x = np.arange(len(models))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    def _bar(ax, values, title, ylabel, fmt, invert=False):
        bars = ax.bar(x, values, color=bar_colors, width=0.45, edgecolor="white")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=10, ha="right")
        ax.grid(axis="y", alpha=0.3)
        if invert:
            ax.invert_yaxis()
        for bar, v in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 1.02 if not invert else bar.get_height() * 0.97,
                fmt.format(v),
                ha="center", va="bottom", fontsize=9, fontweight="bold",
            )

    # Panel 1 – MSE (lower is better)
    _bar(
        axes[0], mse_vals,
        "Mean Squared Error\n(↓ lower is better)",
        "MSE", "{:.5f}",
    )

    # Panel 2 – Trend Accuracy (higher is better)
    _bar(
        axes[1], trend_vals * 100,
        "Trend Prediction Accuracy\n(↑ higher is better)",
        "Accuracy (%)", "{:.1f}%",
    )
    axes[1].set_ylim(0, min(trend_vals.max() * 130, 100))

    # Panel 3 – Volatility Error (lower is better)
    _bar(
        axes[2], vol_vals,
        "Volatility Error\n(↓ lower is better)",
        "Volatility Error", "{:.5f}",
    )

    fig.suptitle(
        "Phase 4 – Model Comparison: LSTM vs GNN vs LSTM+GNN",
        fontsize=14, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    out_path = out_dir / "evaluation_chart.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Evaluation chart saved → {out_path}")
