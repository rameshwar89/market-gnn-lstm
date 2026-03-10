from pathlib import Path
import pickle

import networkx as nx
import pandas as pd

COMPANIES = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]


def build_correlation_graph() -> Path:
    """
    Build a stock correlation graph with 3-dimensional edge features:
      - price_corr   : Pearson correlation of Close prices
      - return_corr  : Pearson correlation of daily % returns
      - vol_corr     : Pearson correlation of trading Volume

    These three signals let the GAT attend to different relationship types:
    price co-movement, momentum co-movement, and liquidity co-movement.
    """
    script_dir = Path(__file__).resolve().parent
    input_path = (script_dir / "../../data/processed/stock_processed.csv").resolve()
    output_path = (script_dir / "../../data/processed/stock_graph.gpickle").resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    if "Date" not in df.columns:
        raise ValueError("Input file must contain a 'Date' column")
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date")

    def _pivot(col: str) -> pd.DataFrame:
        return (
            df.pivot_table(index="Date", columns="company", values=col)
              .reindex(columns=COMPANIES)
              .ffill()
              .fillna(0)
        )

    close_pivot = _pivot("Close")
    price_corr  = close_pivot.corr().fillna(0)
    return_corr = close_pivot.pct_change().fillna(0).corr().fillna(0)
    vol_corr    = _pivot("Volume").corr().fillna(0)

    graph = nx.Graph()
    graph.add_nodes_from(COMPANIES)

    for i, c1 in enumerate(COMPANIES):
        for j, c2 in enumerate(COMPANIES):
            if i >= j:
                continue
            graph.add_edge(
                c1, c2,
                price_corr=float(price_corr.loc[c1, c2]),
                return_corr=float(return_corr.loc[c1, c2]),
                vol_corr=float(vol_corr.loc[c1, c2]),
                weight=float(price_corr.loc[c1, c2]),  # kept for threshold compat
            )

    with output_path.open("wb") as f:
        pickle.dump(graph, f)

    print(f"  price_corr  range: [{price_corr.values.min():.3f}, {price_corr.values.max():.3f}]")
    print(f"  return_corr range: [{return_corr.values.min():.3f}, {return_corr.values.max():.3f}]")
    print(f"  vol_corr    range: [{vol_corr.values.min():.3f}, {vol_corr.values.max():.3f}]")
    return output_path


if __name__ == "__main__":
    path = build_correlation_graph()
    print(f"Saved graph to: {path}")
