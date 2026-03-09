from pathlib import Path
import pickle

import networkx as nx
import pandas as pd


def build_correlation_graph() -> Path:
    script_dir = Path(__file__).resolve().parent
    input_path = (script_dir / "../../data/processed/stock_processed.csv").resolve()
    output_path = (script_dir / "../../data/processed/stock_graph.gpickle").resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    if "Date" not in df.columns:
        raise ValueError("Input file must contain a 'Date' column")

    pivot = df.pivot_table(index="Date", columns="company", values="Close")
    corr = pivot.corr().fillna(0)
    graph = nx.from_pandas_adjacency(corr)

    with output_path.open("wb") as f:
        pickle.dump(graph, f)
    return output_path


if __name__ == "__main__":
    path = build_correlation_graph()
    print(f"Saved graph to: {path}")
