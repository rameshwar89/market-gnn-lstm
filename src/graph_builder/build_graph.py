from itertools import combinations
from pathlib import Path
import pickle
import re
import sys

import networkx as nx
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import COMPANIES, COMPANY_KEYWORDS

RELEVANCE_WEIGHT = {"direct": 1.0, "sector": 0.45, "macro": 0.12}


def _infer_companies(text: str) -> list[str]:
    lowered = text.lower()
    matches: list[str] = []
    for company, keywords in COMPANY_KEYWORDS.items():
        if any(re.search(rf"\b{re.escape(keyword)}\b", lowered) for keyword in keywords):
            matches.append(company)
    return matches


def _latest_corr_30d(returns: pd.DataFrame, c1: str, c2: str, window: int = 30) -> float:
    pair_corr = returns[c1].rolling(window=window, min_periods=10).corr(returns[c2]).dropna()
    if pair_corr.empty:
        return 0.0
    return float(pair_corr.iloc[-1])


def _build_news_cooccurrence(news_path: Path) -> dict[tuple[str, str], float]:
    """Count how often two companies appear in news on the same date.

    Co-occurrence is measured two ways and the maximum is taken:
    1. Both company names appear in the same headline (direct co-mention).
    2. Two companies each have at least one article on the same calendar date
       (proximity signal — same news cycle even if in separate articles).
    """
    if not news_path.exists():
        return {}

    news_df = pd.read_csv(news_path)
    if "headline" not in news_df.columns:
        return {}

    counts: dict[tuple[str, str], float] = {}

    if "company" in news_df.columns:
        if "relevance" not in news_df.columns:
            news_df["relevance"] = "direct"
        news_df["_weight"] = (
            news_df["relevance"].fillna("direct").astype(str).str.lower().map(RELEVANCE_WEIGHT).fillna(1.0)
        )
        grouped = news_df.groupby(["Date", "headline"], dropna=False)
        for _, group in grouped:
            company_weights = (
                group.assign(company=group["company"].astype(str).str.upper().str.strip())
                .loc[lambda frame: frame["company"].isin(COMPANIES)]
                .groupby("company")["_weight"]
                .max()
                .to_dict()
            )
            for c1, c2 in combinations(sorted(company_weights), 2):
                pair_weight = min(company_weights[c1], company_weights[c2])
                counts[(c1, c2)] = counts.get((c1, c2), 0.0) + pair_weight
    else:
        headlines = news_df["headline"].astype(str).str.strip()
        for headline in headlines[headlines.ne("")]:
            mentioned = sorted(set(_infer_companies(headline)))
            for c1, c2 in combinations(mentioned, 2):
                counts[(c1, c2)] = counts.get((c1, c2), 0.0) + 1.0

    if "Date" in news_df.columns:
        news_df["_mentioned"] = news_df["headline"].astype(str).apply(_infer_companies)
        if "company" in news_df.columns:
            news_df["_mentioned"] = news_df.apply(
                lambda r: sorted(set(r["_mentioned"] + (
                    [r["company"]]
                    if (
                        isinstance(r["company"], str)
                        and r["company"] in COMPANIES
                        and str(r.get("relevance", "direct")).lower() != "macro"
                    )
                    else []
                ))),
                axis=1,
            )
        date_companies: dict[str, set[str]] = {}
        for _, row in news_df.iterrows():
            date = str(row["Date"])[:10]
            for c in row["_mentioned"]:
                date_companies.setdefault(date, set()).add(c)
        for companies_on_day in date_companies.values():
            for c1, c2 in combinations(sorted(companies_on_day), 2):
                counts[(c1, c2)] = counts.get((c1, c2), 0.0) + 0.1

    max_count = max(counts.values(), default=0)
    if max_count == 0:
        return {}
    return {pair: count / max_count for pair, count in counts.items()}


def build_correlation_graph() -> Path:
    """
    Build a stock graph with two edge features:
      - corr_30d          : latest 30-day rolling correlation of daily returns
      - news_cooccurrence : normalized count of same-headline company mentions

    `corr_30d` remains the dominant structural signal. News is retained as a
    weak auxiliary edge feature only through co-mentions, not sentiment.
    """
    script_dir = Path(__file__).resolve().parent
    stock_path = (script_dir / "../../data/raw/stock_prices.csv").resolve()
    news_path = (script_dir / "../../data/raw/news_headlines.csv").resolve()
    output_path = (script_dir / "../../data/processed/stock_graph.gpickle").resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(stock_path)
    if "Date" not in df.columns:
        raise ValueError("Input file must contain a 'Date' column")
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce")
    df["company"] = df["company"].astype(str).str.upper().str.strip()
    df = df.dropna(subset=["Date", "company", "Close"]).sort_values("Date")
    df = df[df["company"].isin(COMPANIES)].copy()
    present_companies = set(df["company"].unique())
    missing_companies = [company for company in COMPANIES if company not in present_companies]
    if missing_companies:
        raise ValueError(
            "Raw stock data is missing configured companies needed for the graph: "
            f"{missing_companies}. Re-run the stock downloader."
        )

    close_pivot = (
        df.pivot_table(index="Date", columns="company", values="Close")
        .reindex(columns=COMPANIES)
        .ffill()
        .bfill()
    )
    volume_pivot = (
        df.pivot_table(index="Date", columns="company", values="Volume")
        .reindex(columns=COMPANIES)
        .ffill()
        .bfill()
    )
    returns = close_pivot.pct_change().fillna(0.0)
    vol_returns = volume_pivot.pct_change().fillna(0.0)
    news_cooccurrence = _build_news_cooccurrence(news_path)

    def _vol_corr(returns_df: pd.DataFrame, c1: str, c2: str, window: int = 30) -> float:
        if c1 not in returns_df.columns or c2 not in returns_df.columns:
            return 0.0
        pair = returns_df[c1].rolling(window=window, min_periods=10).corr(returns_df[c2]).dropna()
        return float(pair.iloc[-1]) if not pair.empty else 0.0

    graph = nx.Graph()
    graph.add_nodes_from(COMPANIES)

    corr_values: list[float] = []
    cooccur_values: list[float] = []
    volcorr_values: list[float] = []

    for c1, c2 in combinations(COMPANIES, 2):
        corr_30d = _latest_corr_30d(returns, c1, c2)
        cooccur  = float(news_cooccurrence.get((c1, c2), 0.0))
        volcorr  = _vol_corr(vol_returns, c1, c2)
        corr_values.append(corr_30d)
        cooccur_values.append(cooccur)
        volcorr_values.append(volcorr)
        graph.add_edge(
            c1, c2,
            corr_30d=corr_30d,
            news_cooccurrence=cooccur,
            volume_correlation=volcorr,
            weight=max(abs(corr_30d), cooccur, abs(volcorr)),
        )

    with output_path.open("wb") as f:
        pickle.dump(graph, f)

    print(f"  Graph built: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
    for start_node, end_node, edge_data in graph.edges(data=True):
        print(f"    {start_node}-{end_node} | corr: {edge_data['corr_30d']:.3f} | "
              f"co-occur: {edge_data['news_cooccurrence']:.3f} | vol_corr: {edge_data['volume_correlation']:.3f}")

    print(f"\n  corr_30d          range: [{min(corr_values):.3f}, {max(corr_values):.3f}]")
    print(f"  news_cooccurrence range: [{min(cooccur_values):.3f}, {max(cooccur_values):.3f}]")
    print(f"  volume_corr       range: [{min(volcorr_values):.3f}, {max(volcorr_values):.3f}]")
    return output_path


if __name__ == "__main__":
    path = build_correlation_graph()
    print(f"Saved graph to: {path}")
