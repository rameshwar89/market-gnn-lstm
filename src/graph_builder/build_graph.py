from itertools import combinations
from pathlib import Path
import pickle
import re

import networkx as nx
import pandas as pd

COMPANIES = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]
COMPANY_KEYWORDS = {
    "AAPL": {"aapl", "apple", "iphone", "ipad", "mac"},
    "MSFT": {"msft", "microsoft", "azure", "xbox", "windows"},
    "GOOGL": {"googl", "google", "alphabet", "youtube", "android"},
    "AMZN": {"amzn", "amazon", "aws", "prime"},
    "TSLA": {"tsla", "tesla", "elon musk", "cybertruck", "model 3", "model y"},
}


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

    counts: dict[tuple[str, str], int] = {}

    # Signal 1: direct co-mention in the same headline
    headlines = news_df["headline"].astype(str).str.strip()
    for headline in headlines[headlines.ne("")]:
        mentioned = sorted(set(_infer_companies(headline)))
        for c1, c2 in combinations(mentioned, 2):
            counts[(c1, c2)] = counts.get((c1, c2), 0) + 1

    # Signal 2: same-date co-occurrence across articles
    # Uses the 'company' column written by fetch_news plus keyword inference
    # so we capture both the fetched ticker and any other mentioned companies.
    if "Date" in news_df.columns:
        news_df["_mentioned"] = news_df["headline"].astype(str).apply(_infer_companies)
        # Also include the source ticker (fetched-under company)
        if "company" in news_df.columns:
            news_df["_mentioned"] = news_df.apply(
                lambda r: sorted(set(r["_mentioned"] + (
                    [r["company"]] if isinstance(r["company"], str) and r["company"] in COMPANIES else []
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
                counts[(c1, c2)] = counts.get((c1, c2), 0) + 1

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
    df = df.dropna(subset=["Date", "company", "Close"]).sort_values("Date")

    close_pivot = (
        df.pivot_table(index="Date", columns="company", values="Close")
        .reindex(columns=COMPANIES)
        .ffill()
        .bfill()
    )
    returns = close_pivot.pct_change().fillna(0.0)
    news_cooccurrence = _build_news_cooccurrence(news_path)

    graph = nx.Graph()
    graph.add_nodes_from(COMPANIES)

    corr_values: list[float] = []
    cooccur_values: list[float] = []

    for c1, c2 in combinations(COMPANIES, 2):
        corr_30d = _latest_corr_30d(returns, c1, c2)
        cooccur = float(news_cooccurrence.get((c1, c2), 0.0))
        corr_values.append(corr_30d)
        cooccur_values.append(cooccur)
        graph.add_edge(
            c1,
            c2,
            corr_30d=corr_30d,
            news_cooccurrence=cooccur,
            weight=abs(corr_30d),
        )

    with output_path.open("wb") as f:
        pickle.dump(graph, f)

    print(f"  corr_30d          range: [{min(corr_values):.3f}, {max(corr_values):.3f}]")
    print(f"  news_cooccurrence range: [{min(cooccur_values):.3f}, {max(cooccur_values):.3f}]")
    return output_path


if __name__ == "__main__":
    path = build_correlation_graph()
    print(f"Saved graph to: {path}")
