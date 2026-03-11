import os
from pathlib import Path
import re

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.utils import logging as transformers_logging

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
transformers_logging.set_verbosity_error()

MODEL_NAME = "ProsusAI/finbert"
COMPANIES = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]
COMPANY_KEYWORDS = {
    "AAPL": {"aapl", "apple", "iphone", "ipad", "mac"},
    "MSFT": {"msft", "microsoft", "azure", "xbox", "windows"},
    "GOOGL": {"googl", "google", "alphabet", "youtube", "android"},
    "AMZN": {"amzn", "amazon", "aws", "prime"},
    "TSLA": {"tsla", "tesla", "elon musk", "cybertruck", "model 3", "model y"},
}
DATE_COLUMNS = ("Date", "date", "published_at", "publishedAt", "scraped_at", "timestamp")
SENTIMENT_TO_SCORE = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}


def _keyword_sentiment(text: str) -> str:
    positive_words = {"gain", "growth", "rise", "surge", "beat", "profit", "strong", "up"}
    negative_words = {"loss", "drop", "fall", "decline", "miss", "weak", "down", "risk"}
    tokens = set(text.lower().split())
    pos = len(tokens & positive_words)
    neg = len(tokens & negative_words)
    if pos > neg:
        return "positive"
    if neg > pos:
        return "negative"
    return "neutral"


def _infer_companies(text: str) -> list[str]:
    lowered = text.lower()
    matches: list[str] = []
    for company, keywords in COMPANY_KEYWORDS.items():
        if any(re.search(rf"\b{re.escape(keyword)}\b", lowered) for keyword in keywords):
            matches.append(company)
    return matches


def _resolve_dates(df: pd.DataFrame) -> pd.Series:
    for column in DATE_COLUMNS:
        if column in df.columns:
            parsed = pd.to_datetime(df[column], errors="coerce", utc=True)
            # Some yfinance dates arrive as plain ISO strings without tz info;
            # coerce those to UTC before stripping timezone.
            if parsed.isna().all():
                parsed = pd.to_datetime(df[column], errors="coerce")
                parsed = parsed.dt.tz_localize("UTC", ambiguous="infer", nonexistent="shift_forward")
            return parsed.dt.tz_convert(None).dt.normalize()
    return pd.Series(pd.Timestamp.today().normalize(), index=df.index)


def _score_headlines(headlines: list[str]) -> list[str]:
    """
    Score headlines with FinBERT (transformer-based, finance-domain).

    Loading order:
      1. Local HuggingFace cache (instant, no network)
      2. Download from hub if not cached (first run only)
      3. Keyword heuristic fallback if offline / download fails
    """
    try:
        print(f"  Loading FinBERT ({MODEL_NAME}) …", end=" ", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        # use_safetensors=True avoids torch.load entirely, bypassing CVE-2025-32434
        # which blocks torch < 2.6 from loading .bin weights.
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, use_safetensors=True
        )
        model.eval()
        label_map = {int(idx): label.lower() for idx, label in model.config.id2label.items()}
        print("ready")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)

        labels: list[str] = []
        for start in range(0, len(headlines), 16):
            batch = headlines[start : start + 16]
            encoded = tokenizer(
                batch, padding=True, truncation=True,
                max_length=128, return_tensors="pt"
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}
            with torch.no_grad():
                logits = model(**encoded).logits
            predictions = torch.argmax(logits, dim=-1).tolist()
            labels.extend(label_map[int(p)] for p in predictions)
        return labels

    except Exception as exc:
        print(f"\n  FinBERT unavailable ({exc}); falling back to keyword heuristic.")
        return [_keyword_sentiment(h) for h in headlines]


def run_sentiment_analysis() -> Path:
    script_dir = Path(__file__).resolve().parent
    input_path = (script_dir / "../../data/raw/news_headlines.csv").resolve()
    headline_output_path = (script_dir / "../../data/processed/news_sentiment.csv").resolve()
    stock_path = (script_dir / "../../data/processed/stock_processed.csv").resolve()
    headline_output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    if "headline" not in df.columns:
        raise ValueError("Input file must contain a 'headline' column")

    df["headline"] = df["headline"].astype(str).str.strip()
    df = df[df["headline"].ne("")].copy()
    if df.empty:
        raise ValueError("Input file does not contain any non-empty headlines")

    df["Date"] = _resolve_dates(df)
    df["sentiment"] = _score_headlines(df["headline"].tolist())
    df["sentiment_score"] = df["sentiment"].map(SENTIMENT_TO_SCORE).fillna(0.0)
    # Always infer relations from names/keywords appearing in the headline text so that
    # a single article can be linked to every company it mentions, regardless of which
    # ticker's feed it was fetched from.
    df["companies"] = df["headline"].apply(_infer_companies)

    headline_output = df[["Date", "headline", "sentiment", "sentiment_score"]].copy()
    headline_output["companies"] = df["companies"].apply(lambda items: ";".join(items))
    headline_output["Date"] = headline_output["Date"].dt.strftime("%Y-%m-%d")
    headline_output.to_csv(headline_output_path, index=False)

    company_news = (
        df.loc[df["companies"].map(bool), ["Date", "sentiment", "sentiment_score", "companies"]]
        .explode("companies")
        .rename(columns={"companies": "company"})
    )

    if company_news.empty:
        aggregated = pd.DataFrame(
            columns=["Date", "company", "avg_sentiment", "sentiment_std", "news_count", "positive_ratio"]
        )
    else:
        aggregated = (
            company_news.groupby(["Date", "company"], as_index=False)
            .agg(
                avg_sentiment=("sentiment_score", "mean"),
                sentiment_std=("sentiment_score", lambda s: float(s.std(ddof=0)) if len(s) > 1 else 0.0),
                news_count=("sentiment_score", "size"),
                positive_ratio=("sentiment", lambda s: float((s == "positive").mean())),
            )
        )

    if stock_path.exists():
        stock_df = pd.read_csv(stock_path, usecols=["Date"])
        stock_df["Date"] = pd.to_datetime(stock_df["Date"], errors="coerce")
        calendar = sorted(stock_df["Date"].dropna().unique())
    else:
        calendar = sorted(aggregated["Date"].dropna().unique()) or [pd.Timestamp.today().normalize()]

    full_grid = pd.MultiIndex.from_product([calendar, COMPANIES], names=["Date", "company"]).to_frame(index=False)
    daily_features = full_grid.merge(aggregated, on=["Date", "company"], how="left")
    for column in ["avg_sentiment", "sentiment_std", "positive_ratio"]:
        daily_features[column] = pd.to_numeric(daily_features[column], errors="coerce").fillna(0.0)
    daily_features["news_count"] = pd.to_numeric(daily_features["news_count"], errors="coerce").fillna(0).astype(int)
    daily_features = daily_features.sort_values(["company", "Date"]).reset_index(drop=True)

    daily_features["sentiment_3d"] = (
        daily_features.groupby("company")["avg_sentiment"]
        .transform(lambda s: s.rolling(3, min_periods=1).mean())
    )
    daily_features["sentiment_7d"] = (
        daily_features.groupby("company")["avg_sentiment"]
        .transform(lambda s: s.rolling(7, min_periods=1).mean())
    )
    # Sentiment momentum: short-term vs medium-term divergence
    daily_features["sentiment_momentum"] = (
        daily_features["sentiment_3d"] - daily_features["sentiment_7d"]
    )
    # News spike: rolling z-score of news_count — detects unusual news volume
    def _rolling_zscore(s: pd.Series, window: int = 30) -> pd.Series:
        mean = s.rolling(window, min_periods=5).mean()
        std = s.rolling(window, min_periods=5).std().replace(0.0, 1.0)
        return ((s - mean) / std).fillna(0.0)

    daily_features["news_spike"] = (
        daily_features.groupby("company")["news_count"]
        .transform(_rolling_zscore)
    )

    daily_features["Date"] = pd.to_datetime(daily_features["Date"]).dt.strftime("%Y-%m-%d")
    # daily_features is kept in memory only — no disk write needed since
    # the useful output is merged directly into stock_processed.csv below.

    if stock_path.exists():
        stock_features = pd.read_csv(stock_path)
        stock_features["Date"] = pd.to_datetime(stock_features["Date"], errors="coerce")
        merge_cols = [
            "Date",
            "company",
            "avg_sentiment",
            "sentiment_std",
            "news_count",
            "positive_ratio",
            "sentiment_3d",
            "sentiment_7d",
            "sentiment_momentum",
            "news_spike",
        ]
        daily_merge = daily_features[merge_cols].copy()
        daily_merge["Date"] = pd.to_datetime(daily_merge["Date"], errors="coerce")
        # Shift news dates forward by 1 business day: news published on day T
        # is information available before day T+1's market open, so it should
        # appear as an input feature for predicting day T+1 — not day T.
        daily_merge["Date"] = daily_merge["Date"].apply(
            lambda d: d + pd.tseries.offsets.BDay(1) if pd.notna(d) else d
        )
        stock_features = stock_features.drop(
            columns=[
                "avg_sentiment",
                "sentiment_std",
                "news_count",
                "positive_ratio",
                "sentiment_3d",
                "sentiment_7d",
                "sentiment_momentum",
                "news_spike",
            ],
            errors="ignore",
        )
        stock_features = stock_features.merge(daily_merge, on=["Date", "company"], how="left")
        stock_features[
            ["avg_sentiment", "sentiment_std", "positive_ratio",
             "sentiment_3d", "sentiment_7d", "sentiment_momentum", "news_spike"]
        ] = stock_features[
            ["avg_sentiment", "sentiment_std", "positive_ratio",
             "sentiment_3d", "sentiment_7d", "sentiment_momentum", "news_spike"]
        ].fillna(0.0)
        stock_features["news_count"] = pd.to_numeric(stock_features["news_count"], errors="coerce").fillna(0).astype(int)
        stock_features["Date"] = stock_features["Date"].dt.strftime("%Y-%m-%d")
        stock_features.to_csv(stock_path, index=False)

    return headline_output_path


if __name__ == "__main__":
    path = run_sentiment_analysis()
    print(f"Saved sentiment data to: {path}")
