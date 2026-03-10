import os
from pathlib import Path
import re

import pandas as pd
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
from transformers.utils import logging as transformers_logging

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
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
            return (
                pd.to_datetime(df[column], errors="coerce", utc=True)
                .dt.tz_convert(None)
                .dt.normalize()
            )
    return pd.Series(pd.Timestamp.today().normalize(), index=df.index)


def _resolve_local_finbert_assets() -> tuple[Path | None, Path | None]:
    cache_root = Path.home() / ".cache" / "huggingface" / "hub" / "models--ProsusAI--finbert" / "snapshots"
    if not cache_root.exists():
        return None, None

    config_dir = None
    weights_dir = None
    for snapshot_dir in sorted(cache_root.iterdir()):
        if not snapshot_dir.is_dir():
            continue
        if config_dir is None and (snapshot_dir / "config.json").exists() and (snapshot_dir / "vocab.txt").exists():
            config_dir = snapshot_dir
        if weights_dir is None and (snapshot_dir / "model.safetensors").exists():
            weights_dir = snapshot_dir

    if weights_dir is None:
        for snapshot_dir in sorted(cache_root.iterdir()):
            if snapshot_dir.is_dir() and (snapshot_dir / "pytorch_model.bin").exists():
                weights_dir = snapshot_dir
                break

    return weights_dir, config_dir


def _score_headlines(headlines: list[str]) -> list[str]:
    try:
        weights_dir, config_dir = _resolve_local_finbert_assets()
        if weights_dir is None or config_dir is None:
            raise FileNotFoundError("Local FinBERT cache is incomplete")

        config = AutoConfig.from_pretrained(str(config_dir), local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(str(config_dir), local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            str(weights_dir),
            config=config,
            local_files_only=True,
            use_safetensors=(weights_dir / "model.safetensors").exists(),
        )
        model.eval()
        label_map = {int(idx): label.lower() for idx, label in model.config.id2label.items()}

        labels: list[str] = []
        for start in range(0, len(headlines), 16):
            batch = headlines[start:start + 16]
            encoded = tokenizer(batch, padding=True, truncation=True, return_tensors="pt")
            with torch.no_grad():
                logits = model(**encoded).logits
            predictions = torch.argmax(logits, dim=-1).tolist()
            labels.extend(label_map[int(prediction)] for prediction in predictions)
        return labels
    except Exception:
        return [_keyword_sentiment(headline) for headline in headlines]


def run_sentiment_analysis() -> Path:
    script_dir = Path(__file__).resolve().parent
    input_path = (script_dir / "../../data/raw/news_headlines.csv").resolve()
    headline_output_path = (script_dir / "../../data/processed/news_sentiment.csv").resolve()
    daily_output_path = (script_dir / "../../data/processed/news_daily_features.csv").resolve()
    stock_path = (script_dir / "../../data/processed/stock_processed.csv").resolve()
    daily_output_path.parent.mkdir(parents=True, exist_ok=True)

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

    daily_features["Date"] = pd.to_datetime(daily_features["Date"]).dt.strftime("%Y-%m-%d")
    daily_features.to_csv(daily_output_path, index=False)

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
        ]
        daily_merge = daily_features[merge_cols].copy()
        daily_merge["Date"] = pd.to_datetime(daily_merge["Date"], errors="coerce")
        stock_features = stock_features.drop(
            columns=[
                "avg_sentiment",
                "sentiment_std",
                "news_count",
                "positive_ratio",
                "sentiment_3d",
                "sentiment_7d",
            ],
            errors="ignore",
        )
        stock_features = stock_features.merge(daily_merge, on=["Date", "company"], how="left")
        stock_features[
            ["avg_sentiment", "sentiment_std", "positive_ratio", "sentiment_3d", "sentiment_7d"]
        ] = stock_features[
            ["avg_sentiment", "sentiment_std", "positive_ratio", "sentiment_3d", "sentiment_7d"]
        ].fillna(0.0)
        stock_features["news_count"] = pd.to_numeric(stock_features["news_count"], errors="coerce").fillna(0).astype(int)
        stock_features["Date"] = stock_features["Date"].dt.strftime("%Y-%m-%d")
        stock_features.to_csv(stock_path, index=False)

    return daily_output_path


if __name__ == "__main__":
    path = run_sentiment_analysis()
    print(f"Saved sentiment data to: {path}")
