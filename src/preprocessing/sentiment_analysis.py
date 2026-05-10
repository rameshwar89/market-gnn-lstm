"""
src/preprocessing/sentiment_analysis.py
───────────────────────────────────────
Run FinBERT sentiment analysis on news headlines.

FinBERT (ProsusAI/finbert) is the ONLY scoring engine.
If it fails to load, a RuntimeError is raised — no silent fallbacks.
"""

import os
from pathlib import Path
import re
import sys

# Force offline mode — model must be in HF cache (no network calls allowed)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import pandas as pd
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers import utils as transformers_utils
from transformers.utils import logging as transformers_logging

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import COMPANIES, COMPANY_KEYWORDS

transformers_logging.set_verbosity_error()
transformers_utils.is_torchvision_available = lambda: False
transformers_utils.is_torchvision_v2_available = lambda: False

MODEL_NAME = "yiyanghkust/finbert-tone"
DATE_COLUMNS = ("Date", "date", "published_at", "publishedAt", "scraped_at", "timestamp")
SENTIMENT_TO_SCORE = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}
RELEVANCE_WEIGHT = {"direct": 1.0, "sector": 0.55, "macro": 0.25}

# ── Optimization Parms ───────────────────────────────────────────
SENTIMENT_THRESHOLD = 0.25   # Drop headlines with abs(tone) below this
SENTIMENT_POWER     = 1.5    # Amplify strong signals (score = s^power)
SENTIMENT_BIAS      = 0.05   # GDELT is naturally positive-biased; subtract this


def _infer_companies(text: str) -> list[str]:
    lowered = text.lower()
    matches: list[str] = []
    for company, keywords in COMPANY_KEYWORDS.items():
        if any(re.search(rf"\b{re.escape(keyword)}\b", lowered) for keyword in keywords):
            matches.append(company)
    return matches


def _resolve_companies(df: pd.DataFrame) -> pd.Series:
    source_companies = (
        df["company"].astype(str).str.upper().str.strip()
        if "company" in df.columns
        else pd.Series("", index=df.index)
    )

    resolved: list[list[str]] = []
    for idx, headline in df["headline"].items():
        source_company = source_companies.loc[idx]
        if source_company in COMPANIES:
            resolved.append([source_company])
            continue
        resolved.append(sorted(set(_infer_companies(headline))))

    return pd.Series(resolved, index=df.index)


def _resolve_dates(df: pd.DataFrame) -> pd.Series:
    for column in DATE_COLUMNS:
        if column in df.columns:
            parsed = pd.to_datetime(df[column], errors="coerce", utc=True)
            if parsed.isna().all():
                parsed = pd.to_datetime(df[column], errors="coerce")
                parsed = parsed.dt.tz_localize("UTC", ambiguous="infer", nonexistent="shift_forward")
            return parsed.dt.tz_convert(None).dt.normalize()
    return pd.Series(pd.Timestamp.today().normalize(), index=df.index)


def _score_headlines(headlines: list[str]) -> list[str]:
    """
    Score headlines with FinBERT (finance-domain transformer).

    Raises RuntimeError if the model cannot be loaded — no silent fallbacks.
    """
    try:
        print(f"  Loading FinBERT ({MODEL_NAME}) ...", end=" ", flush=True)
        # Use snapshot_download to resolve the canonical local cache directory
        # Falls back to searching snapshots if local_files_only resolution works
        try:
            local_dir = snapshot_download(repo_id=MODEL_NAME, local_files_only=True)
        except Exception:
            # Fallback: pick the snapshot directory that contains model.safetensors
            import glob
            hf_home = os.path.expanduser("~/.cache/huggingface/hub")
            candidates = glob.glob(
                os.path.join(hf_home, "models--ProsusAI--finbert", "snapshots", "*", "model.safetensors")
            )
            if not candidates:
                raise FileNotFoundError("No FinBERT safetensors found in HF cache.")
            local_dir = os.path.dirname(candidates[0])
        tokenizer = AutoTokenizer.from_pretrained(local_dir, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            local_dir, local_files_only=True, use_safetensors=True
        )
        model.eval()
        label_map = {int(idx): label.lower() for idx, label in model.config.id2label.items()}
        print(f"ready (from {local_dir})")
    except Exception as exc:
        raise RuntimeError(
            f"FinBERT failed to load: {exc}\n"
            "The model must be cached locally. Run once with internet access:\n"
            "  python -c \"from transformers import AutoTokenizer, AutoModelForSequenceClassification; "
            "AutoTokenizer.from_pretrained('ProsusAI/finbert'); "
            "AutoModelForSequenceClassification.from_pretrained('ProsusAI/finbert', use_safetensors=True)\""
        ) from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    labels: list[str] = []
    total = len(headlines)
    for start in range(0, total, 16):
        if start > 0 and start % 496 == 0:  # Roughly every 500 headlines
            print(f"    Scored {start}/{total} headlines...")
            
        batch = headlines[start: start + 16]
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


def run_sentiment_analysis() -> Path:
    script_dir = Path(__file__).resolve().parent
    input_path = (script_dir / "../../data/raw/news_headlines.csv").resolve()
    headline_output_path = (script_dir / "../../data/processed/news_sentiment.csv").resolve()
    daily_output_path = (script_dir / "../../data/processed/news_daily_features.csv").resolve()
    stock_path = (script_dir / "../../data/processed/stock_processed.csv").resolve()
    headline_output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    if "headline" not in df.columns:
        raise ValueError("Input file must contain a 'headline' column")

    df["headline"] = df["headline"].astype(str).str.strip()
    df = df[df["headline"].ne("")].copy()
    if "company" in df.columns:
        df["company"] = df["company"].astype(str).str.upper().str.strip()
        df = df[df["company"].isin(COMPANIES)].copy()
    if df.empty:
        raise ValueError("Input file does not contain any non-empty headlines")

    print(f"  Total headlines loaded: {len(df)}")
    df["Date"] = _resolve_dates(df)
    if "relevance" not in df.columns:
        df["relevance"] = "direct"
    df["relevance"] = df["relevance"].fillna("direct").astype(str).str.lower().str.strip()
    df.loc[~df["relevance"].isin(RELEVANCE_WEIGHT), "relevance"] = "direct"
    if "topic" not in df.columns:
        df["topic"] = ""

    # ── Smart scoring: reuse GDELT pre-computed tone, run FinBERT only on gaps ──
    has_precomputed = "gdelt_sentiment" in df.columns and df["gdelt_sentiment"].notna().any()

    if has_precomputed:
        # Rows that already have a GDELT tone score
        gdelt_mask = df["gdelt_sentiment"].notna()
        gdelt_rows = df[gdelt_mask].copy()
        finbert_rows = df[~gdelt_mask].copy()

        # Map GDELT tone score (-1..+1) to label
        gdelt_rows["sentiment_score"] = pd.to_numeric(gdelt_rows["gdelt_sentiment"], errors="coerce").fillna(0.0)
        
        # ── Apply Precision Filtering ──
        # Ignore weak headlines that act as background noise
        noise_mask = gdelt_rows["sentiment_score"].abs() < SENTIMENT_THRESHOLD
        n_noise = noise_mask.sum()
        gdelt_rows = gdelt_rows[~noise_mask].copy()

        # ── Apply Power Scaling ──
        # Amplify high-conviction news vs minor mentions
        def _scale(s):
            s = s - SENTIMENT_BIAS
            sign = 1.0 if s >= 0 else -1.0
            return sign * (abs(s) ** SENTIMENT_POWER)
            
        gdelt_rows["sentiment_score"] = gdelt_rows["sentiment_score"].apply(_scale)

        gdelt_rows["sentiment"] = gdelt_rows["sentiment_score"].apply(
            lambda s: "positive" if s > 0.05 else ("negative" if s < -0.05 else "neutral")
        )

        if not finbert_rows.empty:
            print(f"  Running FinBERT on {len(finbert_rows)} non-BigQuery rows ...")
            finbert_rows["sentiment"] = _score_headlines(finbert_rows["headline"].tolist())
            finbert_rows["sentiment_score"] = finbert_rows["sentiment"].map(SENTIMENT_TO_SCORE).fillna(0.0)
        else:
            print("  All rows have GDELT pre-computed scores. Skipping FinBERT.")

        df = pd.concat([gdelt_rows, finbert_rows], ignore_index=True)
        print(f"  Calibration: Removed {n_noise} weak headlines (below {SENTIMENT_THRESHOLD}).")
        print(f"  Sentiment complete: {len(gdelt_rows)} GDELT-calibrated + {len(finbert_rows)} FinBERT-scored.")
    else:
        print(f"  Scoring {len(df)} headlines with FinBERT ...")
        df["sentiment"] = _score_headlines(df["headline"].tolist())
        df["sentiment_score"] = df["sentiment"].map(SENTIMENT_TO_SCORE).fillna(0.0)
        print(f"  Sentiment complete: {len(df)} headlines scored.")

    df["companies"] = _resolve_companies(df)

    headline_output = df[["Date", "headline", "sentiment", "sentiment_score", "relevance", "topic"]].copy()
    headline_output["companies"] = df["companies"].apply(lambda items: ";".join(items))
    headline_output["Date"] = headline_output["Date"].dt.strftime("%Y-%m-%d")
    headline_output.to_csv(headline_output_path, index=False)

    company_news = (
        df.loc[df["companies"].map(bool), ["Date", "sentiment", "sentiment_score", "relevance", "companies"]]
        .explode("companies")
        .rename(columns={"companies": "company"})
    )
    company_news["relevance_weight"] = company_news["relevance"].map(RELEVANCE_WEIGHT).fillna(1.0)
    company_news["weighted_sentiment"] = company_news["sentiment_score"] * company_news["relevance_weight"]

    if company_news.empty:
        aggregated = pd.DataFrame(
            columns=["Date", "company", "avg_sentiment", "sentiment_std", "news_count", "positive_ratio"]
        )
    else:
        aggregated = (
            company_news.groupby(["Date", "company"], as_index=False)
            .agg(
                weighted_sentiment_sum=("weighted_sentiment", "sum"),
                news_weight=("relevance_weight", "sum"),
                sentiment_std=("sentiment_score", lambda s: float(s.std(ddof=0)) if len(s) > 1 else 0.0),
                news_count=("sentiment_score", "size"),
                positive_ratio=("sentiment", lambda s: float((s == "positive").mean())),
                direct_news_count=("relevance", lambda s: int((s == "direct").sum())),
                sector_news_count=("relevance", lambda s: int((s == "sector").sum())),
                macro_news_count=("relevance", lambda s: int((s == "macro").sum())),
            )
        )
        aggregated["avg_sentiment"] = (
            aggregated["weighted_sentiment_sum"] / aggregated["news_weight"].replace(0.0, pd.NA)
        ).fillna(0.0)
        aggregated = aggregated.drop(columns=["weighted_sentiment_sum"])

    if stock_path.exists():
        stock_df = pd.read_csv(stock_path, usecols=["Date"])
        stock_df["Date"] = pd.to_datetime(stock_df["Date"], errors="coerce")
        calendar = sorted(stock_df["Date"].dropna().unique())
    else:
        calendar = sorted(aggregated["Date"].dropna().unique()) or [pd.Timestamp.today().normalize()]

    full_grid = pd.MultiIndex.from_product([calendar, COMPANIES], names=["Date", "company"]).to_frame(index=False)
    daily_features = full_grid.merge(aggregated, on=["Date", "company"], how="left")
    for column in [
        "avg_sentiment", "sentiment_std", "positive_ratio", "news_weight",
        "direct_news_count", "sector_news_count", "macro_news_count",
    ]:
        if column not in daily_features.columns:
            daily_features[column] = 0.0
        daily_features[column] = pd.to_numeric(daily_features[column], errors="coerce").fillna(0.0)
    daily_features["news_count"] = pd.to_numeric(daily_features["news_count"], errors="coerce").fillna(0).astype(int)
    daily_features["has_news"] = (daily_features["news_count"] > 0).astype(int)
    daily_features = daily_features.sort_values(["company", "Date"]).reset_index(drop=True)

    daily_features["sentiment_3d"] = (
        daily_features.groupby("company")["avg_sentiment"]
        .transform(lambda s: s.rolling(3, min_periods=1).mean())
    )
    daily_features["sentiment_7d"] = (
        daily_features.groupby("company")["avg_sentiment"]
        .transform(lambda s: s.rolling(7, min_periods=1).mean())
    )
    daily_features["sentiment_momentum"] = (
        daily_features["sentiment_3d"] - daily_features["sentiment_7d"]
    )

    def _rolling_zscore(s: pd.Series, window: int = 30) -> pd.Series:
        mean = s.rolling(window, min_periods=5).mean()
        std = s.rolling(window, min_periods=5).std().replace(0.0, 1.0)
        return ((s - mean) / std).fillna(0.0)

    daily_features["news_spike"] = (
        daily_features.groupby("company")["news_count"]
        .transform(_rolling_zscore)
        .clip(-3.0, 3.0)
    )

    daily_features["Date"] = pd.to_datetime(daily_features["Date"]).dt.strftime("%Y-%m-%d")
    daily_features.to_csv(daily_output_path, index=False)

    if stock_path.exists():
        stock_features = pd.read_csv(stock_path)
        stock_features["Date"] = pd.to_datetime(stock_features["Date"], errors="coerce")
        merge_cols = [
            "Date", "company",
            "avg_sentiment", "sentiment_std",
            "news_count", "news_weight", "direct_news_count", "sector_news_count",
            "macro_news_count", "positive_ratio",
            "has_news", "sentiment_3d", "sentiment_7d",
            "sentiment_momentum", "news_spike",
        ]
        daily_merge = daily_features[merge_cols].copy()
        daily_merge["Date"] = pd.to_datetime(daily_merge["Date"], errors="coerce")
        stock_features = stock_features.drop(
            columns=[
                "avg_sentiment", "sentiment_std",
                "avg_vader", "vader_std",          # clean up old VADER columns if present
                "news_count", "positive_ratio",
                "news_weight", "direct_news_count", "sector_news_count",
                "macro_news_count", "has_news", "sentiment_3d", "sentiment_7d",
                "sentiment_momentum", "news_spike",
            ],
            errors="ignore",
        )
        stock_features = stock_features.merge(daily_merge, on=["Date", "company"], how="left")
        stock_features[
            ["avg_sentiment", "sentiment_std", "positive_ratio",
             "news_weight", "direct_news_count", "sector_news_count", "macro_news_count",
             "has_news", "sentiment_3d", "sentiment_7d", "sentiment_momentum", "news_spike"]
        ] = stock_features[
            ["avg_sentiment", "sentiment_std", "positive_ratio",
             "news_weight", "direct_news_count", "sector_news_count", "macro_news_count",
             "has_news", "sentiment_3d", "sentiment_7d", "sentiment_momentum", "news_spike"]
        ].fillna(0.0)
        stock_features["news_count"] = pd.to_numeric(
            stock_features["news_count"], errors="coerce"
        ).fillna(0).astype(int)
        stock_features["Date"] = stock_features["Date"].dt.strftime("%Y-%m-%d")
        stock_features.to_csv(stock_path, index=False)

    return headline_output_path


if __name__ == "__main__":
    path = run_sentiment_analysis()
    print(f"Saved sentiment data to: {path}")
