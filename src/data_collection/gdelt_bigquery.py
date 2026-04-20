"""
GDELT BigQuery News Fetcher (Partition-Optimized — Single Batched Query)
=========================================================================
Fetches ALL 15 tickers in ONE SQL query using a UNION of org filters.
This is the most efficient approach — one round trip, ~326 GB scan for
the full 2018-2026 window (within the 1TB/month free BigQuery tier).

Usage:
  python src/data_collection/gdelt_bigquery.py --project YOUR_PROJECT_ID
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import COMPANIES

try:
    from google.cloud import bigquery
except ImportError:
    print("ERROR: Run: pip install google-cloud-bigquery db-dtypes")
    sys.exit(1)


# ─── Config ───────────────────────────────────────────────────────────────────
OUTPUT_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "news_headlines.csv"
GKG_TABLE   = "gdelt-bq.gdeltv2.gkg_partitioned"
START_DATE  = "2018-01-01"
END_DATE    = "2026-04-20"

# All tickers and their search keywords
TICKER_SEARCH_TERMS: dict[str, list[str]] = {
    "RELIANCE.NS":   ["reliance industries", "reliance retail", "mukesh ambani", "jio platforms"],
    "TCS.NS":        ["tata consultancy services"],
    "HDFCBANK.NS":   ["hdfc bank"],
    "INFY.NS":       ["infosys"],
    "ICICIBANK.NS":  ["icici bank"],
    "SBIN.NS":       ["state bank of india"],
    "BHARTIARTL.NS": ["bharti airtel"],
    "ITC.NS":        ["itc limited"],
    "LT.NS":         ["larsen toubro"],
    "HINDUNILVR.NS": ["hindustan unilever"],
    "KOTAKBANK.NS":  ["kotak mahindra bank"],
    "AXISBANK.NS":   ["axis bank"],
    "BAJFINANCE.NS": ["bajaj finance"],
    "MARUTI.NS":     ["maruti suzuki"],
    "WIPRO.NS":      ["wipro"],
}

# ─── Helpers ──────────────────────────────────────────────────────────────────
def _parse_tone(v2tone: str | None) -> float:
    if not v2tone:
        return 0.0
    try:
        raw = float(str(v2tone).split(",")[0])
        return round(max(-1.0, min(1.0, raw / 10.0)), 4)
    except (ValueError, IndexError):
        return 0.0


def _sentiment_label(score: float) -> str:
    if score > 0.05:   return "positive"
    if score < -0.05:  return "negative"
    return "neutral"


def _assign_ticker(org_text: str) -> str | None:
    """Assign the first matching ticker based on V2Organizations text."""
    if not isinstance(org_text, str):
        return None
    low = org_text.lower()
    for ticker, terms in TICKER_SEARCH_TERMS.items():
        if any(t in low for t in terms):
            return ticker
    return None


def fetch_gdelt_bq(
    start: str = START_DATE,
    end: str = END_DATE,
    project: str | None = None,
) -> Path:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print(f"Connecting to BigQuery (project={project or 'ADC default'}) ...")
    try:
        client = bigquery.Client(project=project)
    except Exception as exc:
        print(f"\nERROR: {exc}")
        print("Run: gcloud auth application-default login")
        sys.exit(1)

    # Build ONE combined org filter for all tickers — single scan pass
    all_terms = [t for terms in TICKER_SEARCH_TERMS.values() for t in terms]
    org_filter = " OR ".join(f"LOWER(V2Organizations) LIKE '%{t}%'" for t in all_terms)

    query = f"""
    SELECT
        CAST(DATE AS STRING)   AS raw_date,
        SourceCommonName       AS source,
        DocumentIdentifier     AS url,
        V2Tone                 AS tone_raw,
        V2Organizations        AS orgs
    FROM `{GKG_TABLE}`
    WHERE
        _PARTITIONTIME BETWEEN TIMESTAMP('{start}') AND TIMESTAMP('{end}')
        AND ({org_filter})
    LIMIT 100000
    """

    print(f"Scanning GDELT GKG: {start} -> {end} for {len(TICKER_SEARCH_TERMS)} tickers ...")
    print("(Using _PARTITIONTIME — scans only your date window ~326 GB for 7 years)")

    try:
        job = client.query(query)
        print("Query running ... (this may take 30-90 seconds)")
        df = job.to_dataframe()
    except Exception as exc:
        print(f"Query FAILED: {exc}")
        sys.exit(1)

    print(f"Raw rows fetched: {len(df)}")
    if df.empty:
        print("No data returned. Check keyword matching or date range.")
        return OUTPUT_PATH

    # Assign ticker per row
    df["company"] = df["orgs"].apply(_assign_ticker)
    df = df.dropna(subset=["company"])

    # Parse date (YYYYMMDDHHMMSS → YYYY-MM-DD)
    df["Date"] = pd.to_datetime(
        df["raw_date"].astype(str).str[:8], format="%Y%m%d", errors="coerce"
    )
    df = df.dropna(subset=["Date"])
    df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")

    # Build a headline from the URL slug
    df["headline"] = df["url"].apply(
        lambda u: (
            u.rstrip("/").split("/")[-1]
             .replace("-", " ").replace("_", " ")[:120]
            if isinstance(u, str) and u else ""
        )
    )
    df = df[df["headline"].str.strip().ne("")]

    # Sentiment from GDELT V2Tone
    df["gdelt_sentiment"] = df["tone_raw"].apply(_parse_tone)
    df["gdelt_label"]     = df["gdelt_sentiment"].apply(_sentiment_label)
    df["provider"]        = "gdelt_bq"
    df["source"]          = df["source"].fillna("").astype(str)

    new_data = df[["headline", "Date", "company", "provider", "source", "url",
                   "gdelt_sentiment", "gdelt_label"]].copy()

    # Print per-ticker summary
    print("\nTicker summary:")
    for ticker, grp in new_data.groupby("company"):
        print(f"  {ticker}: {len(grp)} rows  ({grp.Date.min()} -> {grp.Date.max()})")

    # Merge with existing CSV
    if OUTPUT_PATH.exists():
        existing = pd.read_csv(OUTPUT_PATH)
        for col in ["gdelt_sentiment", "gdelt_label"]:
            if col not in existing.columns:
                existing[col] = None
        combined = pd.concat([existing, new_data], ignore_index=True)
    else:
        combined = new_data

    combined = (
        combined
        .drop_duplicates(subset=["headline", "Date", "company"])
        .sort_values(["Date", "company"])
        .reset_index(drop=True)
    )
    combined.to_csv(OUTPUT_PATH, index=False)
    print(f"\nDone. Total rows in news_headlines.csv: {len(combined)}")
    print(f"   Saved -> {OUTPUT_PATH}")
    return OUTPUT_PATH


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=None)
    parser.add_argument("--start",   default=START_DATE)
    parser.add_argument("--end",     default=END_DATE)
    args = parser.parse_args()
    fetch_gdelt_bq(start=args.start, end=args.end, project=args.project)
