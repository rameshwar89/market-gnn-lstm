from pathlib import Path

import pandas as pd
from transformers import pipeline

MODEL_NAME = "ProsusAI/finbert"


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


def run_sentiment_analysis() -> Path:
    script_dir = Path(__file__).resolve().parent
    input_path = (script_dir / "../../data/raw/news_headlines.csv").resolve()
    output_path = (script_dir / "../../data/processed/news_sentiment.csv").resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    if "headline" not in df.columns:
        raise ValueError("Input file must contain a 'headline' column")

    try:
        sentiment_model = pipeline("sentiment-analysis", model=MODEL_NAME)
        df["sentiment"] = df["headline"].astype(str).apply(
            lambda x: sentiment_model(x)[0]["label"].lower()
        )
    except Exception:
        df["sentiment"] = df["headline"].astype(str).apply(_keyword_sentiment)

    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    path = run_sentiment_analysis()
    print(f"Saved sentiment data to: {path}")
