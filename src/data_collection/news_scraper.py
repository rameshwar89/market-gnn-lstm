from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

URLS = [
    "https://finance.yahoo.com/news/",
    "https://finance.yahoo.com/",
]
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


def scrape_headlines(urls: list[str] | None = None) -> Path:
    script_dir = Path(__file__).resolve().parent
    output_path = (script_dir / "../../data/raw/news_headlines.csv").resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    url_list = urls or URLS
    headlines: list[str] = []

    session = requests.Session()
    for url in url_list:
        response = session.get(url, headers=HEADERS, timeout=30)
        if response.status_code != 200:
            continue
        soup = BeautifulSoup(response.text, "html.parser")
        headlines.extend(
            item.get_text(strip=True) for item in soup.find_all("h3") if item.get_text(strip=True)
        )
        if headlines:
            break

    df = pd.DataFrame(headlines, columns=["headline"]).drop_duplicates()
    if df.empty:
        raise RuntimeError("No headlines collected. Yahoo may be rate-limiting requests.")
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    path = scrape_headlines()
    print(f"Saved headlines to: {path}")
