from src.data_collection.get_stock_data import download_stock_data
from src.data_collection.news_scraper import scrape_headlines
from src.preprocessing.process_stock_data import process_stock_data
from src.preprocessing.sentiment_analysis import run_sentiment_analysis
from src.graph_builder.build_graph import build_correlation_graph


if __name__ == "__main__":
    print(download_stock_data())
    print(scrape_headlines())
    print(process_stock_data())
    print(run_sentiment_analysis())
    print(build_correlation_graph())
