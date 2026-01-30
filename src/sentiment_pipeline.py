"""
Financial News Sentiment Analysis Pipeline

This module implements a comprehensive sentiment analysis system for financial news articles.
It utilizes the FinBERT model (a BERT model fine-tuned on financial text) to classify news
sentiment and aggregate daily sentiment metrics for integration with market data.

The pipeline performs the following operations:
1. Fetches and preprocesses financial news articles
2. Applies FinBERT sentiment classification (positive/negative/neutral)
3. Aggregates article-level sentiment to daily metrics
4. Generates sentiment momentum indicators

"""

import pandas as pd
import os
import sys
import logging

import sys
import os
# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sentiment import FinBERTSentimentAnalyzer
from data.news_preprocess import fetch_and_preprocess_news

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def analyze_sentiments(ticker, from_date, to_date):
    """
    Fetch news and run sentiment analysis on each article.

    Args:
        ticker (str): Stock ticker (e.g., 'AAPL')
        from_date (str): Start date 'YYYY-MM-DD'
        to_date (str): End date 'YYYY-MM-DD'

    Returns:
        pd.DataFrame: News with sentiment scores added
    """
    logger.info(f"Fetching news for {ticker}...")
    fetch_and_preprocess_news(ticker, from_date, to_date)

    file_path = f'data/raw/news_{ticker}_{from_date}_to_{to_date}.csv'
    print(f"Reading news data from {file_path}...")
    df = pd.read_csv(file_path)
    print(f"Loaded {len(df)} articles")

    print("Loading FinBERT model...")
    analyzer = FinBERTSentimentAnalyzer()

    texts = df['full_text'].tolist()
    print("Running sentiment analysis on all articles...")
    results = analyzer.analyze_batch(texts, batch_size=16)

    df['sentiment'] = [r['sentiment'] for r in results]
    df['positive_score'] = [r['scores']['positive'] for r in results]
    df['negative_score'] = [r['scores']['negative'] for r in results]
    df['neutral_score'] = [r['scores']['neutral'] for r in results]
    df['confidence'] = [r['confidence'] for r in results]

    print(f"Sentiment analysis complete!")

    return df


def aggregate_sentiments(df):
    """
    Aggregate sentiment scores by date.

    Args:
        df (pd.DataFrame): DataFrame with sentiment scores per article

    Returns:
        pd.DataFrame: Daily aggregated sentiment metrics
    """
    print("Aggregating sentiment by day...")

    daily = df.groupby('date').agg({
        'positive_score': 'mean',
        'negative_score': 'mean',
        'neutral_score': 'mean',
        'confidence': 'mean',
        'title': 'count'  # Count number of articles per day
    }).reset_index()

    daily.columns = ['date', 'avg_positive', 'avg_negative', 'avg_neutral',
                     'avg_confidence', 'news_volume']

    daily['sentiment_momentum'] = daily['avg_positive'] - daily['avg_negative']
    daily = daily.sort_values('date').reset_index(drop=True)

    print(f"Aggregated to {len(daily)} trading days")

    return daily


def run_sentiment_pipeline(ticker, from_date, to_date):
    """
    Complete sentiment pipeline: fetch news → analyze → aggregate → save.

    Args:
        ticker (str): Stock ticker (e.g., 'AAPL')
        from_date (str): Start date 'YYYY-MM-DD'
        to_date (str): End date 'YYYY-MM-DD'

    Returns:
        pd.DataFrame: Daily aggregated sentiment data
    """

    # STEP 1: Fetch news and run sentiment analysis
    sentiment_df = analyze_sentiments(ticker, from_date, to_date)

    # STEP 2: Save article-level sentiment (for debugging)
    article_save_path = f'data/processed/sentiment_articles_{ticker}.csv'
    os.makedirs('data/processed', exist_ok=True)
    sentiment_df.to_csv(article_save_path, index=False)
    print(f"Saved article-level sentiment to {article_save_path}")

    # STEP 3: Aggregate by day
    daily_sentiment = aggregate_sentiments(sentiment_df)

    # STEP 4: Save daily aggregated sentiment
    daily_save_path = f'data/processed/sentiment_daily_{ticker}.csv'
    daily_sentiment.to_csv(daily_save_path, index=False)
    print(f"Saved daily sentiment to {daily_save_path}")

    return daily_sentiment


if __name__ == "__main__":
    # Run the pipeline on AAPL news
    ticker = "AAPL"
    from_date = "2025-10-23"
    to_date = "2025-11-23"

    daily_sentiment = run_sentiment_pipeline(ticker, from_date, to_date)

    print("\n--- Daily Sentiment Summary ---")
    print(daily_sentiment.head(10))

    print("\n--- Statistics ---")
    print(daily_sentiment.describe())
