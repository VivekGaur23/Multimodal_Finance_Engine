"""
Financial News Data Preprocessing Module

This module handles the extraction, cleaning, and preprocessing of financial news articles
from the NewsAPI service. It provides functionality to fetch news data for specified stock
tickers and date ranges, perform data quality checks, and prepare the data for downstream
sentiment analysis.

"""

import pandas as pd
from datetime import datetime
from .newsapi_fetcher import fetch_all_articles
import os
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def fetch_and_preprocess_news(ticker, start_date, end_date):
    """
    Fetch and preprocess financial news articles for a given stock ticker.

    This function retrieves news articles from NewsAPI, performs data cleaning operations
    including deduplication, text normalization, and missing value handling, then saves
    the processed data to a CSV file for subsequent analysis.

    Parameters
    ----------
    ticker : str
        Stock ticker symbol (e.g., 'AAPL', 'TSLA', 'GOOGL')
    start_date : str
        Start date for news retrieval in 'YYYY-MM-DD' format
    end_date : str
        End date for news retrieval in 'YYYY-MM-DD' format

    Returns
    -------
    pd.DataFrame
        Processed news data containing columns:
        - date: Publication date (datetime.date)
        - title: Article headline
        - description: Article summary
        - content: Article body text
        - url: Source URL
        - full_text: Concatenated title + description + content for NLP analysis

    Raises
    ------
    ValueError
        If ticker is empty or dates are in invalid format
    Exception
        If NewsAPI request fails or returns error

    Examples
    --------
    >>> df = fetch_and_preprocess_news('AAPL', '2025-01-01', '2025-01-31')
    >>> print(df.shape)
    (150, 6)
    """

    # Input validation
    if not ticker or not isinstance(ticker, str):
        raise ValueError("Ticker must be a non-empty string")

    try:
        datetime.strptime(start_date, '%Y-%m-%d')
        datetime.strptime(end_date, '%Y-%m-%d')
    except ValueError as e:
        raise ValueError(f"Dates must be in YYYY-MM-DD format: {e}")

    logger.info(f"Fetching news articles for {ticker} from {start_date} to {end_date}")

    # Fetch articles from NewsAPI
    try:
        response = fetch_all_articles(
            ticker=ticker,
            source=None,
            domains=None,
            fromdate=start_date,
            todate=end_date,
            language='en',
            sortby='publishedAt',
            pageno=1
        )
    except Exception as e:
        logger.error(f"NewsAPI request failed: {e}")
        raise

    articles = response.get('articles', [])
    logger.info(f"Retrieved {len(articles)} raw articles from NewsAPI")

    # Extract relevant fields from articles
    dates = []
    titles = []
    descriptions = []
    contents = []
    urls = []

    for article in articles:
        dates.append(article.get('publishedAt', ''))
        titles.append(article.get('title', ''))
        descriptions.append(article.get('description', ''))
        contents.append(article.get('content', ''))
        urls.append(article.get('url', ''))

    # Create DataFrame from extracted data
    df = pd.DataFrame({
        'date': dates,
        'title': titles,
        'description': descriptions,
        'content': contents,
        'url': urls
    })

    # Data cleaning and preprocessing
    logger.info("Performing data cleaning and preprocessing")

    # Parse and normalize dates
    df['date'] = pd.to_datetime(df['date']).dt.date

    # Create full_text field by concatenating title, description, and content
    df['full_text'] = (
        df['title'].fillna('') + ' ' +
        df['description'].fillna('') + ' ' +
        df['content'].fillna('')
    )
    df['full_text'] = df['full_text'].str.strip()

    # Data quality filtering
    initial_count = len(df)
    df = df[df['full_text'] != '']  # Remove articles with no text content
    df = df.drop_duplicates(subset=['title'], keep='first')  # Remove duplicate articles
    df = df.sort_values('date').reset_index(drop=True)

    logger.info(f"Removed {initial_count - len(df)} articles during cleaning (empty/duplicate)")
    logger.info(f"Final dataset contains {len(df)} unique articles")

    # Save to CSV
    save_path = f'data/raw/news_{ticker}_{start_date}_to_{end_date}.csv'
    os.makedirs('data/raw', exist_ok=True)
    df.to_csv(save_path, index=False)

    logger.info(f"Saved preprocessed news data to {save_path}")
    logger.info(f"Date range: {df['date'].min()} to {df['date'].max()}")

    return df

if __name__ == "__main__":
    """
    Example usage demonstrating news data preprocessing pipeline.
    """
    # Configuration
    ticker = "AAPL"
    start_date = "2025-10-23"
    end_date = "2025-11-23"

    # Execute preprocessing
    df = fetch_and_preprocess_news(ticker, start_date, end_date)

    # Display results
    print("\n" + "="*70)
    print("NEWS DATA PREPROCESSING - RESULTS SUMMARY")
    print("="*70)
    print(f"\nTicker: {ticker}")
    print(f"Date Range: {start_date} to {end_date}")
    print(f"Total Articles: {len(df)}")
    print(f"\nSample Articles:")
    print(df[['date', 'title']].head(5).to_string(index=False))
    print(f"\nDataset Information:")
    print(df.info())
    print("="*70)
