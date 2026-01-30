"""
Financial news fetching script using Alpha Vantage API.
Provides news and sentiment data for stocks and topics.
"""

import yaml
import os
import requests


config_path = os.path.join(os.path.dirname(__file__), '..', '..', 'config.yaml')
with open(config_path, 'r') as file:
    config = yaml.safe_load(file)

ALPHA_VANTAGE_KEY = config['api_keys']['alpha_vantage']
BASE_URL = 'https://www.alphavantage.co/query'


def fetch_news_sentiment(tickers=None, topics=None, time_from=None, time_to=None, sort='LATEST', limit=50):
    """
    Fetch news and sentiment data from Alpha Vantage.

    Args:
        tickers: Stock ticker symbol(s) (e.g., 'AAPL' or 'AAPL,MSFT')
        topics: Topic category (e.g., 'technology', 'finance', 'earnings', 'ipo', 'merger')
        time_from: Start time in YYYYMMDDTHHMM format (e.g., '20231120T0000')
        time_to: End time in YYYYMMDDTHHMM format (e.g., '20231121T0000')
        sort: Sort order ('LATEST', 'EARLIEST', 'RELEVANCE')
        limit: Number of results to return (1-1000, default 50)

    Returns:
        dict: News articles with sentiment scores and metadata
    """
    params = {
        'function': 'NEWS_SENTIMENT',
        'apikey': ALPHA_VANTAGE_KEY,
        'sort': sort,
        'limit': limit
    }

    if tickers:
        params['tickers'] = tickers
    if topics:
        params['topics'] = topics
    if time_from:
        params['time_from'] = time_from
    if time_to:
        params['time_to'] = time_to

    response = requests.get(BASE_URL, params=params)
    response.raise_for_status()

    return response.json()


def fetch_top_gainers_losers():
    """
    Fetch top gainers, losers, and most actively traded stocks.

    Returns:
        dict: Market movers data including top gainers, losers, and most active
    """
    params = {
        'function': 'TOP_GAINERS_LOSERS',
        'apikey': ALPHA_VANTAGE_KEY
    }

    response = requests.get(BASE_URL, params=params)
    response.raise_for_status()

    return response.json()


def fetch_news_by_ticker(ticker, limit=50):
    """
    Convenience function to fetch news for a specific ticker.

    Args:
        ticker: Stock ticker symbol (e.g., 'AAPL')
        limit: Number of articles to return (default 50)

    Returns:
        dict: News articles with sentiment scores for the specified ticker
    """
    return fetch_news_sentiment(tickers=ticker, limit=limit)


def fetch_news_by_topic(topic, limit=50):
    """
    Convenience function to fetch news by topic category.

    Args:
        topic: Topic category ('technology', 'finance', 'earnings', 'ipo', 'merger', etc.)
        limit: Number of articles to return (default 50)

    Returns:
        dict: News articles with sentiment scores for the specified topic
    """
    return fetch_news_sentiment(topics=topic, limit=limit)
