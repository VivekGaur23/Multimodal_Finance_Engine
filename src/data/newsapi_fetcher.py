"""
News fetching script for retrieving financial news data using NewsAPI.
"""

import yaml
import os
from newsapi import NewsApiClient

# Opens the yaml file as per the pyyaml package documentation
config_path = os.path.join(os.path.dirname(__file__), '..', '..', 'config.yaml')
with open(config_path, 'r') as file:
    config = yaml.safe_load(file)

NEWS_API_KEY = config['api_keys']['news_api']

# Intitalize the News API client with API key
newsapi = NewsApiClient(api_key=NEWS_API_KEY)

# Create functions to fetch headlines, all articles, and sources:

def fetch_headline(ticker, source, category, language, country):
    """
    Fetch top headlines related to a specific ticker or topic.

    Args:
        ticker: Search query for the news (e.g., stock ticker or company name)
        source: News source identifier
        category: News category (business, technology, etc.)
        language: Language code (e.g., 'en' for English)
        country: Country code (e.g., 'us' for United States)

    Returns:
        dict: Top headlines matching the query parameters
    """
    top_headlines = newsapi.get_top_headlines(q=ticker,
                                          sources=source,
                                          category=category,
                                          language=language,
                                          country=country)
    return top_headlines

def fetch_all_articles(ticker, source, domains, fromdate, todate, language, sortby, pageno):
    """
    Fetch all articles matching the search criteria.

    Args:
        ticker: Search query for the news (e.g., stock ticker or company name)
        source: News source identifier
        domains: Comma-separated string of domains to restrict search
        fromdate: Start date for article search (format: 'YYYY-MM-DD')
        todate: End date for article search (format: 'YYYY-MM-DD')
        language: Language code (e.g., 'en' for English)
        sortby: Sort order ('relevancy', 'popularity', 'publishedAt')
        pageno: Page number for pagination

    Returns:
        dict: All articles matching the query parameters
    """
    all_articles = newsapi.get_everything(q=ticker,
                                      sources=source,
                                      domains=domains,
                                      from_param=fromdate,
                                      to=todate,
                                      language=language,
                                      sort_by=sortby,
                                      page=pageno)
    return all_articles
def fetch_sources():
    """
    Fetch all available news sources from NewsAPI.

    Returns:
        dict: Available news sources with metadata
    """
    sources = newsapi.get_sources()
    return sources
