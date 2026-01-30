"""
Feature Engineering and Integration Pipeline

This module integrates multiple data modalities into a unified feature set for machine learning.
It combines:
1. Stock market OHLCV data from Yahoo Finance
2. Technical indicators (RSI, MACD, EMA) for momentum and trend analysis
3. Sentiment metrics from NLP analysis of financial news

The resulting feature matrix serves as input to downstream prediction models.

"""

import pandas as pd
import os
import sys
import logging

sys.path.append('src')

# Use direct imports from src modules
import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)
sys.path.insert(0, current_dir)

from data.yfinance_fetcher import fetch_data
from features import rsi, macd, ema
from sentiment_pipeline import run_sentiment_pipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def fetch_stock_data_with_indicators(ticker, from_date, to_date):
    """
    Fetch stock data and calculate technical indicators.

    Args:
        ticker (str): Stock ticker (e.g., 'AAPL')
        from_date (str): Start date 'YYYY-MM-DD'
        to_date (str): End date 'YYYY-MM-DD'

    Returns:
        pd.DataFrame: Stock data with technical indicators
    """
    print(f"Fetching stock data for {ticker}...")

    # Fetch OHLCV data
    temp_file = f'data/raw/temp_{ticker}.csv'
    stock_df = fetch_data(ticker, from_date, to_date, temp_file)

    # Read the saved CSV
    stock_df = pd.read_csv(temp_file)

    print("Calculating technical indicators...")

    # Calculate RSI
    stock_df['RSI'] = rsi(stock_df)

    # Calculate MACD
    macd_line, signal_line = macd(stock_df)
    stock_df['MACD'] = macd_line
    stock_df['MACD_Signal'] = signal_line

    # Calculate EMA (12 and 26 day)
    stock_df['EMA_12'] = ema(stock_df, period=12)
    stock_df['EMA_26'] = ema(stock_df, period=26)

    # Convert Date to date type (remove time if present)
    stock_df['Date'] = pd.to_datetime(stock_df['Date']).dt.date

    print(f"Calculated indicators for {len(stock_df)} trading days")

    return stock_df


def merge_features(ticker, from_date, to_date):
    """
    Merge stock data with sentiment data.

    Args:
        ticker (str): Stock ticker (e.g., 'AAPL')
        from_date (str): Start date 'YYYY-MM-DD'
        to_date (str): End date 'YYYY-MM-DD'

    Returns:
        pd.DataFrame: Merged feature table
    """

    # STEP 1: Get stock data with indicators
    stock_df = fetch_stock_data_with_indicators(ticker, from_date, to_date)

    # STEP 2: Load sentiment data
    sentiment_path = f'data/processed/sentiment_daily_{ticker}.csv'

    if not os.path.exists(sentiment_path):
        raise FileNotFoundError(f"Sentiment data not found: {sentiment_path}")

    print(f"Loading sentiment data from {sentiment_path}...")
    sentiment_df = pd.read_csv(sentiment_path)

    # Convert sentiment date to date type
    sentiment_df['date'] = pd.to_datetime(sentiment_df['date']).dt.date

    # STEP 3: Merge on Date (left join - keep all stock trading days)
    print("Merging stock data with sentiment data...")
    merged_df = stock_df.merge(
        sentiment_df,
        left_on='Date',
        right_on='date',
        how='left'
    )

    # Drop duplicate date column
    merged_df = merged_df.drop(columns=['date'])

    # STEP 4: Fill missing sentiment values
    # Forward fill: if no news on a day, use previous day's sentiment
    sentiment_cols = ['avg_positive', 'avg_negative', 'avg_neutral',
                      'avg_confidence', 'news_volume', 'sentiment_momentum']

    merged_df[sentiment_cols] = merged_df[sentiment_cols].fillna(method='ffill')

    # If still NaN (beginning of dataset), fill with neutral values
    merged_df['avg_positive'] = merged_df['avg_positive'].fillna(0.33)
    merged_df['avg_negative'] = merged_df['avg_negative'].fillna(0.33)
    merged_df['avg_neutral'] = merged_df['avg_neutral'].fillna(0.34)
    merged_df['avg_confidence'] = merged_df['avg_confidence'].fillna(0.5)
    merged_df['news_volume'] = merged_df['news_volume'].fillna(0)
    merged_df['sentiment_momentum'] = merged_df['sentiment_momentum'].fillna(0)

    # STEP 5: Save merged features
    save_path = f'data/processed/merged_features_{ticker}.csv'
    os.makedirs('data/processed', exist_ok=True)
    merged_df.to_csv(save_path, index=False)

    print(f"Saved merged features to {save_path}")
    print(f"Final dataset: {len(merged_df)} rows, {len(merged_df.columns)} columns")

    return merged_df


def run_complete_pipeline(ticker, from_date, to_date):
    """
    Run the complete Month 2 pipeline: news → sentiment → merge with stock data.

    Args:
        ticker (str): Stock ticker (e.g., 'AAPL')
        from_date (str): Start date 'YYYY-MM-DD'
        to_date (str): End date 'YYYY-MM-DD'

    Returns:
        pd.DataFrame: Final merged feature table
    """

    print("="*60)
    print("STARTING COMPLETE MONTH 2 PIPELINE")
    print("="*60)

    # STEP 1: Run sentiment pipeline (fetch news + analyze)
    print("\n[1/2] Running sentiment analysis pipeline...")
    run_sentiment_pipeline(ticker, from_date, to_date)

    # STEP 2: Merge with stock data and indicators
    print("\n[2/2] Merging with stock data and technical indicators...")
    final_df = merge_features(ticker, from_date, to_date)

    print("\n" + "="*60)
    print("PIPELINE COMPLETE!")
    print("="*60)

    return final_df


if __name__ == "__main__":
    # Run complete pipeline for AAPL
    ticker = "AAPL"
    from_date = "2025-10-23"
    to_date = "2025-11-23"

    final_df = run_complete_pipeline(ticker, from_date, to_date)

    print("\n--- Final Feature Table Preview ---")
    print(final_df.head(10))

    print("\n--- Columns ---")
    print(final_df.columns.tolist())

    print("\n--- Info ---")
    print(final_df.info())

    print("\n--- Sentiment Stats ---")
    print(final_df[['avg_positive', 'avg_negative', 'sentiment_momentum', 'news_volume']].describe())
