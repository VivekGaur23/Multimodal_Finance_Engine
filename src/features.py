"""
Technical indicator calculation module.
Contains functions for RSI, MACD, EMA, and other technical analysis features.
"""

import pandas as pd


def ema(data, period, price_column='Close'):
    """
    Calculate Exponential Moving Average (EMA).

    Args:
        data: DataFrame with price data
        period: EMA period (e.g., 12, 26)
        price_column: Column name to calculate EMA on (default: 'Close')

    Returns:
        pd.Series: EMA values

    General use:
        EMA(12) - Fast EMA
        EMA(26) - Slow EMA
        MACD Line = EMA(12) - EMA(26)
        Signal Line = EMA(9) of MACD Line
    """
    return data[price_column].ewm(span=period, adjust=False).mean()


def rsi(data, period=None):
    """
    Calculate Relative Strength Index (RSI).

    Args:
        data: DataFrame with 'Close' column
        period: RSI period. If None, auto-calculated as 5% of dataset size (bounded 10-50)

    Returns:
        pd.Series: RSI values (0-100)
    """
    if period is None:
        dataset_size = len(data)
        period = max(10, min(int(dataset_size * 0.05), 50))

    delta = data['Close'].diff()
    gain = (delta.where(delta > 0, 0)).fillna(0)
    loss = (-delta.where(delta < 0, 0)).fillna(0)

    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()

    for i in range(period, len(data)):
        avg_gain.iloc[i] = (avg_gain.iloc[i-1] * (period - 1) + gain.iloc[i]) / period
        avg_loss.iloc[i] = (avg_loss.iloc[i-1] * (period - 1) + loss.iloc[i]) / period

    rs = avg_gain / avg_loss
    rsi_values = 100 - (100 / (1 + rs))
    return rsi_values


def macd(data, fast=12, slow=26):
    """
    Calculate MACD (Moving Average Convergence Divergence).

    Args:
        data: DataFrame with price data
        fast: Fast EMA period (default: 12)
        slow: Slow EMA period (default: 26)

    Returns:
        tuple: (macd_line, signal_line)
            - macd_line: Fast EMA - Slow EMA
            - signal_line: 9-period EMA of MACD line
    """
    macd_line = ema(data, fast) - ema(data, slow)
    signal_period = 9
    signal = macd_line.ewm(span=signal_period, adjust=False).mean()
    return macd_line, signal
