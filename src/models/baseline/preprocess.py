"""
Shared preprocessing functions for baseline models.
Handles data fetching, technical indicator calculation, and train/test splitting.
"""
#This is taken from the logistic regression file to make it modular and reusable across different models with slight AI modifications:

import talib
import os
import sys

# Add the project root to path to import from data module
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))
from data.raw.yf import fetch_data


def get_project_paths(model_name='logistic_regression'):
    """
    Get standardized paths for data storage.

    Args:
        model_name: Name of the model (used for creating subdirectories)

    Returns:
        dict: Dictionary containing project_root, raw_data_path, and processed_dir
    """
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
    raw_data_path = os.path.join(project_root, 'data', 'raw', 'AAPL_2020.csv')
    processed_dir = os.path.join(project_root, 'data', 'processed', model_name)

    # Create directories if they don't exist
    os.makedirs(os.path.dirname(raw_data_path), exist_ok=True)
    os.makedirs(processed_dir, exist_ok=True)

    return {
        'project_root': project_root,
        'raw_data_path': raw_data_path,
        'processed_dir': processed_dir
    }


def fetch_and_prepare_data(ticker='AAPL', start_date='2020-01-01',
                           end_date='2020-12-31', save_path=None):
    """
    Fetch stock data and perform initial preparation.

    Args:
        ticker: Stock ticker symbol
        start_date: Start date for data
        end_date: End date for data
        save_path: Optional path to save raw data

    Returns:
        pd.DataFrame: Sorted and cleaned stock data
    """
    data = fetch_data(ticker, start_date, end_date, save_path)
    data = data.sort_index()

    print(f"Data range: {data.index[0]} to {data.index[-1]}")
    print(f"Total rows: {len(data)}")

    return data


def calculate_technical_indicators(data):
    """
    Calculate technical indicators using TA-Lib.

    Args:
        data: DataFrame with OHLCV data

    Returns:
        pd.DataFrame: Data with technical indicators added
    """
    df = data.copy()

    # RSI
    df['RSI'] = talib.RSI(df['Close'].values, timeperiod=14)

    # MACD
    df['MACD'], df['MACD_Signal'], df['MACD_Hist'] = talib.MACD(
        df['Close'].values,
        fastperiod=12,
        slowperiod=26,
        signalperiod=9
    )

    # Bollinger Bands
    df['BB_Upper'], df['BB_Middle'], df['BB_Lower'] = talib.BBANDS(
        df['Close'].values,
        timeperiod=20,
        nbdevup=2,
        nbdevdn=2,
        matype=0
    )

    # Returns and Volume Change
    df['Returns'] = df['Close'].pct_change()
    df['Volume_Change'] = df['Volume'].pct_change()

    # Exponential Moving Averages
    df['EMA_12'] = talib.EMA(df['Close'].values, timeperiod=12)
    df['EMA_26'] = talib.EMA(df['Close'].values, timeperiod=26)

    return df


def create_target_variable(data):
    """
    Create binary target variable (1 if next day price is higher, 0 otherwise).

    Args:
        data: DataFrame with Close prices

    Returns:
        pd.DataFrame: Data with Target column added
    """
    df = data.copy()
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    return df


def prepare_features_and_target(data, feature_columns=None):
    """
    Prepare feature matrix X and target vector y, removing NaN values.

    Args:
        data: DataFrame with all features and target
        feature_columns: List of feature column names. If None, uses default set.

    Returns:
        tuple: (X, y, data_clean) - features, target, and cleaned data
    """
    if feature_columns is None:
        feature_columns = [
            'RSI', 'MACD', 'MACD_Signal',
            'BB_Upper', 'BB_Middle', 'BB_Lower',
            'Returns', 'Volume_Change', 'EMA_12', 'EMA_26'
        ]

    data_clean = data.dropna()
    X = data_clean[feature_columns]
    y = data_clean['Target'].astype(int)

    print(f"Clean data rows after removing NaN: {len(data_clean)}")
    print(f"Features: {feature_columns}")

    return X, y, data_clean


def time_series_split(X, y, train_ratio=0.8):
    """
    Perform time-based train/test split (no shuffling to preserve temporal order).

    Args:
        X: Feature matrix
        y: Target vector
        train_ratio: Ratio of data to use for training

    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    split_index = int(train_ratio * len(X))

    X_train = X[:split_index]
    X_test = X[split_index:]
    y_train = y[:split_index]
    y_test = y[split_index:]

    print(f"\nTrain/Test Split:")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")

    return X_train, X_test, y_train, y_test


def full_preprocessing_pipeline(ticker='AAPL', start_date='2020-01-01',
                                end_date='2020-12-31', model_name='baseline',
                                save_intermediate=True):
    """
    Complete preprocessing pipeline from data fetch to train/test split.

    Args:
        ticker: Stock ticker symbol
        start_date: Start date for data
        end_date: End date for data
        model_name: Name of model (for saving processed data)
        save_intermediate: Whether to save intermediate CSV files

    Returns:
        dict: Contains X_train, X_test, y_train, y_test, and data_clean
    """
    # Get paths
    paths = get_project_paths(model_name)

    # Fetch data
    data = fetch_and_prepare_data(ticker, start_date, end_date, paths['raw_data_path'])

    if save_intermediate:
        data.to_csv(os.path.join(paths['processed_dir'], 'RawData.csv'))

    # Calculate technical indicators
    data = calculate_technical_indicators(data)

    if save_intermediate:
        data.to_csv(os.path.join(paths['processed_dir'], 'IndicatorData.csv'))

    # Create target variable
    data = create_target_variable(data)

    if save_intermediate:
        data.to_csv(os.path.join(paths['processed_dir'], 'TargetData.csv'))

    # Prepare features and target
    X, y, data_clean = prepare_features_and_target(data)

    if save_intermediate:
        data_clean.to_csv(os.path.join(paths['processed_dir'], 'FinalData.csv'))

    # Train/test split
    X_train, X_test, y_train, y_test = time_series_split(X, y)

    return {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'data_clean': data_clean,
        'paths': paths
    }
