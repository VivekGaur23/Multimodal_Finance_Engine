import yfinance as yf
import pandas as pd
def fetch_data(ticker, start_date, end_date, filename):
    """
    Downloads historical stock data for a given ticker and date range, processes it, and saves it to a CSV file.

    Parameters:
        ticker (str): The stock ticker symbol to download data for (e.g., 'AAPL').
        start_date (str): The start date for the data in 'YYYY-MM-DD' format.
        end_date (str): The end date for the data in 'YYYY-MM-DD' format.
        filename (str): The path to the CSV file where the data will be saved.

    Returns:
        pandas.DataFrame: A DataFrame containing the processed stock data with columns ['Open', 'High', 'Low', 'Close', 'Volume'] and a DatetimeIndex.
    """
    raw_data = yf.download(tickers=ticker, start=start_date, end=end_date, progress=False, auto_adjust=True)

    if isinstance(raw_data.columns, pd.MultiIndex):
        raw_data.columns = raw_data.columns.droplevel(1)

    data = pd.DataFrame(index=raw_data.index)
    data['Open'] = raw_data['Open'].values
    data['High'] = raw_data['High'].values
    data['Low'] = raw_data['Low'].values
    data['Close'] = raw_data['Close'].values
    data['Volume'] = raw_data['Volume'].values

    data.index.name = 'Date'
    data.reset_index().to_csv(filename, index=False)

    print(f"Data saved to {filename}")
    print(f"Downloaded {len(data)} rows")
    print(f"Columns: {list(data.columns)}")
    return data
