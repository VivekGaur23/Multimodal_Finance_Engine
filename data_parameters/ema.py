import pandas as pd
# Define the file path
path = "data/raw/AAPL_2020.csv"

# Read the CSV file
data = pd.read_csv(path,index_col =0, parse_dates=True)

# Calulate the EMA indicator
def ema(data,period,price_column='Close'):
    return data[price_column].ewm(span=period, adjust=False).mean()

    # EWM refers to Exponential Weighted Moving and we take its mean:

    """
        /* General use of the EMA indicator: */
        EMA(12) - Fast EMA
        EMA(26) - Slow EMA
        MACD Line = EMA(12) - EMA(26)
        Signal Line = EMA(9) of MACD Line
    """
