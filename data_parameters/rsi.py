import pandas as pd

#Define the file path
path = "data/raw/AAPL_2020.csv"

#Read the CSV file
data = pd.read_csv(path,index_col =0, parse_dates=True)

#Calulate the RSI indicator
def rsi(data,period=None):
    #Decides time as 5% of dataset size, bounded between 10 and 50
    if period is None:
        dataset_size = len(data)
        period = max(10, min(int(dataset_size * 0.05), 50))
    #Initial Delta Calculation
    delta = data['Close'].diff()
    gain = (delta.where(delta > 0, 0)).fillna(0)
    loss = (-delta.where(delta < 0, 0)).fillna(0)
    #Average out the values:
    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()
    #Smoothen the data using Wilder's method
    for i in range(period,len(data)):
        avg_gain.iloc[i] = (avg_gain.iloc[i-1] * (period - 1) + gain.iloc[i]) / period
        avg_loss.iloc[i] = (avg_loss.iloc[i-1] * (period - 1) + loss.iloc[i]) / period
    #Final RSI Calculation
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi
