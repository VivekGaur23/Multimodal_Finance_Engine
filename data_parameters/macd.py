import pandas as pd
import sys
import os
from data_parameters.ema import ema

# Define the file path
path = "data/raw/AAPL_2020.csv"

# Read the CSV file
data = pd.read_csv(path,index_col =0, parse_dates=True)

# Calculate the MACD indicator
def macd(data , fast=12 , slow=26):
    macd_line = ema(data,fast) - ema(data,slow)
    signal_period = 9
    signal = macd_line.ewm(span=signal_period, adjust=False).mean()
    return macd_line, signal