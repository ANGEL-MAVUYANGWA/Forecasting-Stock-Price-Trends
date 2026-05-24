# quick_download.py
import yfinance as yf
import pandas as pd
import os

os.makedirs('data/raw', exist_ok=True)
os.makedirs('data/processed', exist_ok=True)

# Download Apple stock data
print("Downloading Apple stock data... - quick_download.py:10")
df = yf.download("AAPL", start="2020-01-01", end="2024-01-01", progress=False)
df.reset_index(inplace=True)

# Save raw data
df.to_csv('data/raw/raw_stock_data.csv', index=False)
print(f"Saved raw data: {len(df)} rows - quick_download.py:16")

# Create cleaned version
df_clean = df.copy()
df_clean['Daily_Return'] = df_clean['Close'].pct_change() * 100
df_clean['MA_7'] = df_clean['Close'].rolling(7).mean()
df_clean['MA_30'] = df_clean['Close'].rolling(30).mean()
df_clean['Volatility'] = df_clean['Daily_Return'].rolling(7).std()
df_clean = df_clean.fillna(0)

df_clean.to_csv('data/processed/cleaned_stock_data.csv', index=False)
print(f"Saved cleaned data: {len(df_clean)} rows - quick_download.py:27")

print("\nData ready! You can now run the dashboard. - quick_download.py:29")