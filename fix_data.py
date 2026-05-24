# fix_data.py
import pandas as pd
import numpy as np
import os

print("Fixing data files... - fix_data.py:6")

# Create directories
os.makedirs('data/raw', exist_ok=True)
os.makedirs('data/processed', exist_ok=True)

# Generate correct data with 'Date' column
dates = pd.date_range(start='2020-01-01', end='2024-01-01', freq='D')
np.random.seed(42)

# Generate realistic stock data
base_price = 100
returns = np.random.normal(0.0005, 0.02, len(dates))
prices = base_price * (1 + returns).cumprod()

# Create DataFrame with correct column names
df = pd.DataFrame({
    'Date': dates,
    'Open': prices * (1 + np.random.normal(0, 0.01, len(dates))),
    'High': prices * (1 + np.abs(np.random.normal(0, 0.015, len(dates)))),
    'Low': prices * (1 - np.abs(np.random.normal(0, 0.015, len(dates)))),
    'Close': prices,
    'Volume': np.random.randint(50000000, 200000000, len(dates))
})

# Save raw data
df.to_csv('data/raw/raw_stock_data.csv', index=False)
print(f"✓ Raw data saved: {len(df)} rows - fix_data.py:33")

# Create cleaned data with derived features
df_clean = df.copy()
df_clean['Daily_Return'] = df_clean['Close'].pct_change() * 100
df_clean['MA_7'] = df_clean['Close'].rolling(7).mean()
df_clean['MA_30'] = df_clean['Close'].rolling(30).mean()
df_clean['Volatility'] = df_clean['Daily_Return'].rolling(7).std()
df_clean = df_clean.fillna(0)

# Save cleaned data
df_clean.to_csv('data/processed/cleaned_stock_data.csv', index=False)
print(f"✓ Cleaned data saved: {len(df_clean)} rows - fix_data.py:45")

print("\nData files fixed! Now run the dashboard. - fix_data.py:47")