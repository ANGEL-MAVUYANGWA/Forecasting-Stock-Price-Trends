"""
Data Collection and Cleaning Module
Author: ANGEL-MAVUYANGWA
"""

import yfinance as yf
import pandas as pd
import numpy as np
import warnings
import os
warnings.filterwarnings('ignore')

def get_messy_stock_data(ticker="AAPL", start_date="2019-01-01", end_date="2024-01-01"):
    """
    Collect stock data and intentionally add messiness for cleaning practice
    """
    print("Step 1: Collecting messy stock data... - data_cleaning.py:17")
    
    df = yf.download(ticker, start=start_date, end=end_date, progress=False)
    df.reset_index(inplace=True)
    
    np.random.seed(42)
    
    if len(df) > 0:
        duplicate_indices = np.random.choice(df.index, size=min(int(len(df)*0.05), len(df)//2), replace=False)
        if len(duplicate_indices) > 0:
            duplicates = df.loc[duplicate_indices].copy()
            df = pd.concat([df, duplicates], ignore_index=True)
    
    missing_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
    for col in missing_cols:
        if col in df.columns:
            missing_idx = np.random.choice(df.index, size=min(int(len(df)*0.03), len(df)), replace=False)
            if len(missing_idx) > 0:
                df.loc[missing_idx, col] = np.nan
    
    if 'Date' in df.columns:
        wrong_date_idx = np.random.choice(df.index, size=min(10, len(df)), replace=False)
        if len(wrong_date_idx) > 0:
            try:
                df.loc[wrong_date_idx, 'Date'] = df.loc[wrong_date_idx, 'Date'].dt.strftime('%d/%m/%Y')
            except:
                pass
    
    if 'Close' in df.columns:
        outlier_idx = np.random.choice(df.index, size=min(5, len(df)), replace=False)
        if len(outlier_idx) > 0:
            df.loc[outlier_idx, 'Close'] = df.loc[outlier_idx, 'Close'] * 100
    
    if 'Volume' in df.columns:
        negative_vol_idx = np.random.choice(df.index, size=min(3, len(df)), replace=False)
        if len(negative_vol_idx) > 0:
            df.loc[negative_vol_idx, 'Volume'] = -abs(df.loc[negative_vol_idx, 'Volume'])
    
    print(f"Collected {len(df)} rows with intentional messiness - data_cleaning.py:55")
    
    return df

def clean_stock_data(df):
    """
    Comprehensive data cleaning function
    """
    print("\nStep 2: Cleaning the messy data... - data_cleaning.py:63")
    
    df_clean = df.copy()
    
    # Flatten multi-index columns if they exist
    if isinstance(df_clean.columns, pd.MultiIndex):
        df_clean.columns = ['_'.join(str(c) for c in col) for col in df_clean.columns]
    
    print("Standardizing dates... - data_cleaning.py:71")
    if 'Date' in df_clean.columns:
        df_clean['Date'] = pd.to_datetime(df_clean['Date'], errors='coerce')
        df_clean = df_clean.dropna(subset=['Date'])
    
    print("Removing duplicate entries... - data_cleaning.py:76")
    before_dup = len(df_clean)
    if 'Date' in df_clean.columns:
        df_clean = df_clean.drop_duplicates(subset=['Date'], keep='first')
    else:
        df_clean = df_clean.drop_duplicates()
    after_dup = len(df_clean)
    removed_dup = before_dup - after_dup
    print(f"Removed {removed_dup} duplicate rows - data_cleaning.py:84")
    
    print("Handling missing values... - data_cleaning.py:86")
    numeric_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
    existing_numeric = [col for col in numeric_cols if col in df_clean.columns]
    
    for col in existing_numeric:
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
        df_clean[col] = df_clean[col].ffill()  # Fixed: use ffill() instead of fillna(method='ffill')
        df_clean[col] = df_clean[col].bfill()  # Fixed: use bfill() instead of fillna(method='bfill')
        df_clean[col] = df_clean[col].fillna(df_clean[col].mean())
    
    print("Fixing negative volume... - data_cleaning.py:96")
    if 'Volume' in df_clean.columns:
        df_clean['Volume'] = df_clean['Volume'].abs()
    
    print("Removing price outliers... - data_cleaning.py:100")
    if 'Close' in df_clean.columns and len(df_clean) > 0:
        mean_close = df_clean['Close'].mean()
        std_close = df_clean['Close'].std()
        if std_close > 0:
            z_scores = np.abs((df_clean['Close'] - mean_close) / std_close)
            before_outliers = len(df_clean)
            df_clean = df_clean[z_scores < 3]
            after_outliers = len(df_clean)
            removed_outliers = before_outliers - after_outliers
            print(f"Removed {removed_outliers} outlier rows - data_cleaning.py:110")
    
    if 'Date' in df_clean.columns:
        df_clean = df_clean.sort_values('Date').reset_index(drop=True)
    
    if 'Close' in df_clean.columns and len(df_clean) > 0:
        df_clean['Daily_Return'] = df_clean['Close'].pct_change() * 100
        df_clean['MA_7'] = df_clean['Close'].rolling(window=7).mean()
        df_clean['MA_30'] = df_clean['Close'].rolling(window=30).mean()
        df_clean['Volatility'] = df_clean['Daily_Return'].rolling(window=7).std()
        
        df_clean['Daily_Return'] = df_clean['Daily_Return'].fillna(0)
        df_clean['MA_7'] = df_clean['MA_7'].bfill()
        df_clean['MA_30'] = df_clean['MA_30'].bfill()
        df_clean['Volatility'] = df_clean['Volatility'].fillna(0)
    
    print(f"Final cleaned dataset: {len(df_clean)} rows, {len(df_clean.columns)} columns - data_cleaning.py:126")
    
    return df_clean

def save_data(df_raw, df_clean):
    """
    Save raw and cleaned data to CSV files
    """
    os.makedirs('data/raw', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)
    
    df_raw.to_csv('data/raw/raw_stock_data.csv', index=False)
    df_clean.to_csv('data/processed/cleaned_stock_data.csv', index=False)
    print("\nData saved to: - data_cleaning.py:139")
    print("data/raw/raw_stock_data.csv - data_cleaning.py:140")
    print("data/processed/cleaned_stock_data.csv - data_cleaning.py:141")

if __name__ == "__main__":
    raw_data = get_messy_stock_data("AAPL", "2020-01-01", "2024-01-01")
    cleaned_data = clean_stock_data(raw_data)
    save_data(raw_data, cleaned_data)