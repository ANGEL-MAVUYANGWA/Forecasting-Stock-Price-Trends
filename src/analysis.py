"""
Data Analysis Module
Author: ANGEL-MAVUYANGWA
"""

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

def load_and_analyze_data(filepath='data/processed/cleaned_stock_data.csv'):
    """
    Load cleaned data and perform comprehensive analysis
    """
    print("\nStep 3: Analyzing the data... - analysis.py:16")
    
    try:
        df = pd.read_csv(filepath)
    except Exception as e:
        print(f"Error: Could not load data file  {e} - analysis.py:21")
        return None, {}
    
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
    
    insights = {}
    
    if 'Close' in df.columns and 'Date' in df.columns:
        df['Year'] = df['Date'].dt.year
        yearly_avg = df.groupby('Year')['Close'].mean()
        if len(yearly_avg) > 0:
            best_year = yearly_avg.idxmax()
            best_year_price = yearly_avg.max()
            insights['best_year'] = f"{best_year} (${best_year_price:.2f})"
            print(f"Insight 1: Best year for closing price: {best_year} at ${best_year_price:.2f} - analysis.py:36")
    
    if 'Daily_Return' in df.columns and 'Date' in df.columns:
        df['Month'] = df['Date'].dt.month
        monthly_returns = df.groupby('Month')['Daily_Return'].mean()
        if len(monthly_returns) > 0:
            best_month = monthly_returns.idxmax()
            best_month_return = monthly_returns.max()
            insights['best_month'] = f"Month {best_month} ({best_month_return:.2f}% average return)"
            print(f"Insight 2: Best performing month is {best_month} with {best_month_return:.2f}% average return - analysis.py:45")
    
    if 'Volume' in df.columns and 'Daily_Return' in df.columns:
        volume_price_corr = df['Volume'].corr(df['Daily_Return'])
        insights['volume_correlation'] = f"{volume_price_corr:.3f}"
        print(f"Insight 3: Volumeprice return correlation is {volume_price_corr:.3f} - analysis.py:50")
    
    if 'Volatility' in df.columns:
        avg_volatility = df['Volatility'].mean()
        insights['avg_volatility'] = f"{avg_volatility:.2f}%"
        print(f"Insight 4: Average daily volatility is {avg_volatility:.2f}% - analysis.py:55")
        
        if 'Date' in df.columns:
            max_vol_idx = df['Volatility'].idxmax()
            max_volatility_date = df.loc[max_vol_idx, 'Date']
            insights['max_volatility_date'] = f"{max_volatility_date}"
            print(f"Insight 5: Highest volatility occurred on {max_volatility_date} - analysis.py:61")
    
    if 'MA_7' in df.columns and 'MA_30' in df.columns:
        df['MA_Crossover'] = np.where(df['MA_7'] > df['MA_30'], 'Bullish', 'Bearish')
        bullish_days = (df['MA_Crossover'] == 'Bullish').sum()
        bullish_percentage = (bullish_days / len(df)) * 100
        insights['bullish_percentage'] = f"{bullish_percentage:.1f}%"
        print(f"Insight 6: Stock was in bullish trend {bullish_percentage:.1f}% of the time - analysis.py:68")
    
    if 'Daily_Return' in df.columns and df['Daily_Return'].std() != 0:
        sharpe_ratio = (df['Daily_Return'].mean() / df['Daily_Return'].std()) * np.sqrt(252)
        insights['sharpe_ratio'] = f"{sharpe_ratio:.2f}"
        print(f"Insight 7: Sharpe ratio (annualized) is {sharpe_ratio:.2f} - analysis.py:73")
    
    if 'Daily_Return' in df.columns:
        cumulative_returns = (1 + df['Daily_Return']/100).cumprod()
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max * 100
        max_drawdown = drawdown.min()
        insights['max_drawdown'] = f"{max_drawdown:.2f}%"
        print(f"Insight 8: Maximum drawdown was {max_drawdown:.2f}% - analysis.py:81")
    
    if 'Daily_Return' in df.columns:
        up_days = (df['Daily_Return'] > 0).sum()
        down_days = (df['Daily_Return'] < 0).sum()
        up_down_ratio = up_days / down_days if down_days > 0 else 0
        insights['up_down_ratio'] = f"{up_down_ratio:.2f}"
        print(f"Insight 9: Up days to down days ratio is {up_down_ratio:.2f} - analysis.py:88")
    
    if 'Close' in df.columns and len(df) > 1:
        start_price = df['Close'].iloc[0]
        end_price = df['Close'].iloc[-1]
        total_return = ((end_price - start_price) / start_price) * 100
        insights['total_return'] = f"{total_return:.2f}%"
        print(f"Insight 10: Total return over period is {total_return:.2f}% - analysis.py:95")
    
    os.makedirs('reports', exist_ok=True)
    
    insights_df = pd.DataFrame([insights]).T
    insights_df.columns = ['Value']
    insights_df.to_csv('reports/insights_summary.csv')
    
    return df, insights

def generate_summary_statistics(df):
    """
    Generate summary statistics for all numerical columns
    """
    print("\n   Generating summary statistics... - analysis.py:109")
    
    numerical_cols = ['Open', 'High', 'Low', 'Close', 'Volume', 'Daily_Return', 'Volatility']
    existing_cols = [col for col in numerical_cols if col in df.columns]
    
    if len(existing_cols) > 0:
        summary_stats = df[existing_cols].describe()
        
        os.makedirs('reports', exist_ok=True)
        summary_stats.to_csv('reports/summary_statistics.csv')
        print("Summary statistics saved to reports/summary_statistics.csv - analysis.py:119")
        return summary_stats
    
    return None

if __name__ == "__main__":
    df, insights = load_and_analyze_data()
    if df is not None:
        generate_summary_statistics(df)
        print("\nAnalysis complete! - analysis.py:128")