"""
Data Visualization Module
Author: ANGEL-MAVUYANGWA
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

def set_plotting_style():
    """Set consistent plotting style for all visualizations"""
    plt.style.use('seaborn-v0_8-darkgrid')
    plt.rcParams['figure.figsize'] = (12, 8)
    plt.rcParams['font.size'] = 10

def create_static_visualizations(df, save_path='reports/visualizations.png'):
    """
    Create comprehensive static visualizations
    """
    print("\nStep 4: Creating static visualizations... - visualization.py:24")
    
    if len(df) == 0:
        print("No data available for visualization - visualization.py:27")
        return
    
    set_plotting_style()
    
    os.makedirs('reports', exist_ok=True)
    
    fig = plt.figure(figsize=(15, 14))
    
    # 1. Stock price with moving averages
    if 'Date' in df.columns and 'Close' in df.columns:
        ax1 = plt.subplot(3, 2, 1)
        ax1.plot(df['Date'], df['Close'], label='Close Price', linewidth=1, alpha=0.7)
        
        if 'MA_7' in df.columns:
            ax1.plot(df['Date'], df['MA_7'], label='7-day MA', linewidth=1.5, alpha=0.8)
        if 'MA_30' in df.columns:
            ax1.plot(df['Date'], df['MA_30'], label='30-day MA', linewidth=1.5, alpha=0.8)
            
        ax1.set_title('Stock Price with Moving Averages', fontsize=12, fontweight='bold')
        ax1.set_xlabel('Date')
        ax1.set_ylabel('Price ($)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
    
    # 2. Daily returns distribution
    if 'Daily_Return' in df.columns:
        ax2 = plt.subplot(3, 2, 2)
        returns_clean = df['Daily_Return'].dropna()
        if len(returns_clean) > 0:
            ax2.hist(returns_clean, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
            ax2.axvline(x=0, color='red', linestyle='--', linewidth=1)
            ax2.axvline(x=returns_clean.mean(), color='green', linestyle='--', linewidth=1, 
                       label=f"Mean: {returns_clean.mean():.2f}%")
            ax2.set_title('Daily Returns Distribution', fontsize=12, fontweight='bold')
            ax2.set_xlabel('Daily Return (%)')
            ax2.set_ylabel('Frequency')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
    
    # 3. Monthly returns
    if 'Daily_Return' in df.columns and 'Date' in df.columns:
        ax3 = plt.subplot(3, 2, 3)
        df['Month'] = df['Date'].dt.month
        monthly_returns = df.groupby('Month')['Daily_Return'].mean()
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                  'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        colors = ['red' if x < 0 else 'green' for x in monthly_returns.values]
        ax3.bar(months[:len(monthly_returns)], monthly_returns.values, color=colors, alpha=0.7)
        ax3.set_title('Average Monthly Returns', fontsize=12, fontweight='bold')
        ax3.set_xlabel('Month')
        ax3.set_ylabel('Average Return (%)')
        ax3.grid(True, alpha=0.3, axis='y')
    
    # 4. Volume vs Returns
    if 'Daily_Return' in df.columns and 'Volume' in df.columns:
        ax4 = plt.subplot(3, 2, 4)
        plot_df = df[['Daily_Return', 'Volume']].dropna()
        if len(plot_df) > 0:
            norm_volume = (plot_df['Volume'] - plot_df['Volume'].min()) / (plot_df['Volume'].max() - plot_df['Volume'].min())
            ax4.scatter(plot_df['Daily_Return'], norm_volume, alpha=0.3, s=10, c='purple')
            ax4.set_title('Volume vs Daily Returns', fontsize=12, fontweight='bold')
            ax4.set_xlabel('Daily Return (%)')
            ax4.set_ylabel('Normalized Volume')
            ax4.grid(True, alpha=0.3)
    
    # 5. Volatility over time
    if 'Volatility' in df.columns and 'Date' in df.columns:
        ax5 = plt.subplot(3, 2, 5)
        ax5.plot(df['Date'], df['Volatility'], color='orange', linewidth=1)
        ax5.fill_between(df['Date'], 0, df['Volatility'], alpha=0.3, color='orange')
        ax5.set_title('Rolling Volatility (7-day window)', fontsize=12, fontweight='bold')
        ax5.set_xlabel('Date')
        ax5.set_ylabel('Volatility (%)')
        ax5.grid(True, alpha=0.3)
    
    # 6. Yearly performance
    if 'Close' in df.columns and 'Date' in df.columns:
        ax6 = plt.subplot(3, 2, 6)
        df['Year'] = df['Date'].dt.year
        yearly_first = df.groupby('Year')['Close'].first()
        yearly_last = df.groupby('Year')['Close'].last()
        yearly_return = ((yearly_last - yearly_first) / yearly_first) * 100
        colors_yearly = ['red' if x < 0 else 'green' for x in yearly_return.values]
        ax6.bar(yearly_return.index.astype(str), yearly_return.values, color=colors_yearly, alpha=0.7)
        ax6.set_title('Yearly Performance', fontsize=12, fontweight='bold')
        ax6.set_xlabel('Year')
        ax6.set_ylabel('Annual Return (%)')
        ax6.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Static visualizations saved to {save_path} - visualization.py:119")
    plt.close()

def create_correlation_matrix(df):
    """
    Create correlation matrix heatmap
    """
    print("Creating correlation matrix... - visualization.py:126")
    
    correlation_cols = ['Open', 'High', 'Low', 'Close', 'Volume', 'Daily_Return', 'Volatility']
    existing_cols = [col for col in correlation_cols if col in df.columns]
    
    if len(existing_cols) > 1:
        corr_matrix = df[existing_cols].corr()
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            corr_matrix, 
            annot=True, 
            cmap='coolwarm', 
            center=0, 
            square=True, 
            linewidths=1, 
            cbar_kws={"shrink": 0.8},
            fmt='.2f'
        )
        plt.title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig('reports/correlation_matrix.png', dpi=300)
        plt.close()
        print("Correlation matrix saved to reports/correlation_matrix.png - visualization.py:149")

if __name__ == "__main__":
    try:
        df = pd.read_csv('data/processed/cleaned_stock_data.csv')
        df['Date'] = pd.to_datetime(df['Date'])
        
        create_static_visualizations(df)
        create_correlation_matrix(df)
        
        print("\nAll visualizations complete! - visualization.py:159")
    except Exception as e:
        print(f"Error: {e} - visualization.py:161")