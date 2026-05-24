"""
Streamlit Dashboard
Author: ANGEL-MAVUYANGWA
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import os

st.set_page_config(page_title="Stock Price Predictor by ANGEL-MAVUYANGWA", layout="wide")

st.title("Stock Price Prediction Dashboard")
st.markdown("**Author: ANGEL-MAVUYANGWA**")
st.markdown("*End-to-end data workflow: Collection -> Cleaning -> Analysis -> Visualization -> Prediction*")

@st.cache_data
def load_data():
    """Load cleaned stock data with auto-detection of columns"""
    try:
        file_path = 'data/processed/cleaned_stock_data.csv'
        if not os.path.exists(file_path):
            st.error(f"Data file not found: {file_path}")
            st.info("Please run: python fix_data.py")
            return None
        
        df = pd.read_csv(file_path)
        
        # Auto-detect date column (could be 'Date', 'date', 'index', first column)
        date_col = None
        for col in df.columns:
            if 'date' in str(col).lower():
                date_col = col
                break
        
        if date_col is None:
            # Use first column as date
            date_col = df.columns[0]
        
        # Convert to datetime
        df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
        df = df.dropna(subset=[date_col])
        
        # Rename to standard 'Date' for consistency
        if date_col != 'Date':
            df.rename(columns={date_col: 'Date'}, inplace=True)
        
        return df
        
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

@st.cache_data
def load_insights():
    """Load insights"""
    try:
        file_path = 'reports/insights_summary.csv'
        if os.path.exists(file_path):
            insights = pd.read_csv(file_path)
            return insights
        return None
    except:
        return None

@st.cache_data
def load_predictions():
    """Load predictions"""
    try:
        file_path = 'reports/future_predictions.csv'
        if os.path.exists(file_path):
            predictions = pd.read_csv(file_path)
            return predictions
        return None
    except:
        return None

# Load data
df = load_data()

if df is None:
    st.stop()

# Display data info in expander
with st.expander("Data Info"):
    st.write(f"Data shape: {df.shape}")
    st.write(f"Columns: {df.columns.tolist()}")
    st.write(f"Date range: {df['Date'].min()} to {df['Date'].max()}")

# Sidebar
st.sidebar.header("Controls")

ticker_options = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]
selected_ticker = st.sidebar.selectbox("Select Stock", ticker_options)

# Date range
min_date = df['Date'].min().date()
max_date = df['Date'].max().date()
date_range = st.sidebar.date_input("Date Range", [min_date, max_date])

# Filter data by date range
if len(date_range) == 2:
    mask = (df['Date'].dt.date >= date_range[0]) & (df['Date'].dt.date <= date_range[1])
    df_filtered = df[mask]
else:
    df_filtered = df

# Metrics row
col1, col2, col3, col4 = st.columns(4)

# Find price column
price_col = None
for col in df_filtered.columns:
    if 'close' in str(col).lower() or 'price' in str(col).lower():
        price_col = col
        break

if price_col is None:
    # Use first numeric column as price
    numeric_cols = df_filtered.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        price_col = numeric_cols[0]

if price_col and len(df_filtered) > 0:
    latest_price = df_filtered[price_col].iloc[-1]
    
    if len(df_filtered) > 1:
        price_change = df_filtered[price_col].iloc[-1] - df_filtered[price_col].iloc[-2]
        price_change_pct = (price_change / df_filtered[price_col].iloc[-2]) * 100 if df_filtered[price_col].iloc[-2] != 0 else 0
    else:
        price_change = 0
        price_change_pct = 0
    
    col1.metric("Current Price", f"${latest_price:.2f}", f"{price_change_pct:.2f}%")
    
    # Find MA columns
    ma_cols = [col for col in df_filtered.columns if 'ma' in str(col).lower() or 'moving' in str(col).lower()]
    if ma_cols:
        col2.metric("Moving Average", f"${df_filtered[ma_cols[0]].iloc[-1]:.2f}")
    
    # Find volume column
    vol_col = None
    for col in df_filtered.columns:
        if 'volume' in str(col).lower():
            vol_col = col
            break
    if vol_col:
        col3.metric("Volume", f"{df_filtered[vol_col].iloc[-1]:,.0f}")
    
    # Find volatility column
    vola_col = None
    for col in df_filtered.columns:
        if 'volatility' in str(col).lower() or 'vol' in str(col).lower():
            vola_col = col
            break
    if vola_col:
        col4.metric("Volatility", f"{df_filtered[vola_col].iloc[-1]:.2f}%")

# Price chart
st.subheader("Price History")

fig = go.Figure()

if price_col and 'Date' in df_filtered.columns:
    fig.add_trace(go.Scatter(x=df_filtered['Date'], y=df_filtered[price_col], name='Price', line=dict(color='blue')))

# Add moving averages if available
for col in df_filtered.columns:
    if 'ma_7' in str(col).lower() or 'ma7' in str(col).lower():
        fig.add_trace(go.Scatter(x=df_filtered['Date'], y=df_filtered[col], name='7-day MA', line=dict(color='orange', dash='dash')))
    if 'ma_30' in str(col).lower() or 'ma30' in str(col).lower():
        fig.add_trace(go.Scatter(x=df_filtered['Date'], y=df_filtered[col], name='30-day MA', line=dict(color='red', dash='dash')))

fig.update_layout(height=500, xaxis_title="Date", yaxis_title="Price ($)")
st.plotly_chart(fig, use_container_width=True)

# Returns distribution
st.subheader("Returns Distribution")

return_col = None
for col in df_filtered.columns:
    if 'return' in str(col).lower():
        return_col = col
        break

if return_col:
    fig2 = px.histogram(df_filtered, x=return_col, nbins=50, title="")
    fig2.update_layout(height=400)
    st.plotly_chart(fig2, use_container_width=True)

# Predictions
st.subheader("7-Day Price Prediction")

predictions = load_predictions()

if predictions is not None:
    fig5 = px.line(predictions, x='Day', y='Predicted_Price', markers=True, title="Predicted Prices for Next 7 Days")
    fig5.update_layout(height=400, yaxis_title="Predicted Price ($)")
    st.plotly_chart(fig5, use_container_width=True)
    st.subheader("Prediction Values")
    st.dataframe(predictions)

st.markdown("---")
st.markdown("*Built with Python, Streamlit, and Machine Learning*")
st.markdown("*End-to-End Data Project by ANGEL-MAVUYANGWA*")