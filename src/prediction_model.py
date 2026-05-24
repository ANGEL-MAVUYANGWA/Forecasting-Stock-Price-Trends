"""
Prediction Model Module
Author: ANGEL-MAVUYANGWA
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import os
import warnings
warnings.filterwarnings('ignore')

def prepare_features(df):
    """
    Prepare features for machine learning models
    """
    print("\nStep 5: Preparing features for prediction models... - prediction_model.py:20")
    
    df_features = df.copy()
    
    # Find price column
    price_col = None
    for col in df_features.columns:
        if 'close' in str(col).lower() or 'price' in str(col).lower():
            price_col = col
            break
    
    if price_col is None:
        numeric_cols = df_features.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            price_col = numeric_cols[0]
        else:
            raise ValueError("No numeric columns found for price prediction")
    
    print(f"Using '{price_col}' as target variable - prediction_model.py:38")
    
    # Create lag features
    for lag in [1, 2, 3, 5]:
        df_features[f'Price_Lag_{lag}'] = df_features[price_col].shift(lag)
    
    # Create rolling statistics
    for window in [5, 10, 20]:
        df_features[f'Price_MA_{window}'] = df_features[price_col].rolling(window).mean()
    
    # Create ratio features if columns exist
    high_col = None
    low_col = None
    open_col = None
    
    for col in df_features.columns:
        col_lower = str(col).lower()
        if 'high' in col_lower and not high_col:
            high_col = col
        elif 'low' in col_lower and not low_col:
            low_col = col
        elif 'open' in col_lower and not open_col:
            open_col = col
    
    if high_col and low_col:
        df_features[high_col] = pd.to_numeric(df_features[high_col], errors='coerce')
        df_features[low_col] = pd.to_numeric(df_features[low_col], errors='coerce')
        df_features['High_Low_Ratio'] = df_features[high_col] / df_features[low_col]
    
    if open_col and price_col:
        df_features[open_col] = pd.to_numeric(df_features[open_col], errors='coerce')
        df_features['Close_Open_Ratio'] = df_features[price_col] / df_features[open_col]
    
    # Drop NaN values 
    before_drop = len(df_features)
    df_features = df_features.dropna()
    after_drop = len(df_features)
    dropped_rows = before_drop - after_drop
    
    # FIXED: Proper print statement with f-string
    print(f"Dropped {dropped_rows} rows with NaN values - prediction_model.py:78")
    
    # Select numeric features only
    numeric_cols = df_features.select_dtypes(include=[np.number]).columns.tolist()
    exclude_cols = [price_col, 'Daily_Return', 'Year', 'Month', 'Quarter', 'Trend']
    
    feature_cols = [col for col in numeric_cols if col not in exclude_cols]
    
    # FIXED: Proper indentation for if block
    if len(feature_cols) == 0:
        print("Warning: No feature columns found. Using basic features... - prediction_model.py:88")
        df_features['Returns'] = df_features[price_col].pct_change()
        df_features['Volatility'] = df_features['Returns'].rolling(5).std()
        feature_cols = ['Returns', 'Volatility']
        feature_cols = [col for col in feature_cols if col in df_features.columns]
    
    X = df_features[feature_cols]
    y = df_features[price_col]
    
    # FIXED: Proper f-string print statements
    print(f"Created {len(feature_cols)} features - prediction_model.py:98")
    print(f"Feature columns: {feature_cols} - prediction_model.py:99")
    print(f"Dataset shape: {X.shape} - prediction_model.py:100")
    print(f"Target shape: {y.shape} - prediction_model.py:101")
    
    return X, y, feature_cols, df_features, price_col

def random_forest_model(X, y):
    """
    Train and evaluate Random Forest model
    """
    print("\n   Training Random Forest model... - prediction_model.py:109")
    
    if X is None or y is None or len(X) == 0:
        print("Error: No data available for training - prediction_model.py:112")
        return None, None, {}, None, None, None, None
    
    split_index = int(len(X) * 0.8)
    X_train, X_test = X[:split_index], X[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    rf_model = RandomForestRegressor(
        n_estimators=100, 
        max_depth=10,
        random_state=42, 
        n_jobs=-1
    )
    rf_model.fit(X_train_scaled, y_train)
    
    y_pred_train = rf_model.predict(X_train_scaled)
    y_pred_test = rf_model.predict(X_test_scaled)
    
    metrics = {
        'train_rmse': np.sqrt(mean_squared_error(y_train, y_pred_train)),
        'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred_test)),
        'test_mae': mean_absolute_error(y_test, y_pred_test),
        'test_r2': r2_score(y_test, y_pred_test),
    }
    
    print(f"Train RMSE: ${metrics['train_rmse']:.2f} - prediction_model.py:141")
    print(f"Test RMSE: ${metrics['test_rmse']:.2f} - prediction_model.py:142")
    print(f"Test MAE: ${metrics['test_mae']:.2f} - prediction_model.py:143")
    print(f"Test R2 Score: {metrics['test_r2']:.3f} - prediction_model.py:144")
    
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\n   Top 5 Most Important Features: - prediction_model.py:151")
    for idx, row in feature_importance.head(5).iterrows():
        print(f"{row['feature']}: {row['importance']:.4f} - prediction_model.py:153")
    
    os.makedirs('reports', exist_ok=True)
    feature_importance.to_csv('reports/feature_importance.csv', index=False)
    
    return rf_model, scaler, metrics, X_train_scaled, X_test_scaled, y_train, y_test

def linear_regression_model(X_train_scaled, X_test_scaled, y_train, y_test):
    """
    Train and evaluate Linear Regression model
    """
    print("\n   Training Linear Regression model... - prediction_model.py:164")
    
    lr_model = LinearRegression()
    lr_model.fit(X_train_scaled, y_train)
    
    y_pred_train = lr_model.predict(X_train_scaled)
    y_pred_test = lr_model.predict(X_test_scaled)
    
    metrics = {
        'train_rmse': np.sqrt(mean_squared_error(y_train, y_pred_train)),
        'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred_test)),
        'test_mae': mean_absolute_error(y_test, y_pred_test),
        'test_r2': r2_score(y_test, y_pred_test),
    }
    
    print(f"Train RMSE: ${metrics['train_rmse']:.2f} - prediction_model.py:179")
    print(f"Test RMSE: ${metrics['test_rmse']:.2f} - prediction_model.py:180")
    print(f"Test MAE: ${metrics['test_mae']:.2f} - prediction_model.py:181")
    print(f"Test R2 Score: {metrics['test_r2']:.3f} - prediction_model.py:182")
    
    return lr_model, metrics, y_pred_test

def predict_future_prices(model, scaler, last_known_data, feature_cols, days=7):
    """
    Predict future stock prices
    """
    print(f"\n   Predicting next {days} days of stock prices... - prediction_model.py:190")
    
    predictions = []
    current_data = last_known_data.copy()
    
    for day in range(days):
        try:
            features = current_data[feature_cols].iloc[-1:].values
            features_scaled = scaler.transform(features)
            next_price = model.predict(features_scaled)[0]
            predictions.append(next_price)
            
            # Update current_data for next prediction
            new_row = current_data.iloc[-1:].copy()
            if 'Close' in new_row.columns:
                new_row['Close'] = next_price
            if 'Open' in new_row.columns:
                new_row['Open'] = next_price
            if 'High' in new_row.columns:
                new_row['High'] = next_price * 1.01
            if 'Low' in new_row.columns:
                new_row['Low'] = next_price * 0.99
            current_data = pd.concat([current_data, new_row], ignore_index=True)
        except Exception as e:
            print(f"Warning: Could not predict day {day+1}: {e} - prediction_model.py:214")
            if len(predictions) > 0:
                predictions.append(predictions[-1])
            else:
                predictions.append(current_data['Close'].iloc[-1] if 'Close' in current_data.columns else 100)
    
    return predictions

def save_model_results(rf_metrics, lr_metrics, rf_predictions):
    """
    Save model comparison results
    """
    os.makedirs('reports', exist_ok=True)
    
    results = []
    
    if rf_metrics:
        results.append({
            'Model': 'Random Forest',
            'Test RMSE': rf_metrics.get('test_rmse', 0),
            'Test MAE': rf_metrics.get('test_mae', 0),
            'Test R2': rf_metrics.get('test_r2', 0)
        })
    
    if lr_metrics:
        results.append({
            'Model': 'Linear Regression',
            'Test RMSE': lr_metrics.get('test_rmse', 0),
            'Test MAE': lr_metrics.get('test_mae', 0),
            'Test R2': lr_metrics.get('test_r2', 0)
        })
    
    if results:
        results_df = pd.DataFrame(results)
        results_df.to_csv('reports/model_comparison.csv', index=False)
        print("\n   Model results saved to reports/model_comparison.csv - prediction_model.py:249")
    
    if rf_predictions:
        pred_df = pd.DataFrame({
            'Day': range(1, len(rf_predictions) + 1),
            'Predicted_Price': rf_predictions
        })
        pred_df.to_csv('reports/future_predictions.csv', index=False)
        print("Future predictions saved to reports/future_predictions.csv - prediction_model.py:257")

if __name__ == "__main__":
    try:
        # Load data
        df = pd.read_csv('data/processed/cleaned_stock_data.csv')
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
        
        # Prepare features
        X, y, feature_cols, df_features, price_col = prepare_features(df)
        
        # Train Random Forest
        rf_model, rf_scaler, rf_metrics, X_train_scaled, X_test_scaled, y_train, y_test = random_forest_model(X, y)
        
        # Train Linear Regression
        lr_model, lr_metrics, lr_predictions = linear_regression_model(X_train_scaled, X_test_scaled, y_train, y_test)
        
        # Predict future prices
        rf_predictions = None
        if rf_model is not None and rf_scaler is not None:
            rf_predictions = predict_future_prices(rf_model, rf_scaler, df_features, feature_cols, 7)
            print(f"\n   Random Forest  Next 7 days predictions: - prediction_model.py:279")
            for i, price in enumerate(rf_predictions, 1):
                print(f"Day {i}: ${price:.2f} - prediction_model.py:281")
        
        # Save results
        save_model_results(rf_metrics, lr_metrics, rf_predictions)
        
        print("\nModel training complete! - prediction_model.py:286")
        
    except Exception as e:
        print(f"Error in prediction module: {e} - prediction_model.py:289")