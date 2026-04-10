import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib
import os

def load_data(url_or_path):
    """Load the PJME dataset."""
    df = pd.read_csv(url_or_path)
    df = df.set_index('Datetime')
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    return df

def create_features(df):
    """
    Create time series features based on time series index.
    """
    df = df.copy()
    df['hour'] = df.index.hour
    df['dayofweek'] = df.index.dayofweek
    df['quarter'] = df.index.quarter
    df['month'] = df.index.month
    df['year'] = df.index.year
    df['dayofyear'] = df.index.dayofyear
    df['dayofmonth'] = df.index.day
    df['weekofyear'] = df.index.isocalendar().week.astype(int)
    return df

def train_models(df):
    """Train Random Forest and Linear Regression models."""
    train = df.loc[df.index < '2015-01-01']
    test = df.loc[df.index >= '2015-01-01']

    FEATURES = ['hour', 'dayofweek', 'quarter', 'month', 'year',
                'dayofyear', 'dayofmonth', 'weekofyear']
    TARGET = 'PJME_MW'

    X_train = train[FEATURES]
    y_train = train[TARGET]

    X_test = test[FEATURES]
    y_test = test[TARGET]

    # Random Forest
    rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
    rf.fit(X_train, y_train)
    
    # Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)

    # Predictions
    test['rf_prediction'] = rf.predict(X_test)
    test['lr_prediction'] = lr.predict(X_test)

    # Metrics
    metrics = {
        'rf': {
            'rmse': np.sqrt(mean_squared_error(test[TARGET], test['rf_prediction'])),
            'mae': mean_absolute_error(test[TARGET], test['rf_prediction'])
        },
        'lr': {
            'rmse': np.sqrt(mean_squared_error(test[TARGET], test['lr_prediction'])),
            'mae': mean_absolute_error(test[TARGET], test['lr_prediction'])
        }
    }

    return rf, lr, metrics, test

def save_model(model, filename):
    joblib.dump(model, filename)

def load_model(filename):
    return joblib.load(filename)
