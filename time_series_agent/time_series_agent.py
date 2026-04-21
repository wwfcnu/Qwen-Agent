# Copyright 2023 The Qwen team, Alibaba Group. All rights reserved.
# 
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# 
#    http://www.apache.org/licenses/LICENSE-2.0
# 
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Time Series Analysis Agent

A comprehensive agent for time series analysis including:
- Data preprocessing and exploration
- Statistical tests (stationarity, seasonality)
- Forecasting models (ARIMA, Prophet, LSTM, etc.)
- Anomaly detection
- Visualization and interpretation
"""

from qwen_agent.agents import Assistant
from qwen_agent.tools.base import register_tool
from typing import Dict, List, Optional, Union
import json


@register_tool('time_series_analysis')
class TimeSeriesAnalysisTool:
    """
    A comprehensive tool for time series analysis.
    Supports data loading, preprocessing, EDA, forecasting, and anomaly detection.
    """
    name = 'time_series_analysis'
    description = '时间序列分析工具，支持数据加载、预处理、探索性分析、预测建模和异常检测。可以处理CSV/Excel格式的时间序列数据，执行平稳性检验、季节性分解、ARIMA/Prophet预测等任务。'
    parameters = {
        'type': 'object',
        'properties': {
            'task': {
                'type': 'string',
                'description': '分析任务类型',
                'enum': ['load_data', 'preprocess', 'eda', 'decompose', 'stationarity_test', 
                        'forecast_arima', 'forecast_prophet', 'forecast_ml', 'anomaly_detection',
                        'evaluate', 'visualize']
            },
            'data_path': {
                'type': 'string',
                'description': '数据文件路径（CSV或Excel格式）'
            },
            'time_column': {
                'type': 'string',
                'description': '时间列名'
            },
            'value_column': {
                'type': 'string',
                'description': '目标值列名'
            },
            'forecast_steps': {
                'type': 'integer',
                'description': '预测步数'
            },
            'model_type': {
                'type': 'string',
                'description': '模型类型',
                'enum': ['arima', 'sarima', 'prophet', 'exponential_smoothing', 'xgboost', 'lstm']
            },
            'test_type': {
                'type': 'string',
                'description': '检验类型',
                'enum': ['adf', 'kpss', 'ljung_box']
            },
            'anomaly_method': {
                'type': 'string',
                'description': '异常检测方法',
                'enum': ['statistical', 'isolation_forest', 'prophet', 'autoencoder']
            },
            'seasonal_period': {
                'type': 'integer',
                'description': '季节周期（如12表示月度数据的年度季节性）'
            },
            'confidence_level': {
                'type': 'number',
                'description': '置信水平，默认0.95'
            },
            'code': {
                'type': 'string',
                'description': '自定义Python代码（可选）'
            }
        },
        'required': ['task']
    }

    def __init__(self, cfg: Optional[Dict] = None):
        self.cfg = cfg or {}

    def call(self, params: Union[str, dict], **kwargs) -> str:
        """Execute time series analysis task"""
        if isinstance(params, str):
            params = json.loads(params)
        
        task = params.get('task')
        
        # Generate Python code based on task
        code = self._generate_code(params)
        
        # Return code for execution by code_interpreter
        return f"```python\n{code}\n```"

    def _generate_code(self, params: dict) -> str:
        """Generate Python code for the specified task"""
        task = params.get('task')
        data_path = params.get('data_path', '')
        time_column = params.get('time_column', 'date')
        value_column = params.get('value_column', 'value')
        forecast_steps = params.get('forecast_steps', 10)
        model_type = params.get('model_type', 'arima')
        test_type = params.get('test_type', 'adf')
        seasonal_period = params.get('seasonal_period', 12)
        confidence_level = params.get('confidence_level', 0.95)
        custom_code = params.get('code', '')
        
        if custom_code:
            return custom_code
        
        # Common imports
        imports = """
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adf_test, kpss_test, ljung_box
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')
plt.rcParams['figure.figsize'] = (12, 6)
sns.set_style('whitegrid')
"""
        
        if task == 'load_data':
            code = f"""
{imports}
# Load time series data
df = pd.read_csv('{data_path}')
print(f"Data shape: {{df.shape}}")
print(f"Columns: {{df.columns.tolist()}}")
print("\\nFirst 5 rows:")
display(df.head())
print("\\nData types:")
print(df.dtypes)
print("\\nMissing values:")
print(df.isnull().sum())
"""
        
        elif task == 'preprocess':
            code = f"""
{imports}
# Load and preprocess data
df = pd.read_csv('{data_path}')
df['{time_column}'] = pd.to_datetime(df['{time_column}'])
df = df.sort_values('{time_column}')
df = df.set_index('{time_column}')

# Handle missing values
print("Missing values before interpolation:")
print(df['{value_column}'].isnull().sum())

df['{value_column}'] = df['{value_column}'].interpolate(method='linear')
df['{value_column}'] = df['{value_column}'].fillna(method='bfill').fillna(method='ffill')

print("\\nMissing values after interpolation:")
print(df['{value_column}'].isnull().sum())

# Detect outliers using IQR
Q1 = df['{value_column}'].quantile(0.25)
Q3 = df['{value_column}'].quantile(0.75)
IQR = Q3 - Q1
outliers = ((df['{value_column}'] < Q1 - 1.5 * IQR) | (df['{value_column}'] > Q3 + 1.5 * IQR)).sum()
print(f"\\nNumber of outliers detected: {{outliers}}")

print("\\nPreprocessed data summary:")
print(df.describe())
"""
        
        elif task == 'eda':
            code = f"""
{imports}
# Exploratory Data Analysis
df = pd.read_csv('{data_path}')
df['{time_column}'] = pd.to_datetime(df['{time_column}'])
df = df.sort_values('{time_column}')
df = df.set_index('{time_column}')

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Time series plot
axes[0, 0].plot(df.index, df['{value_column}'])
axes[0, 0].set_title('Time Series Plot')
axes[0, 0].set_xlabel('Date')
axes[0, 0].set_ylabel('{value_column}')
axes[0, 0].tick_params(axis='x', rotation=45)

# Rolling statistics
rolling_mean = df['{value_column}'].rolling(window=7).mean()
rolling_std = df['{value_column}'].rolling(window=7).std()
axes[0, 1].plot(df.index, df['{value_column}], label='Original')
axes[0, 1].plot(rolling_mean.index, rolling_mean, label='Rolling Mean', color='red')
axes[0, 1].plot(rolling_std.index, rolling_std, label='Rolling Std', color='green')
axes[0, 1].set_title('Rolling Statistics')
axes[0, 1].legend()
axes[0, 1].tick_params(axis='x', rotation=45)

# Distribution
axes[1, 0].hist(df['{value_column}'], bins=30, edgecolor='black')
axes[1, 0].set_title('Distribution of Values')
axes[1, 0].set_xlabel('{value_column}')
axes[1, 0].set_ylabel('Frequency')

# ACF and PACF
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
plot_acf(df['{value_column}'].dropna(), ax=axes[1, 1], lags=40)
axes[1, 1].set_title('ACF and PACF')

plt.tight_layout()
plt.show()

# Print statistics
print("Descriptive Statistics:")
print(df['{value_column}'].describe())
"""
        
        elif task == 'decompose':
            period = seasonal_period
            code = f"""
{imports}
# Time Series Decomposition
df = pd.read_csv('{data_path}')
df['{time_column}'] = pd.to_datetime(df['{time_column}'])
df = df.sort_values('{time_column}')
df = df.set_index('{time_column}')

# Seasonal decomposition
decomposition = seasonal_decompose(df['{value_column}'], model='additive', period={period})

fig, axes = plt.subplots(4, 1, figsize=(14, 12))
axes[0].plot(decomposition.observed)
axes[0].set_title('Observed')
axes[1].plot(decomposition.trend)
axes[1].set_title('Trend')
axes[2].plot(decomposition.seasonal)
axes[2].set_title('Seasonal')
axes[3].plot(decomposition.resid)
axes[3].set_title('Residual')
plt.tight_layout()
plt.show()

# Print residual statistics
print("Residual Statistics:")
print(decomposition.resid.describe())
print(f"\\nResidual mean: {{decomposition.resid.mean():.4f}}")
print(f"Residual std: {{decomposition.resid.std():.4f}}")
"""
        
        elif task == 'stationarity_test':
            code = f"""
{imports}
# Stationarity Tests
df = pd.read_csv('{data_path}')
df['{time_column}'] = pd.to_datetime(df['{time_column}'])
df = df.sort_values('{time_column}')
df = df.set_index('{time_column}')
series = df['{value_column}'].dropna()

print("=" * 50)
print("STATIONARITY TEST RESULTS")
print("=" * 50)

# ADF Test
if '{test_type}' in ['adf', 'all']:
    print("\\n--- Augmented Dickey-Fuller (ADF) Test ---")
    adf_result = adf_test(series)
    print(f"ADF Statistic: {{adf_result[0]:.4f}}")
    print(f"p-value: {{adf_result[1]:.4f}}")
    print("Critical Values:")
    for key, value in adf_result[4].items():
        print(f"  {{key}}: {{value:.4f}}")
    if adf_result[1] < 0.05:
        print("\\n✓ Series is stationary (reject null hypothesis)")
    else:
        print("\\n✗ Series is NOT stationary (fail to reject null hypothesis)")

# KPSS Test
if '{test_type}' in ['kpss', 'all']:
    print("\\n--- KPSS Test ---")
    kpss_result = kpss_test(series, regression='c')
    print(f"KPSS Statistic: {{kpss_result[0]:.4f}}")
    print(f"p-value: {{kpss_result[1]:.4f}}")
    print("Critical Values:")
    for key, value in kpss_result[3].items():
        print(f"  {{key}}: {{value:.4f}}")
    if kpss_result[1] > 0.05:
        print("\\n✓ Series is stationary (fail to reject null hypothesis)")
    else:
        print("\\n✗ Series is NOT stationary (reject null hypothesis)")

# Ljung-Box Test
if '{test_type}' in ['ljung_box', 'all']:
    print("\\n--- Ljung-Box Test (White Noise) ---")
    lb_result = ljung_box(series.dropna(), lags=20)
    print(f"Ljung-Box Statistic: {{lb_result[0]:.4f}}")
    print(f"p-value: {{lb_result[1]:.4f}}")
    if lb_result[1] > 0.05:
        print("\\n✓ Series appears to be white noise")
    else:
        print("\\n✗ Series has significant autocorrelation")
"""
        
        elif task.startswith('forecast_'):
            code = self._generate_forecast_code(params, imports)
        
        elif task == 'anomaly_detection':
            code = self._generate_anomaly_code(params, imports)
        
        elif task == 'evaluate':
            code = f"""
{imports}
# Model Evaluation
df = pd.read_csv('{data_path}')
df['{time_column}'] = pd.to_datetime(df['{time_column}'])
df = df.sort_values('{time_column}')

# Split data
train_size = int(len(df) * 0.8)
train = df.iloc[:train_size]
test = df.iloc[train_size:]

actual = test['{value_column}'].values

# Load predictions (assuming they exist)
# This is a template - actual implementation depends on previous forecasts
print("Evaluation Metrics Template:")
print("Please run a forecast first, then compare predictions with actual values")
print(f"Test set size: {{len(test)}}")
print(f"Test set date range: {{test['{time_column}'].min()}} to {{test['{time_column}'].max()}}")
"""
        
        elif task == 'visualize':
            code = f"""
{imports}
# Advanced Visualization
df = pd.read_csv('{data_path}')
df['{time_column}'] = pd.to_datetime(df['{time_column}'])
df = df.sort_values('{time_column}')
df = df.set_index('{time_column}')

fig = plt.figure(figsize=(16, 12))

# Original series
ax1 = plt.subplot(3, 2, 1)
ax1.plot(df.index, df['{value_column}'])
ax1.set_title('Original Time Series')
ax1.set_ylabel('{value_column}')

# Monthly pattern
df_monthly = df.copy()
df_monthly['month'] = df_monthly.index.month
df_monthly['year'] = df_monthly.index.year
monthly_avg = df_monthly.groupby('month')['{value_column}'].mean()
ax2 = plt.subplot(3, 2, 2)
ax2.bar(monthly_avg.index, monthly_avg.values)
ax2.set_title('Monthly Average Pattern')
ax2.set_xlabel('Month')
ax2.set_xticks(range(1, 13))

# Yearly trend
if len(df) > 365:
    df_yearly = df.resample('Y').mean()
    ax3 = plt.subplot(3, 2, 3)
    ax3.plot(df_yearly.index, df_yearly['{value_column}'], marker='o')
    ax3.set_title('Yearly Trend')
    ax3.set_ylabel('Average {value_column}')

# Heatmap by hour and day of week (if hourly data)
if len(df) > 168:  # At least a week of hourly data
    df_viz = df.copy()
    df_viz['hour'] = df_viz.index.hour
    df_viz['dayofweek'] = df_viz.index.dayofweek
    heatmap_data = df_viz.pivot_table(values='{value_column}', index='dayofweek', columns='hour', aggfunc='mean')
    ax4 = plt.subplot(3, 2, 4)
    im = ax4.imshow(heatmap_data, cmap='YlOrRd')
    ax4.set_xlabel('Hour')
    ax4.set_ylabel('Day of Week')
    ax4.set_title('Heatmap by Hour and Day')
    plt.colorbar(im, ax=ax4)

# Box plot by month
ax5 = plt.subplot(3, 2, 5)
df_box = df.copy()
df_box['month'] = df_box.index.month
df_box.boxplot(column='{value_column}', by='month', ax=ax5)
ax5.set_title('Monthly Distribution')
ax5.set_xlabel('Month')
ax5.set_ylabel('{value_column}')

# Lag plot
from pandas.plotting import lag_plot
ax6 = plt.subplot(3, 2, 6)
lag_plot(df['{value_column}'].dropna(), lag=1, ax=ax6)
ax6.set_title('Lag Plot (lag=1)')

plt.tight_layout()
plt.show()
"""
        
        else:
            code = f"""
print("Unknown task: {{task}}")
print("Available tasks: load_data, preprocess, eda, decompose, stationarity_test, forecast_*, anomaly_detection, evaluate, visualize")
"""
        
        return code

    def _generate_forecast_code(self, params: dict, imports: str) -> str:
        """Generate forecasting code"""
        model_type = params.get('model_type', 'arima')
        forecast_steps = params.get('forecast_steps', 10)
        time_column = params.get('time_column', 'date')
        value_column = params.get('value_column', 'value')
        data_path = params.get('data_path', '')
        seasonal_period = params.get('seasonal_period', 12)
        confidence_level = params.get('confidence_level', 0.95)
        
        if model_type == 'arima':
            code = f"""
{imports}
# ARIMA Forecasting
df = pd.read_csv('{data_path}')
df['{time_column}'] = pd.to_datetime(df['{time_column}'])
df = df.sort_values('{time_column}')
df = df.set_index('{time_column}')
series = df['{value_column}'].dropna()

# Split data
train_size = int(len(series) * 0.8)
train = series.iloc[:train_size]
test = series.iloc[train_size:]

print("Fitting ARIMA model...")
# Auto-select ARIMA parameters (simplified)
model = ARIMA(train, order=(1, 1, 1))
model_fit = model.fit()
print(model_fit.summary())

# Forecast
forecast_result = model_fit.get_forecast(steps={forecast_steps})
forecast_values = forecast_result.predicted_mean
conf_int = forecast_result.conf_int(alpha=1-{confidence_level})

# Plot
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(train.index, train, label='Training Set')
ax.plot(test.index, test, label='Test Set')
ax.plot(forecast_values.index, forecast_values, label='Forecast', color='red')
ax.fill_between(conf_int.index, conf_int.iloc[:, 0], conf_int.iloc[:, 1], 
                alpha=0.3, color='pink', label=f'{{int({confidence_level}*100)}}% Confidence Interval')
ax.set_title('ARIMA Forecast')
ax.set_xlabel('Date')
ax.set_ylabel('{value_column}')
ax.legend()
plt.tight_layout()
plt.show()

# If test set exists, evaluate
if len(test) > 0:
    # Forecast for test period
    test_forecast = model_fit.get_forecast(steps=len(test))
    test_pred = test_forecast.predicted_mean
    
    mae = mean_absolute_error(test, test_pred)
    rmse = np.sqrt(mean_squared_error(test, test_pred))
    mape = np.mean(np.abs((test - test_pred) / test)) * 100
    
    print("\\n" + "="*50)
    print("MODEL EVALUATION ON TEST SET")
    print("="*50)
    print(f"MAE: {{mae:.4f}}")
    print(f"RMSE: {{rmse:.4f}}")
    print(f"MAPE: {{mape:.2f}}%")
    
print("\\nForecast values:")
for idx, val in forecast_values.items():
    print(f"{{idx}}: {{val:.4f}}")
"""
        
        elif model_type == 'prophet':
            code = f"""
{imports}
try:
    from prophet import Prophet
except ImportError:
    print("Installing prophet...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "prophet"])
    from prophet import Prophet

# Prophet Forecasting
df = pd.read_csv('{data_path}')
df['{time_column}'] = pd.to_datetime(df['{time_column}'])
df = df.sort_values('{time_column}')

# Prepare data for Prophet
prophet_df = df.rename(columns={{'{time_column}': 'ds', '{value_column}': 'y'}})

# Split data
train_size = int(len(prophet_df) * 0.8)
train = prophet_df.iloc[:train_size]
test = prophet_df.iloc[train_size:]

print("Fitting Prophet model...")
model = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=True)
model.fit(train)

# Forecast
future = model.make_future_dataframe(periods={forecast_steps})
forecast = model.predict(future)

# Plot
fig = model.plot(forecast)
plt.title('Prophet Forecast')
plt.show()

# Plot components
fig_components = model.plot_components(forecast)
plt.show()

# Evaluate on test set
if len(test) > 0:
    test_pred = forecast.iloc[:len(test)]['yhat'].values
    actual = test['y'].values
    
    mae = mean_absolute_error(actual, test_pred)
    rmse = np.sqrt(mean_squared_error(actual, test_pred))
    mape = np.mean(np.abs((actual - test_pred) / actual)) * 100
    
    print("\\n" + "="*50)
    print("MODEL EVALUATION ON TEST SET")
    print("="*50)
    print(f"MAE: {{mae:.4f}}")
    print(f"RMSE: {{rmse:.4f}}")
    print(f"MAPE: {{mape:.2f}}%")

print("\\nForecast summary:")
display(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail({forecast_steps}))
"""
        
        elif model_type == 'exponential_smoothing':
            code = f"""
{imports}
# Exponential Smoothing (Holt-Winters)
df = pd.read_csv('{data_path}')
df['{time_column}'] = pd.to_datetime(df['{time_column}'])
df = df.sort_values('{time_column}')
df = df.set_index('{time_column}')
series = df['{value_column}'].dropna()

# Split data
train_size = int(len(series) * 0.8)
train = series.iloc[:train_size]
test = series.iloc[train_size:]

print("Fitting Exponential Smoothing model...")
# Holt-Winters method
model = ExponentialSmoothing(
    train, 
    trend='add', 
    seasonal='add', 
    seasonal_periods={seasonal_period}
)
model_fit = model.fit()
print(f"AIC: {{model_fit.aic:.4f}}")
print(f"BIC: {{model_fit.bic:.4f}}")

# Forecast
forecast_values = model_fit.forecast({forecast_steps})

# Plot
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(train.index, train, label='Training Set')
ax.plot(test.index, test, label='Test Set')
ax.plot(forecast_values.index, forecast_values, label='Forecast', color='red')
ax.set_title('Exponential Smoothing Forecast')
ax.set_xlabel('Date')
ax.set_ylabel('{value_column}')
ax.legend()
plt.tight_layout()
plt.show()

# Evaluate
if len(test) > 0:
    test_pred = model_fit.forecast(len(test))
    
    mae = mean_absolute_error(test, test_pred)
    rmse = np.sqrt(mean_squared_error(test, test_pred))
    mape = np.mean(np.abs((test - test_pred) / test)) * 100
    
    print("\\n" + "="*50)
    print("MODEL EVALUATION ON TEST SET")
    print("="*50)
    print(f"MAE: {{mae:.4f}}")
    print(f"RMSE: {{rmse:.4f}}")
    print(f"MAPE: {{mape:.2f}}%")

print("\\nForecast values:")
for idx, val in forecast_values.items():
    print(f"{{idx}}: {{val:.4f}}")
"""
        
        else:  # Default to ML-based approach
            code = f"""
{imports}
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

# ML-based Time Series Forecasting
df = pd.read_csv('{data_path}')
df['{time_column}'] = pd.to_datetime(df['{time_column}'])
df = df.sort_values('{time_column}')

# Feature engineering
df['year'] = df['{time_column}'].dt.year
df['month'] = df['{time_column}'].dt.month
df['day'] = df['{time_column}'].dt.day
df['dayofweek'] = df['{time_column}'].dt.dayofweek
df['dayofyear'] = df['{time_column}'].dt.dayofyear

# Lag features
for lag in [1, 7, 30]:
    df[f'lag_{{lag}}'] = df['{value_column}'].shift(lag)

# Rolling features
for window in [7, 30]:
    df[f'rolling_mean_{{window}}'] = df['{value_column}'].shift(1).rolling(window=window).mean()
    df[f'rolling_std_{{window}}'] = df['{value_column}'].shift(1).rolling(window=window).std()

df = df.dropna()

X = df.drop(['{time_column}', '{value_column}'], axis=1)
y = df['{value_column}']

# Split data
train_size = int(len(X) * 0.8)
X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Fitting Random Forest model...")
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train_scaled, y_train)

# Feature importance
feature_importance = pd.DataFrame({{
    'feature': X.columns,
    'importance': model.feature_importances_
}}).sort_values('importance', ascending=False)
print("\\nTop 10 Important Features:")
print(feature_importance.head(10))

# Predictions
test_pred = model.predict(X_test_scaled)

mae = mean_absolute_error(y_test, test_pred)
rmse = np.sqrt(mean_squared_error(y_test, test_pred))
mape = np.mean(np.abs((y_test - test_pred) / y_test)) * 100

print("\\n" + "="*50)
print("MODEL EVALUATION ON TEST SET")
print("="*50)
print(f"MAE: {{mae:.4f}}")
print(f"RMSE: {{rmse:.4f}}")
print(f"MAPE: {{mape:.2f}}%")

# Plot actual vs predicted
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(y_test.index, y_test.values, label='Actual')
ax.plot(y_test.index, test_pred, label='Predicted', alpha=0.7)
ax.set_title('ML Model: Actual vs Predicted')
ax.set_xlabel('Date')
ax.set_ylabel('{value_column}')
ax.legend()
plt.tight_layout()
plt.show()
"""
        
        return code

    def _generate_anomaly_code(self, params: dict, imports: str) -> str:
        """Generate anomaly detection code"""
        method = params.get('anomaly_method', 'statistical')
        time_column = params.get('time_column', 'date')
        value_column = params.get('value_column', 'value')
        data_path = params.get('data_path', '')
        confidence_level = params.get('confidence_level', 0.95)
        
        if method == 'statistical':
            code = f"""
{imports}
# Statistical Anomaly Detection
df = pd.read_csv('{data_path}')
df['{time_column}'] = pd.to_datetime(df['{time_column}'])
df = df.sort_values('{time_column}')
df = df.set_index('{time_column}')
series = df['{value_column}'].dropna()

# Z-score method
z_threshold = 3
z_scores = np.abs((series - series.mean()) / series.std())
anomalies_z = series[z_scores > z_threshold]

# IQR method
Q1 = series.quantile(0.25)
Q3 = series.quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
anomalies_iqr = series[(series < lower_bound) | (series > upper_bound)]

print("="*50)
print("ANOMALY DETECTION RESULTS")
print("="*50)
print(f"\\nZ-score method (threshold={{z_threshold}}):")
print(f"  Number of anomalies: {{len(anomalies_z)}}")
print(f"  Percentage: {{len(anomalies_z)/len(series)*100:.2f}}%")
if len(anomalies_z) > 0:
    print(f"  Anomaly dates: {{anomalies_z.index.tolist()}}")

print(f"\\nIQR method:")
print(f"  Lower bound: {{lower_bound:.4f}}")
print(f"  Upper bound: {{upper_bound:.4f}}")
print(f"  Number of anomalies: {{len(anomalies_iqr)}}")
print(f"  Percentage: {{len(anomalies_iqr)/len(series)*100:.2f}}%")
if len(anomalies_iqr) > 0:
    print(f"  Anomaly dates: {{anomalies_iqr.index.tolist()}}")

# Plot
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(series.index, series, label='Time Series', alpha=0.7)
ax.scatter(anomalies_iqr.index, anomalies_iqr, color='red', s=50, label='Anomalies (IQR)', zorder=5)
ax.axhline(lower_bound, color='orange', linestyle='--', label='Lower Bound')
ax.axhline(upper_bound, color='orange', linestyle='--', label='Upper Bound')
ax.set_title('Anomaly Detection (Statistical Methods)')
ax.set_xlabel('Date')
ax.set_ylabel('{value_column}')
ax.legend()
plt.tight_layout()
plt.show()
"""
        
        elif method == 'isolation_forest':
            code = f"""
{imports}
from sklearn.ensemble import IsolationForest

# Isolation Forest Anomaly Detection
df = pd.read_csv('{data_path}')
df['{time_column}'] = pd.to_datetime(df['{time_column}'])
df = df.sort_values('{time_column}')
df = df.set_index('{time_column}')
series = df['{value_column}'].dropna()

# Prepare data
X = series.values.reshape(-1, 1)

# Fit Isolation Forest
contamination = 0.05  # Expected proportion of outliers
model = IsolationForest(contamination=contamination, random_state=42)
predictions = model.fit_predict(X)

# Identify anomalies (-1 indicates anomaly)
anomalies = series[predictions == -1]
normal = series[predictions == 1]

print("="*50)
print("ISOLATION FOREST ANOMALY DETECTION")
print("="*50)
print(f"\\nTotal data points: {{len(series)}}")
print(f"Number of anomalies: {{len(anomalies)}}")
print(f"Percentage: {{len(anomalies)/len(series)*100:.2f}}%")
if len(anomalies) > 0:
    print(f"\\nAnomaly dates:")
    for idx in anomalies.index:
        print(f"  {{idx}}: {{anomalies[idx]:.4f}}")

# Plot
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(normal.index, normal, label='Normal', alpha=0.7)
ax.scatter(anomalies.index, anomalies, color='red', s=50, label='Anomalies', zorder=5)
ax.set_title('Anomaly Detection (Isolation Forest)')
ax.set_xlabel('Date')
ax.set_ylabel('{value_column}')
ax.legend()
plt.tight_layout()
plt.show()
"""
        
        else:  # Default statistical method
            code = f"""
{imports}
# Simple Statistical Anomaly Detection
df = pd.read_csv('{data_path}')
df['{time_column}'] = pd.to_datetime(df['{time_column}'])
df = df.sort_values('{time_column}')
df = df.set_index('{time_column}')
series = df['{value_column}'].dropna()

# Moving average and standard deviation
window = 7
rolling_mean = series.rolling(window=window).mean()
rolling_std = series.rolling(window=window).std()

# Dynamic thresholds
upper_bound = rolling_mean + 2 * rolling_std
lower_bound = rolling_mean - 2 * rolling_std

# Identify anomalies
anomalies = series[(series > upper_bound) | (series < lower_bound)].dropna()

print("="*50)
print("DYNAMIC THRESHOLD ANOMALY DETECTION")
print("="*50)
print(f"\\nWindow size: {{window}}")
print(f"Number of anomalies: {{len(anomalies)}}")
print(f"Percentage: {{len(anomalies)/len(series)*100:.2f}}%")
if len(anomalies) > 0:
    print(f"\\nAnomaly dates:")
    for idx in anomalies.index:
        print(f"  {{idx}}: {{anomalies[idx]:.4f}}")

# Plot
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(series.index, series, label='Time Series', alpha=0.7)
ax.plot(rolling_mean.index, rolling_mean, label=f'{{window}}-day MA', color='green')
ax.plot(upper_bound.index, upper_bound, 'r--', label='Upper Bound', alpha=0.5)
ax.plot(lower_bound.index, lower_bound, 'r--', label='Lower Bound', alpha=0.5)
ax.scatter(anomalies.index, anomalies, color='red', s=50, label='Anomalies', zorder=5)
ax.set_title('Anomaly Detection (Dynamic Thresholds)')
ax.set_xlabel('Date')
ax.set_ylabel('{value_column}')
ax.legend()
plt.tight_layout()
plt.show()
"""
        
        return code


class TimeSeriesAgent(Assistant):
    """
    Time Series Analysis Agent
    
    An intelligent agent specialized in time series analysis tasks including:
    - Data loading and preprocessing
    - Exploratory data analysis (EDA)
    - Statistical tests (stationarity, seasonality)
    - Forecasting with multiple models (ARIMA, Prophet, ML)
    - Anomaly detection
    - Visualization and reporting
    """
    
    def __init__(self, cfg: Optional[Dict] = None):
        # Configure tools for time series analysis
        system_prompt = '''你是一个专业的时间序列分析助手。你可以帮助用户完成以下任务：

1. **数据加载与预处理**：加载CSV/Excel格式的时间序列数据，处理缺失值和异常值
2. **探索性数据分析(EDA)**：可视化时间序列，分析趋势、季节性、周期性
3. **统计检验**：平稳性检验(ADF/KPSS)、白噪声检验、季节性分解
4. **预测建模**：
   - 传统统计模型：ARIMA、SARIMA、指数平滑
   - 现代模型：Prophet
   - 机器学习方法：随机森林、XGBoost
5. **异常检测**：基于统计方法、孤立森林等识别异常点
6. **模型评估**：MAE、RMSE、MAPE等指标评估
7. **可视化报告**：生成专业的分析图表和报告

请根据用户需求选择合适的方法和工具进行分析，并提供清晰的解释和建议。'''
        
        tools = ['code_interpreter', 'time_series_analysis']
        
        super().__init__(cfg={
            'system_prompt': system_prompt,
            'tools': tools,
            **(cfg or {})
        })
