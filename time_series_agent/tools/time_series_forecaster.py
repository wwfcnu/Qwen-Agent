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

import json
import os
from typing import Dict, List, Optional, Union

import pandas as pd
import numpy as np

from qwen_agent.tools.base import BaseToolWithFileAccess, register_tool


@register_tool('time_series_forecaster')
class TimeSeriesForecaster(BaseToolWithFileAccess):
    """Build forecasting models for time series: ARIMA, SARIMA, Prophet, Exponential Smoothing, etc."""
    
    description = 'Build and evaluate time series forecasting models including ARIMA, SARIMA, Exponential Smoothing, and generate forecasts with evaluation metrics.'
    parameters = {
        'type': 'object',
        'properties': {
            'model_type': {
                'description': 'Type of forecasting model: "arima", "sarima", "ets", "prophet", "auto"',
                'type': 'string',
                'enum': ['arima', 'sarima', 'ets', 'prophet', 'auto'],
            },
            'forecast_steps': {
                'description': 'Number of steps to forecast into the future',
                'type': 'integer',
            },
            'columns': {
                'description': 'Column name to forecast. If not provided, uses first value column.',
                'type': 'string',
            },
            'train_ratio': {
                'description': 'Ratio of data to use for training (0-1). Default: 0.8',
                'type': 'number',
            },
            'order': {
                'description': 'For ARIMA/SARIMA: (p,d,q) order. If not provided, will auto-select.',
                'type': 'array',
                'items': {'type': 'integer'},
                'minItems': 3,
                'maxItems': 3,
            },
            'seasonal_order': {
                'description': 'For SARIMA: (P,D,Q,s) seasonal order. If not provided, will infer from frequency.',
                'type': 'array',
                'items': {'type': 'integer'},
                'minItems': 4,
                'maxItems': 4,
            },
        },
        'required': ['model_type', 'forecast_steps'],
    }

    def call(self, params: Union[str, dict], files: List[str] = None, **kwargs) -> str:
        super().call(params=params, files=files)
        
        params = self._verify_json_format_args(params)
        
        model_type = params.get('model_type')
        forecast_steps = params.get('forecast_steps')
        column = params.get('columns', None)
        train_ratio = params.get('train_ratio', 0.8)
        order = params.get('order', None)
        seasonal_order = params.get('seasonal_order', None)
        
        # Load processed data
        processed_file = os.path.join(self.work_dir, 'processed_data.parquet')
        metadata_file = os.path.join(self.work_dir, 'metadata.json')
        
        if not os.path.exists(processed_file):
            return 'Error: No processed data found. Please run time_series_loader first.'
        
        df = pd.read_parquet(processed_file)
        
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
        
        value_columns = metadata.get('value_columns', df.select_dtypes(include=['number']).columns.tolist())
        
        if column is None:
            column = value_columns[0] if value_columns else df.columns[0]
        
        # Get frequency info
        freq = metadata.get('freq', None)
        if freq is None:
            freq = pd.infer_freq(df.index)
            if freq is None:
                freq = 'D'  # default to daily
        
        # Prepare data
        series = df[column].dropna()
        
        # Split train/test
        train_size = int(len(series) * train_ratio)
        train = series.iloc[:train_size]
        test = series.iloc[train_size:]
        
        result_text = f"**Time Series Forecasting**\n\n"
        result_text += f"**Column:** {column}\n"
        result_text += f"**Model Type:** {model_type}\n"
        result_text += f"**Total Data Points:** {len(series)}\n"
        result_text += f"**Training Size:** {len(train)} ({train_ratio*100:.0f}%)\n"
        result_text += f"**Test Size:** {len(test)}\n"
        result_text += f"**Forecast Steps:** {forecast_steps}\n"
        result_text += f"**Frequency:** {freq}\n\n"
        
        # Auto model selection
        if model_type == 'auto':
            # Simple heuristic for model selection
            if len(series) < 50:
                model_type = 'ets'
            elif len(series) > 200 and 'M' in freq or 'Q' in freq or 'W' in freq:
                model_type = 'sarima'
            else:
                model_type = 'arima'
            
            result_text += f"*Auto-selected model:* **{model_type.upper()}**\n\n"
        
        # Build model and forecast
        try:
            if model_type == 'arima':
                forecast_result = self._fit_arima(train, test, forecast_steps, order, freq)
            elif model_type == 'sarima':
                forecast_result = self._fit_sarima(train, test, forecast_steps, seasonal_order, freq)
            elif model_type == 'ets':
                forecast_result = self._fit_ets(train, test, forecast_steps, freq)
            elif model_type == 'prophet':
                forecast_result = self._fit_prophet(df, column, forecast_steps, train_ratio)
            else:
                return f'Unknown model type: {model_type}'
            
            result_text += forecast_result['result_text']
            
            # Save forecast results
            forecast_file = os.path.join(self.work_dir, 'forecast_results.parquet')
            forecast_result['forecast_df'].to_parquet(forecast_file)
            result_text += f"\n\nForecast results saved to: {forecast_file}"
            
            # Save plot
            if 'plot_file' in forecast_result:
                result_text += f"\nForecast plot: ![Forecast Plot]({forecast_result['plot_file']})"
            
            return result_text
            
        except Exception as e:
            import traceback
            return f"Error building model: {str(e)}\n\n{traceback.format_exc()}"
    
    def _fit_arima(self, train: pd.Series, test: pd.Series, forecast_steps: int, order: Optional[tuple], freq: str) -> dict:
        """Fit ARIMA model"""
        from statsmodels.tsa.arima.model import ARIMA
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg')
        
        # Auto-select order if not provided
        if order is None:
            # Use AIC to find best order
            best_aic = float('inf')
            best_order = (1, 1, 1)
            
            for p in range(3):
                for d in range(2):
                    for q in range(3):
                        try:
                            model = ARIMA(train, order=(p, d, q))
                            fitted = model.fit()
                            if fitted.aic < best_aic:
                                best_aic = fitted.aic
                                best_order = (p, d, q)
                        except:
                            continue
            
            order = best_order
        
        result_text = f"### ARIMA Model\n\n"
        result_text += f"**Selected Order:** {order}\n\n"
        
        # Fit model
        model = ARIMA(train, order=order)
        fitted = model.fit()
        
        result_text += f"**Model Summary:**\n"
        result_text += f"- AIC: {fitted.aic:.2f}\n"
        result_text += f"- BIC: {fitted.bic:.2f}\n"
        result_text += f"- HQIC: {fitted.hqic:.2f}\n\n"
        
        # Forecast
        forecast = fitted.forecast(steps=forecast_steps)
        
        # Create forecast dataframe
        forecast_index = pd.date_range(start=train.index[-1], periods=forecast_steps+1, freq=freq)[1:]
        forecast_df = pd.DataFrame({'forecast': forecast}, index=forecast_index)
        
        # Calculate metrics if test data available
        if len(test) > 0:
            # Predict on test set
            test_pred = fitted.forecast(steps=len(test))
            
            mse = np.mean((test - test_pred) ** 2)
            rmse = np.sqrt(mse)
            mae = np.mean(np.abs(test - test_pred))
            mape = np.mean(np.abs((test - test_pred) / test)) * 100
            
            result_text += f"**Evaluation Metrics (on test set):**\n"
            result_text += f"- RMSE: {rmse:.4f}\n"
            result_text += f"- MAE: {mae:.4f}\n"
            result_text += f"- MAPE: {mape:.2f}%\n\n"
        
        # Create plot
        timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
        fig, ax = plt.subplots(figsize=(12, 6))
        
        ax.plot(train.index, train.values, label='Training', linewidth=1)
        if len(test) > 0:
            ax.plot(test.index, test.values, label='Test', linewidth=1)
        ax.plot(forecast_index, forecast, label='Forecast', linewidth=2, linestyle='--')
        
        ax.set_xlabel('Date')
        ax.set_ylabel('Value')
        ax.set_title(f'ARIMA{order} Forecast')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plot_file = os.path.join(self.work_dir, f'forecast_arima_{timestamp}.png')
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plt.close()
        
        return {
            'result_text': result_text,
            'forecast_df': forecast_df,
            'plot_file': plot_file
        }
    
    def _fit_sarima(self, train: pd.Series, test: pd.Series, forecast_steps: int, seasonal_order: Optional[tuple], freq: str) -> dict:
        """Fit SARIMA model"""
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg')
        
        # Infer seasonal period from frequency
        freq_to_seasonal = {
            'H': 24, 'D': 7, 'W': 52, 'M': 12, 'Q': 4, 'A': 1
        }
        s = freq_to_seasonal.get(freq, 12)
        
        # Auto-select seasonal order if not provided
        if seasonal_order is None:
            seasonal_order = (1, 1, 1, s)
        
        result_text = f"### SARIMA Model\n\n"
        result_text += f"**Seasonal Period:** {s}\n"
        result_text += f"**Selected Seasonal Order:** {seasonal_order}\n\n"
        
        # Fit model
        model = SARIMAX(train, order=(1, 1, 1), seasonal_order=seasonal_order, enforce_stationarity=False, enforce_invertibility=False)
        fitted = model.fit(disp=False)
        
        result_text += f"**Model Summary:**\n"
        result_text += f"- AIC: {fitted.aic:.2f}\n"
        result_text += f"- BIC: {fitted.bic:.2f}\n\n"
        
        # Forecast
        forecast = fitted.forecast(steps=forecast_steps)
        
        # Create forecast dataframe
        forecast_index = pd.date_range(start=train.index[-1], periods=forecast_steps+1, freq=freq)[1:]
        forecast_df = pd.DataFrame({'forecast': forecast}, index=forecast_index)
        
        # Calculate metrics if test data available
        if len(test) > 0:
            test_pred = fitted.forecast(steps=len(test))
            
            mse = np.mean((test - test_pred) ** 2)
            rmse = np.sqrt(mse)
            mae = np.mean(np.abs(test - test_pred))
            mape = np.mean(np.abs((test - test_pred) / test)) * 100
            
            result_text += f"**Evaluation Metrics (on test set):**\n"
            result_text += f"- RMSE: {rmse:.4f}\n"
            result_text += f"- MAE: {mae:.4f}\n"
            result_text += f"- MAPE: {mape:.2f}%\n\n"
        
        # Create plot
        timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
        fig, ax = plt.subplots(figsize=(12, 6))
        
        ax.plot(train.index, train.values, label='Training', linewidth=1)
        if len(test) > 0:
            ax.plot(test.index, test.values, label='Test', linewidth=1)
        ax.plot(forecast_index, forecast, label='Forecast', linewidth=2, linestyle='--')
        
        ax.set_xlabel('Date')
        ax.set_ylabel('Value')
        ax.set_title(f'SARIMA{seasonal_order} Forecast')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plot_file = os.path.join(self.work_dir, f'forecast_sarima_{timestamp}.png')
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plt.close()
        
        return {
            'result_text': result_text,
            'forecast_df': forecast_df,
            'plot_file': plot_file
        }
    
    def _fit_ets(self, train: pd.Series, test: pd.Series, forecast_steps: int, freq: str) -> dict:
        """Fit Exponential Smoothing model"""
        from statsmodels.tsa.exponential_smoothing.ets import ETSModel
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg')
        
        result_text = f"### Exponential Smoothing (ETS) Model\n\n"
        
        # Fit model with automatic trend/seasonal selection
        try:
            model = ETSModel(train, trend='add', seasonal='add', seasonal_periods=12)
            fitted = model.fit(disp=False)
        except:
            # Try simpler model
            model = ETSModel(train, trend='add', seasonal=None)
            fitted = model.fit(disp=False)
        
        result_text += f"**Model Summary:**\n"
        result_text += f"- AIC: {fitted.aic:.2f}\n"
        result_text += f"- BIC: {fitted.bic:.2f}\n\n"
        
        # Forecast
        forecast = fitted.forecast(steps=forecast_steps)
        
        # Create forecast dataframe
        forecast_index = pd.date_range(start=train.index[-1], periods=forecast_steps+1, freq=freq)[1:]
        forecast_df = pd.DataFrame({'forecast': forecast}, index=forecast_index)
        
        # Calculate metrics if test data available
        if len(test) > 0:
            test_pred = fitted.forecast(steps=len(test))
            
            mse = np.mean((test - test_pred) ** 2)
            rmse = np.sqrt(mse)
            mae = np.mean(np.abs(test - test_pred))
            mape = np.mean(np.abs((test - test_pred) / test)) * 100
            
            result_text += f"**Evaluation Metrics (on test set):**\n"
            result_text += f"- RMSE: {rmse:.4f}\n"
            result_text += f"- MAE: {mae:.4f}\n"
            result_text += f"- MAPE: {mape:.2f}%\n\n"
        
        # Create plot
        timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
        fig, ax = plt.subplots(figsize=(12, 6))
        
        ax.plot(train.index, train.values, label='Training', linewidth=1)
        if len(test) > 0:
            ax.plot(test.index, test.values, label='Test', linewidth=1)
        ax.plot(forecast_index, forecast, label='Forecast', linewidth=2, linestyle='--')
        
        ax.set_xlabel('Date')
        ax.set_ylabel('Value')
        ax.set_title('ETS Forecast')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plot_file = os.path.join(self.work_dir, f'forecast_ets_{timestamp}.png')
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plt.close()
        
        return {
            'result_text': result_text,
            'forecast_df': forecast_df,
            'plot_file': plot_file
        }
    
    def _fit_prophet(self, df: pd.DataFrame, column: str, forecast_steps: int, train_ratio: float) -> dict:
        """Fit Prophet model"""
        try:
            from prophet import Prophet
        except ImportError:
            return {
                'result_text': "Prophet is not installed. Install it with: `pip install prophet`",
                'forecast_df': pd.DataFrame(),
            }
        
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg')
        
        result_text = f"### Prophet Model\n\n"
        
        # Prepare data for Prophet
        prophet_df = pd.DataFrame({
            'ds': df.index,
            'y': df[column].values
        })
        
        # Split train/test
        train_size = int(len(prophet_df) * train_ratio)
        train = prophet_df.iloc[:train_size]
        test = prophet_df.iloc[train_size:]
        
        # Fit model
        model = Prophet(daily_seasonality=True, yearly_seasonality=True)
        model.fit(train)
        
        # Create future dataframe
        future = model.make_future_dataframe(periods=forecast_steps, freq=df.index.freq or 'D')
        forecast = model.predict(future)
        
        result_text += "**Prophet Model Components:**\n"
        result_text += "- Trend: Included\n"
        result_text += "- Yearly Seasonality: Included\n"
        result_text += "- Weekly Seasonality: Included\n\n"
        
        # Calculate metrics if test data available
        if len(test) > 0:
            test_pred = forecast.iloc[train_size:train_size+len(test)]
            
            mse = np.mean((test['y'] - test_pred['yhat']) ** 2)
            rmse = np.sqrt(mse)
            mae = np.mean(np.abs(test['y'] - test_pred['yhat']))
            mape = np.mean(np.abs((test['y'] - test_pred['yhat']) / test['y'])) * 100
            
            result_text += f"**Evaluation Metrics (on test set):**\n"
            result_text += f"- RMSE: {rmse:.4f}\n"
            result_text += f"- MAE: {mae:.4f}\n"
            result_text += f"- MAPE: {mape:.2f}%\n\n"
        
        # Create forecast dataframe
        forecast_df = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(forecast_steps)
        forecast_df = forecast_df.set_index('ds')
        
        # Create plot
        timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
        fig = model.plot(forecast)
        plt.title('Prophet Forecast')
        plt.xlabel('Date')
        plt.ylabel('Value')
        plt.grid(True, alpha=0.3)
        
        plot_file = os.path.join(self.work_dir, f'forecast_prophet_{timestamp}.png')
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plt.close()
        
        return {
            'result_text': result_text,
            'forecast_df': forecast_df,
            'plot_file': plot_file
        }
