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


@register_tool('time_series_analyzer')
class TimeSeriesAnalyzer(BaseToolWithFileAccess):
    """Perform statistical analysis on time series data: stationarity tests, white noise tests, etc."""
    
    description = 'Perform statistical analysis on time series data including stationarity tests (ADF, KPSS), white noise tests (Ljung-Box), and other diagnostic tests.'
    parameters = {
        'type': 'object',
        'properties': {
            'test_type': {
                'description': 'Type of statistical test: "stationarity", "white_noise", "normality", "autocorrelation"',
                'type': 'string',
                'enum': ['stationarity', 'white_noise', 'normality', 'autocorrelation'],
            },
            'columns': {
                'description': 'List of column names to test. If not provided, uses all value columns.',
                'type': 'array',
                'items': {'type': 'string'},
            },
            'significance_level': {
                'description': 'Significance level for hypothesis tests. Default: 0.05',
                'type': 'number',
            },
            'max_lag': {
                'description': 'Maximum lag for autocorrelation tests. If not provided, will use default based on data size.',
                'type': 'integer',
            },
        },
        'required': ['test_type'],
    }

    def call(self, params: Union[str, dict], files: List[str] = None, **kwargs) -> str:
        super().call(params=params, files=files)
        
        params = self._verify_json_format_args(params)
        
        test_type = params.get('test_type')
        columns = params.get('columns', None)
        significance_level = params.get('significance_level', 0.05)
        max_lag = params.get('max_lag', None)
        
        # Load processed data
        processed_file = os.path.join(self.work_dir, 'processed_data.parquet')
        metadata_file = os.path.join(self.work_dir, 'metadata.json')
        
        if not os.path.exists(processed_file):
            return 'Error: No processed data found. Please run time_series_loader first.'
        
        df = pd.read_parquet(processed_file)
        
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
        
        value_columns = metadata.get('value_columns', df.select_dtypes(include=['number']).columns.tolist())
        
        if columns is None:
            columns = value_columns
        
        if test_type == 'stationarity':
            return self._test_stationarity(df, columns, significance_level)
        elif test_type == 'white_noise':
            return self._test_white_noise(df, columns, significance_level, max_lag)
        elif test_type == 'normality':
            return self._test_normality(df, columns, significance_level)
        elif test_type == 'autocorrelation':
            return self._test_autocorrelation(df, columns, max_lag)
        else:
            return f'Unknown test type: {test_type}'
    
    def _test_stationarity(self, df: pd.DataFrame, columns: List[str], alpha: float) -> str:
        """Perform Augmented Dickey-Fuller test for stationarity"""
        from statsmodels.tsa.stattools import adfuller, kpss
        
        result_text = f"**Stationarity Tests**\n\nSignificance level: {alpha}\n\n"
        result_text += "### Augmented Dickey-Fuller (ADF) Test\n"
        result_text += "*Null Hypothesis (H0): The time series has a unit root (non-stationary)*\n"
        result_text += "*Alternative Hypothesis (H1): The time series is stationary*\n\n"
        
        for col in columns:
            series = df[col].dropna()
            
            try:
                adf_result = adfuller(series, autolag='AIC')
                
                result_text += f"**{col}:**\n"
                result_text += f"- ADF Statistic: {adf_result[0]:.4f}\n"
                result_text += f"- p-value: {adf_result[1]:.4f}\n"
                result_text += f"- Critical Values:\n"
                for key, value in adf_result[4].items():
                    result_text += f"  - {key}: {value:.4f}\n"
                
                if adf_result[1] < alpha:
                    result_text += f"\n✓ **Conclusion:** Reject H0 at {alpha*100}% level. The series appears to be **stationary**.\n\n"
                else:
                    result_text += f"\n✗ **Conclusion:** Fail to reject H0 at {alpha*100}% level. The series appears to be **non-stationary**.\n\n"
                
            except Exception as e:
                result_text += f"**{col}:** Error - {str(e)}\n\n"
        
        # Add KPSS test for comparison
        result_text += "\n### KPSS Test\n"
        result_text += "*Null Hypothesis (H0): The time series is stationary*\n"
        result_text += "*Alternative Hypothesis (H1): The time series has a unit root (non-stationary)*\n\n"
        
        for col in columns:
            series = df[col].dropna()
            
            try:
                kpss_result = kpss(series, regression='c', nlags='auto')
                
                result_text += f"**{col}:**\n"
                result_text += f"- KPSS Statistic: {kpss_result[0]:.4f}\n"
                result_text += f"- p-value: {kpss_result[1]:.4f}\n"
                
                if kpss_result[1] < alpha:
                    result_text += f"\n✗ **Conclusion:** Reject H0 at {alpha*100}% level. The series appears to be **non-stationary**.\n\n"
                else:
                    result_text += f"\n✓ **Conclusion:** Fail to reject H0 at {alpha*100}% level. The series appears to be **stationary**.\n\n"
                
            except Exception as e:
                result_text += f"**{col}:** Error - {str(e)}\n\n"
        
        return result_text
    
    def _test_white_noise(self, df: pd.DataFrame, columns: List[str], alpha: float, max_lag: Optional[int]) -> str:
        """Perform Ljung-Box test for white noise"""
        from statsmodels.stats.diagnostic import acorr_ljungbox
        
        result_text = f"**White Noise Test (Ljung-Box)**\n\nSignificance level: {alpha}\n"
        result_text += "*Null Hypothesis (H0): The data are independently distributed (white noise)*\n"
        result_text += "*Alternative Hypothesis (H1): The data are not independently distributed (serial correlation)*\n\n"
        
        for col in columns:
            series = df[col].dropna()
            
            if max_lag is None:
                lag = min(20, len(series) // 5)
            else:
                lag = max_lag
            
            try:
                lb_test = acorr_ljungbox(series, lags=[lag], return_df=True)
                
                result_text += f"**{col}:**\n"
                result_text += f"- Ljung-Box Statistic: {lb_test['lb_stat'].values[0]:.4f}\n"
                result_text += f"- p-value: {lb_test['lb_pvalue'].values[0]:.4f}\n"
                result_text += f"- Lag: {lag}\n"
                
                if lb_test['lb_pvalue'].values[0] < alpha:
                    result_text += f"\n✗ **Conclusion:** Reject H0 at {alpha*100}% level. The series shows **significant autocorrelation** (not white noise).\n\n"
                else:
                    result_text += f"\n✓ **Conclusion:** Fail to reject H0 at {alpha*100}% level. The series appears to be **white noise**.\n\n"
                
            except Exception as e:
                result_text += f"**{col}:** Error - {str(e)}\n\n"
        
        return result_text
    
    def _test_normality(self, df: pd.DataFrame, columns: List[str], alpha: float) -> str:
        """Test for normality of the distribution"""
        from scipy import stats
        
        result_text = f"**Normality Tests**\n\nSignificance level: {alpha}\n\n"
        
        for col in columns:
            series = df[col].dropna()
            
            result_text += f"**{col}:**\n"
            
            # Descriptive statistics
            result_text += f"- Mean: {series.mean():.4f}\n"
            result_text += f"- Std Dev: {series.std():.4f}\n"
            result_text += f"- Skewness: {stats.skew(series):.4f}\n"
            result_text += f"- Kurtosis: {stats.kurtosis(series):.4f}\n\n"
            
            # Shapiro-Wilk test (for smaller samples)
            if len(series) <= 5000:
                try:
                    sw_stat, sw_pvalue = stats.shapiro(series)
                    result_text += f"**Shapiro-Wilk Test:**\n"
                    result_text += f"- Statistic: {sw_stat:.4f}\n"
                    result_text += f"- p-value: {sw_pvalue:.4f}\n"
                    
                    if sw_pvalue < alpha:
                        result_text += f"  → Reject H0: Data is **not normally distributed**\n"
                    else:
                        result_text += f"  → Fail to reject H0: Data appears **normally distributed**\n"
                    result_text += "\n"
                except Exception as e:
                    result_text += f"Shapiro-Wilk Test Error: {str(e)}\n\n"
            
            # Jarque-Bera test
            try:
                jb_stat, jb_pvalue = stats.jarque_bera(series)
                result_text += f"**Jarque-Bera Test:**\n"
                result_text += f"- Statistic: {jb_stat:.4f}\n"
                result_text += f"- p-value: {jb_pvalue:.4f}\n"
                
                if jb_pvalue < alpha:
                    result_text += f"  → Reject H0: Data is **not normally distributed**\n"
                else:
                    result_text += f"  → Fail to reject H0: Data appears **normally distributed**\n"
                result_text += "\n"
            except Exception as e:
                result_text += f"Jarque-Bera Test Error: {str(e)}\n\n"
        
        return result_text
    
    def _test_autocorrelation(self, df: pd.DataFrame, columns: List[str], max_lag: Optional[int]) -> str:
        """Analyze autocorrelation structure"""
        from statsmodels.tsa.stattools import acf, pacf
        
        result_text = "**Autocorrelation Analysis**\n\n"
        
        for col in columns:
            series = df[col].dropna()
            
            if max_lag is None:
                lag = min(40, len(series) // 5)
            else:
                lag = max_lag
            
            result_text += f"**{col}:**\n"
            result_text += f"Data points: {len(series)}, Max lag: {lag}\n\n"
            
            # Calculate ACF and PACF
            acf_values = acf(series, nlags=lag, fft=True)
            pacf_values = pacf(series, nlags=lag, method='ywm')
            
            # Find significant lags (95% confidence interval)
            ci = 1.96 / np.sqrt(len(series))
            
            result_text += "**ACF - Significant lags (|ACF| > {:.4f}):**\n".format(ci)
            sig_acf_lags = [(i, v) for i, v in enumerate(acf_values[1:], 1) if abs(v) > ci]
            if sig_acf_lags:
                for lag_idx, acf_val in sig_acf_lags[:10]:  # Show top 10
                    result_text += f"  Lag {lag_idx}: {acf_val:.4f}\n"
            else:
                result_text += "  None\n"
            
            result_text += "\n**PACF - Significant lags (|PACF| > {:.4f}):**\n".format(ci)
            sig_pacf_lags = [(i, v) for i, v in enumerate(pacf_values[1:], 1) if abs(v) > ci]
            if sig_pacf_lags:
                for lag_idx, pacf_val in sig_pacf_lags[:10]:  # Show top 10
                    result_text += f"  Lag {lag_idx}: {pacf_val:.4f}\n"
            else:
                result_text += "  None\n"
            
            # ARIMA order suggestions
            result_text += "\n**Model Order Suggestions:**\n"
            
            # AR order from PACF cutoff
            ar_order = 0
            for i, v in enumerate(pacf_values[1:], 1):
                if abs(v) > ci:
                    ar_order = i
                else:
                    break
            
            # MA order from ACF cutoff
            ma_order = 0
            for i, v in enumerate(acf_values[1:], 1):
                if abs(v) > ci:
                    ma_order = i
                else:
                    break
            
            result_text += f"- Suggested AR order (p): {ar_order}\n"
            result_text += f"- Suggested MA order (q): {ma_order}\n\n"
        
        return result_text
