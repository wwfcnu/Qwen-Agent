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


@register_tool('time_series_visualizer')
class TimeSeriesVisualizer(BaseToolWithFileAccess):
    """Create visualizations for time series data: line plots, decomposition, ACF/PACF, etc."""
    
    description = 'Create various visualizations for time series data including time series plots, seasonal decomposition, ACF/PACF plots, distribution plots, and correlation heatmaps.'
    parameters = {
        'type': 'object',
        'properties': {
            'plot_type': {
                'description': 'Type of plot: "line", "decomposition", "acf", "pacf", "distribution", "heatmap", "boxplot"',
                'type': 'string',
                'enum': ['line', 'decomposition', 'acf', 'pacf', 'distribution', 'heatmap', 'boxplot'],
            },
            'columns': {
                'description': 'List of column names to plot. If not provided, uses all value columns.',
                'type': 'array',
                'items': {'type': 'string'},
            },
            'period': {
                'description': 'Period for seasonal decomposition or ACF/PACF. If not provided, will try to infer from frequency.',
                'type': 'integer',
            },
            'title': {
                'description': 'Title for the plot',
                'type': 'string',
            },
        },
        'required': ['plot_type'],
    }

    def call(self, params: Union[str, dict], files: List[str] = None, **kwargs) -> str:
        super().call(params=params, files=files)
        
        params = self._verify_json_format_args(params)
        
        plot_type = params.get('plot_type')
        columns = params.get('columns', None)
        period = params.get('period', None)
        title = params.get('title', None)
        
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
        
        # Determine period based on frequency
        freq = metadata.get('freq', None)
        if period is None and freq:
            period_map = {
                'H': 24,  # daily seasonality for hourly data
                'D': 7,   # weekly seasonality for daily data
                'W': 52,  # yearly seasonality for weekly data
                'M': 12,  # yearly seasonality for monthly data
                'Q': 4,   # yearly seasonality for quarterly data
            }
            period = period_map.get(freq, 12)
        
        if period is None:
            period = 12  # default
        
        # Create plot
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg')
        
        timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
        
        if plot_type == 'line':
            return self._create_line_plot(df, columns, title, timestamp)
        elif plot_type == 'decomposition':
            return self._create_decomposition(df, columns[0] if columns else value_columns[0], period, title, timestamp)
        elif plot_type in ['acf', 'pacf']:
            return self._create_acf_pacf(df, columns[0] if columns else value_columns[0], plot_type, period, title, timestamp)
        elif plot_type == 'distribution':
            return self._create_distribution(df, columns, title, timestamp)
        elif plot_type == 'heatmap':
            return self._create_heatmap(df, columns, title, timestamp)
        elif plot_type == 'boxplot':
            return self._create_boxplot(df, columns, title, timestamp)
        else:
            return f'Unknown plot type: {plot_type}'
    
    def _create_line_plot(self, df: pd.DataFrame, columns: List[str], title: Optional[str], timestamp: str) -> str:
        fig, ax = plt.subplots(figsize=(12, 6))
        
        for col in columns:
            ax.plot(df.index, df[col], label=col, linewidth=1)
        
        ax.set_xlabel('Date')
        ax.set_ylabel('Value')
        ax.set_title(title or 'Time Series Plot')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plot_file = os.path.join(self.work_dir, f'ts_line_{timestamp}.png')
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plt.close()
        
        return f"Line plot created: ![Time Series Plot]({plot_file})\n\n**Columns plotted:** {', '.join(columns)}"
    
    def _create_decomposition(self, df: pd.DataFrame, column: str, period: int, title: Optional[str], timestamp: str) -> str:
        from statsmodels.tsa.seasonal import seasonal_decompose
        
        # Handle missing values
        series = df[column].dropna()
        
        if len(series) < period * 2:
            return f"Error: Not enough data points ({len(series)}) for decomposition with period {period}. Need at least {period * 2} points."
        
        try:
            result = seasonal_decompose(series, model='additive', period=period)
        except Exception as e:
            # Try multiplicative model
            try:
                # Ensure all values are positive for multiplicative model
                if (series > 0).all():
                    result = seasonal_decompose(series, model='multiplicative', period=period)
                else:
                    return f"Error in decomposition: {str(e)}. Try adjusting the period."
            except Exception as e2:
                return f"Error in decomposition: {str(e2)}. Try adjusting the period."
        
        fig, axes = plt.subplots(4, 1, figsize=(12, 10))
        
        axes[0].plot(result.observed)
        axes[0].set_title(title or f'Seasonal Decomposition - {column}')
        axes[0].set_ylabel('Observed')
        axes[0].grid(True, alpha=0.3)
        
        axes[1].plot(result.trend)
        axes[1].set_ylabel('Trend')
        axes[1].grid(True, alpha=0.3)
        
        axes[2].plot(result.seasonal)
        axes[2].set_ylabel('Seasonal')
        axes[2].grid(True, alpha=0.3)
        
        axes[3].plot(result.resid)
        axes[3].set_ylabel('Residual')
        axes[3].set_xlabel('Date')
        axes[3].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        plot_file = os.path.join(self.work_dir, f'ts_decomp_{timestamp}.png')
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plt.close()
        
        return f"Seasonal decomposition created: ![Decomposition Plot]({plot_file})\n\n**Column:** {column}\n**Period:** {period}"
    
    def _create_acf_pacf(self, df: pd.DataFrame, column: str, plot_type: str, period: int, title: Optional[str], timestamp: str) -> str:
        from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
        
        series = df[column].dropna()
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        if plot_type == 'acf':
            plot_acf(series, lags=min(40, len(series) // 2), ax=ax, title=title or f'ACF - {column}')
        else:
            plot_pacf(series, lags=min(40, len(series) // 2), ax=ax, title=title or f'PACF - {column}', method='ywm')
        
        plt.xlabel('Lag')
        plt.tight_layout()
        
        plot_file = os.path.join(self.work_dir, f'ts_{plot_type}_{timestamp}.png')
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plt.close()
        
        plot_name = 'Autocorrelation' if plot_type == 'acf' else 'Partial Autocorrelation'
        return f"{plot_name} plot created: ![{plot_name} Plot]({plot_file})\n\n**Column:** {column}\n**Max lag:** {min(40, len(series) // 2)}"
    
    def _create_distribution(self, df: pd.DataFrame, columns: List[str], title: Optional[str], timestamp: str) -> str:
        fig, axes = plt.subplots(1, len(columns), figsize=(5 * len(columns), 5))
        
        if len(columns) == 1:
            axes = [axes]
        
        for idx, col in enumerate(columns):
            axes[idx].hist(df[col].dropna(), bins=30, edgecolor='black', alpha=0.7)
            axes[idx].set_xlabel('Value')
            axes[idx].set_ylabel('Frequency')
            axes[idx].set_title(col)
            axes[idx].grid(True, alpha=0.3)
        
        plt.suptitle(title or 'Distribution Plots')
        plt.tight_layout()
        
        plot_file = os.path.join(self.work_dir, f'ts_dist_{timestamp}.png')
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plt.close()
        
        return f"Distribution plots created: ![Distribution Plot]({plot_file})\n\n**Columns:** {', '.join(columns)}"
    
    def _create_heatmap(self, df: pd.DataFrame, columns: List[str], title: Optional[str], timestamp: str) -> str:
        import seaborn as sns
        
        corr_matrix = df[columns].corr()
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f', ax=ax)
        plt.title(title or 'Correlation Heatmap')
        plt.tight_layout()
        
        plot_file = os.path.join(self.work_dir, f'ts_corr_{timestamp}.png')
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plt.close()
        
        return f"Correlation heatmap created: ![Correlation Heatmap]({plot_file})\n\n**Columns:** {', '.join(columns)}"
    
    def _create_boxplot(self, df: pd.DataFrame, columns: List[str], title: Optional[str], timestamp: str) -> str:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        df.boxplot(column=columns, ax=ax)
        ax.set_title(title or 'Box Plot')
        ax.set_ylabel('Value')
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        plot_file = os.path.join(self.work_dir, f'ts_box_{timestamp}.png')
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        plt.close()
        
        return f"Box plot created: ![Box Plot]({plot_file})\n\n**Columns:** {', '.join(columns)}"
