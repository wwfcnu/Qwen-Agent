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


@register_tool('time_series_preprocessor')
class TimeSeriesPreprocessor(BaseToolWithFileAccess):
    """Preprocess time series data: handle missing values, outliers, resampling, etc."""
    
    description = 'Preprocess time series data including handling missing values, detecting/treating outliers, resampling, and data transformation.'
    parameters = {
        'type': 'object',
        'properties': {
            'operation': {
                'description': 'The preprocessing operation to perform: "missing_values", "outliers", "resample", "transform"',
                'type': 'string',
                'enum': ['missing_values', 'outliers', 'resample', 'transform'],
            },
            'method': {
                'description': 'Specific method for the operation. For missing_values: "fill_forward", "fill_backward", "interpolate", "drop". For outliers: "detect", "remove", "winsorize". For resample: frequency like "D", "H", "W", "M". For transform: "log", "diff", "scale"',
                'type': 'string',
            },
            'columns': {
                'description': 'List of column names to apply the operation. If not provided, applies to all value columns.',
                'type': 'array',
                'items': {'type': 'string'},
            },
            'threshold': {
                'description': 'Threshold for outlier detection (number of standard deviations). Default: 3.0',
                'type': 'number',
            },
        },
        'required': ['operation'],
    }

    def call(self, params: Union[str, dict], files: List[str] = None, **kwargs) -> str:
        super().call(params=params, files=files)
        
        params = self._verify_json_format_args(params)
        
        operation = params.get('operation')
        method = params.get('method', None)
        columns = params.get('columns', None)
        threshold = params.get('threshold', 3.0)
        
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
        
        result_text = f"**Operation:** {operation}\n**Method:** {method or 'default'}\n**Columns:** {', '.join(columns)}\n\n"
        
        if operation == 'missing_values':
            df, result_text = self._handle_missing_values(df, columns, method, result_text)
        elif operation == 'outliers':
            df, result_text = self._handle_outliers(df, columns, method, threshold, result_text)
        elif operation == 'resample':
            df, result_text = self._resample_data(df, method, result_text)
        elif operation == 'transform':
            df, result_text = self._transform_data(df, columns, method, result_text)
        
        # Save processed data
        df.to_parquet(processed_file)
        
        # Update metadata
        metadata['shape'] = df.shape
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        result_text += f"\n**New shape:** {df.shape[0]} rows × {df.shape[1]} columns"
        result_text += f"\n\nProcessed data saved to: {processed_file}"
        
        return result_text
    
    def _handle_missing_values(self, df: pd.DataFrame, columns: List[str], method: Optional[str], result_text: str) -> tuple:
        # Report missing values
        missing_before = df[columns].isnull().sum()
        total_missing = missing_before.sum()
        
        result_text += f"**Missing values before processing:**\n{missing_before.to_string()}\n"
        result_text += f"Total missing: {total_missing}\n\n"
        
        if total_missing == 0:
            result_text += "No missing values found."
            return df, result_text
        
        if method == 'fill_forward' or method == 'ffill':
            df[columns] = df[columns].fillna(method='ffill')
            result_text += "Applied forward fill (ffill)."
        elif method == 'fill_backward' or method == 'bfill':
            df[columns] = df[columns].fillna(method='bfill')
            result_text += "Applied backward fill (bfill)."
        elif method == 'interpolate':
            df[columns] = df[columns].interpolate(method='linear')
            result_text += "Applied linear interpolation."
        elif method == 'drop':
            original_len = len(df)
            df = df.dropna(subset=columns)
            result_text += f"Dropped {original_len - len(df)} rows with missing values."
        else:
            # Default: interpolate
            df[columns] = df[columns].interpolate(method='linear')
            result_text += "Applied linear interpolation (default)."
        
        # Report after
        missing_after = df[columns].isnull().sum()
        result_text += f"\n**Missing values after processing:**\n{missing_after.to_string()}"
        
        return df, result_text
    
    def _handle_outliers(self, df: pd.DataFrame, columns: List[str], method: Optional[str], threshold: float, result_text: str) -> tuple:
        if method == 'detect' or method is None:
            # Just detect and report
            result_text += "**Outlier Detection Results:**\n\n"
            for col in columns:
                mean = df[col].mean()
                std = df[col].std()
                outliers = df[(df[col] < mean - threshold * std) | (df[col] > mean + threshold * std)]
                result_text += f"- {col}: {len(outliers)} outliers detected ({len(outliers)/len(df)*100:.2f}%)\n"
                if len(outliers) > 0:
                    result_text += f"  Range: [{outliers[col].min()}, {outliers[col].max()}]\n"
            result_text += "\nUse method='remove' or method='winsorize' to treat outliers."
            return df, result_text
        
        elif method == 'remove':
            original_len = len(df)
            for col in columns:
                mean = df[col].mean()
                std = df[col].std()
                df = df[(df[col] >= mean - threshold * std) & (df[col] <= mean + threshold * std)]
            result_text += f"Removed {original_len - len(df)} rows containing outliers."
            return df, result_text
        
        elif method == 'winsorize':
            from scipy.stats import mstats
            for col in columns:
                df[col] = mstats.winsorize(df[col], limits=[0.025, 0.025])
            result_text += "Applied winsorization (2.5% on each tail)."
            return df, result_text
        
        return df, result_text
    
    def _resample_data(self, df: pd.DataFrame, freq: Optional[str], result_text: str) -> tuple:
        if not freq:
            return df, result_text + "Error: Frequency not specified. Please provide a frequency (e.g., 'D', 'H', 'W', 'M')."
        
        original_len = len(df)
        df_resampled = df.resample(freq).mean()
        
        result_text += f"**Resampling Results:**\n"
        result_text += f"Original frequency: inferred\n"
        result_text += f"Target frequency: {freq}\n"
        result_text += f"Original length: {original_len}\n"
        result_text += f"New length: {len(df_resampled)}\n"
        
        return df_resampled, result_text
    
    def _transform_data(self, df: pd.DataFrame, columns: List[str], method: Optional[str], result_text: str) -> tuple:
        if method == 'log':
            for col in columns:
                if (df[col] > 0).all():
                    df[col] = np.log(df[col])
                    result_text += f"Applied log transformation to {col}.\n"
                else:
                    result_text += f"Skipped {col} (contains non-positive values).\n"
        
        elif method == 'diff' or method == 'difference':
            for col in columns:
                df[f'{col}_diff'] = df[col].diff()
                result_text += f"Created differenced series for {col}.\n"
        
        elif method == 'scale' or method == 'normalize':
            from sklearn.preprocessing import MinMaxScaler
            scaler = MinMaxScaler()
            df[columns] = scaler.fit_transform(df[columns])
            result_text += f"Applied Min-Max scaling to {', '.join(columns)}.\n"
        
        else:
            result_text += "Available transformations: 'log', 'diff', 'scale'"
        
        return df, result_text
