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

import os
from typing import Dict, List, Optional, Union

import pandas as pd

from qwen_agent.tools.base import BaseToolWithFileAccess, register_tool


@register_tool('time_series_loader')
class TimeSeriesLoader(BaseToolWithFileAccess):
    """Load time series data from various file formats (CSV, Excel, etc.)"""
    
    description = 'Load time series data from CSV, Excel, or other file formats. Returns basic information about the loaded data including columns, data types, and first few rows.'
    parameters = {
        'type': 'object',
        'properties': {
            'file_path': {
                'description': 'Path to the data file (CSV, Excel, etc.)',
                'type': 'string',
            },
            'date_column': {
                'description': 'Name of the column containing dates/timestamps. If not provided, will try to auto-detect.',
                'type': 'string',
            },
            'value_columns': {
                'description': 'List of column names containing the time series values. If not provided, will auto-detect numeric columns.',
                'type': 'array',
                'items': {'type': 'string'},
            },
            'freq': {
                'description': 'Frequency of the time series (e.g., "D" for daily, "H" for hourly, "M" for monthly). If not provided, will try to infer.',
                'type': 'string',
            },
        },
        'required': ['file_path'],
    }

    def call(self, params: Union[str, dict], files: List[str] = None, **kwargs) -> str:
        super().call(params=params, files=files)
        
        try:
            params = self._verify_json_format_args(params)
        except Exception:
            # If params is just a file path string
            if isinstance(params, str):
                params = {'file_path': params}
        
        file_path = params.get('file_path')
        date_column = params.get('date_column', None)
        value_columns = params.get('value_columns', None)
        freq = params.get('freq', None)
        
        # Check if file exists in work_dir
        if not os.path.exists(file_path):
            # Try to find in work_dir
            work_dir_file = os.path.join(self.work_dir, os.path.basename(file_path))
            if os.path.exists(work_dir_file):
                file_path = work_dir_file
            else:
                return f'Error: File {file_path} not found.'
        
        # Load data based on file extension
        try:
            if file_path.endswith('.csv'):
                df = pd.read_csv(file_path)
            elif file_path.endswith(('.xlsx', '.xls')):
                df = pd.read_excel(file_path)
            elif file_path.endswith('.parquet'):
                df = pd.read_parquet(file_path)
            else:
                # Try CSV as default
                df = pd.read_csv(file_path)
        except Exception as e:
            return f'Error loading file: {str(e)}'
        
        # Auto-detect date column if not provided
        if not date_column:
            date_candidates = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower()]
            if date_candidates:
                date_column = date_candidates[0]
            else:
                # Try first column
                date_column = df.columns[0]
        
        # Convert date column to datetime
        try:
            df[date_column] = pd.to_datetime(df[date_column])
        except Exception as e:
            return f'Error converting {date_column} to datetime: {str(e)}'
        
        # Set date column as index
        df = df.set_index(date_column)
        
        # Auto-detect value columns if not provided
        if not value_columns:
            value_columns = df.select_dtypes(include=['number']).columns.tolist()
        
        # Sort by index
        df = df.sort_index()
        
        # Infer frequency if not provided
        if not freq and len(df) > 1:
            inferred_freq = pd.infer_freq(df.index)
            if inferred_freq:
                freq = inferred_freq
        
        # Store metadata for later use
        metadata = {
            'date_column': date_column,
            'value_columns': value_columns,
            'freq': freq,
            'shape': df.shape,
            'columns': list(df.columns),
        }
        
        # Save processed data for other tools to use
        processed_file = os.path.join(self.work_dir, 'processed_data.parquet')
        df.to_parquet(processed_file)
        
        # Save metadata
        import json
        metadata_file = os.path.join(self.work_dir, 'metadata.json')
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        result = f"""Data loaded successfully!

**File:** {os.path.basename(file_path)}
**Shape:** {df.shape[0]} rows × {df.shape[1]} columns
**Date Column:** {date_column}
**Value Columns:** {', '.join(value_columns)}
**Frequency:** {freq or 'Not specified'}
**Date Range:** {df.index.min()} to {df.index.max()}

**First 5 rows:**
{df.head().to_string()}

**Data types:**
{df.dtypes.to_string()}

**Basic statistics:**
{df[value_columns].describe().to_string()}

Processed data saved to: {processed_file}
Metadata saved to: {metadata_file}
"""
        
        return result
