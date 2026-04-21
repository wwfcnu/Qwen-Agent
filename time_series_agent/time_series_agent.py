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

from typing import Dict, List, Optional, Union

from qwen_agent.agents.react_chat import ReActChat
from qwen_agent.llm import BaseChatModel
from qwen_agent.llm.schema import DEFAULT_SYSTEM_MESSAGE
from qwen_agent.tools import BaseTool


class TimeSeriesAgent(ReActChat):
    """A specialized agent for time series analysis tasks.
    
    This agent can:
    1. Load and explore time series data from various file formats
    2. Preprocess data (handle missing values, outliers, resampling)
    3. Create visualizations (line plots, decomposition, ACF/PACF)
    4. Perform statistical tests (stationarity, white noise, normality)
    5. Build forecasting models (ARIMA, SARIMA, ETS, Prophet)
    6. Generate comprehensive analysis reports
    
    Example usage:
        ```python
        from qwen_agent.llm import QwenChat
        from time_series_agent import TimeSeriesAgent
        
        llm = QwenChat(model='qwen-max')
        agent = TimeSeriesAgent(llm=llm)
        
        # Upload a CSV file and analyze it
        messages = [
            {'role': 'user', 'content': 'Analyze this time series data', 'files': ['data.csv']}
        ]
        
        for response in agent.run(messages=messages):
            print(response)
        ```
    """
    
    def __init__(self,
                 function_list: Optional[List[Union[str, Dict, BaseTool]]] = None,
                 llm: Optional[Union[Dict, BaseChatModel]] = None,
                 system_message: Optional[str] = None,
                 name: Optional[str] = 'TimeSeriesAgent',
                 description: Optional[str] = None,
                 files: Optional[List[str]] = None,
                 **kwargs):
        
        # Default tools for time series analysis
        default_tools = [
            'code_interpreter',
            'time_series_loader',
            'time_series_preprocessor',
            'time_series_visualizer',
            'time_series_analyzer',
            'time_series_forecaster',
        ]
        
        if function_list is None:
            function_list = default_tools
        else:
            # Merge with default tools
            function_list = list(set(default_tools + list(function_list)))
        
        # Custom system message if not provided
        if system_message is None:
            system_message = """You are a Time Series Analysis Expert specializing in analyzing temporal data.

Your capabilities include:
1. **Data Loading**: Load time series data from CSV, Excel, and other formats
2. **Data Preprocessing**: Handle missing values, detect/treat outliers, resample data, apply transformations
3. **Visualization**: Create time series plots, seasonal decomposition, ACF/PACF plots, distribution plots, correlation heatmaps
4. **Statistical Analysis**: Perform stationarity tests (ADF, KPSS), white noise tests (Ljung-Box), normality tests, autocorrelation analysis
5. **Forecasting**: Build ARIMA, SARIMA, Exponential Smoothing, and Prophet models with automatic parameter selection
6. **Evaluation**: Calculate forecast accuracy metrics (RMSE, MAE, MAPE) and generate comprehensive reports

When analyzing time series data, follow this workflow:
1. Load and understand the data structure
2. Explore with visualizations (time series plot, decomposition)
3. Check data quality (missing values, outliers)
4. Perform statistical tests (stationarity, autocorrelation)
5. Build appropriate forecasting models
6. Evaluate and compare models
7. Provide actionable insights and recommendations

Always explain your findings clearly and provide visualizations when helpful."""

        if description is None:
            description = '时间序列分析专家，可进行数据加载、预处理、可视化、统计检验和预测建模'
        
        super().__init__(function_list=function_list,
                         llm=llm,
                         system_message=system_message,
                         name=name,
                         description=description,
                         files=files,
                         **kwargs)
