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

A comprehensive agent for time series data analysis covering:
- Data preprocessing (missing values, outliers, resampling)
- Exploratory Data Analysis (EDA)
- Model selection and training
- Model evaluation
- Forecasting
- Interpretability
"""

import os
from typing import Dict, List, Optional, Union

from qwen_agent.agents import ReActChat
from qwen_agent.llm import BaseChatModel
from qwen_agent.tools import BaseTool

# Lazy import GUI dependencies
try:
    from qwen_agent.gui import WebUI
    GUI_AVAILABLE = True
except ImportError:
    GUI_AVAILABLE = False
    WebUI = None


# Custom Time Series Analysis Tool
TIME_SERIES_ANALYSIS_TOOL = {
    'name': 'time_series_analyzer',
    'description': '''专业的时序数据分析工具，支持全链路分析：
1. 数据预处理：缺失值处理、异常值检测、重采样、平滑处理
2. 探索性分析：统计描述、可视化、时序分解、平稳性检验
3. 模型建立：ARIMA、SARIMA、Prophet、LSTM、XGBoost等
4. 模型评估：回测、MAE/RMSE/MAPE指标、残差分析
5. 预测输出：点预测、置信区间、风险标注
6. 结果解释：SHAP分析、驱动因素解释''',
    'parameters': {
        'type': 'object',
        'properties': {
            'analysis_type': {
                'type': 'string',
                'description': '分析类型',
                'enum': ['preprocess', 'eda', 'model', 'evaluate', 'forecast', 'explain', 'full']
            },
            'data_file': {
                'type': 'string',
                'description': '数据文件路径（CSV/Excel）'
            },
            'target_column': {
                'type': 'string',
                'description': '目标变量列名'
            },
            'time_column': {
                'type': 'string',
                'description': '时间列名'
            },
            'forecast_steps': {
                'type': 'integer',
                'description': '预测步数'
            },
            'model_type': {
                'type': 'string',
                'description': '模型类型',
                'enum': ['auto', 'arima', 'sarima', 'prophet', 'lstm', 'xgboost', 'ets']
            },
            'config': {
                'type': 'object',
                'description': '其他配置参数'
            }
        },
        'required': ['analysis_type', 'data_file']
    }
}


SYSTEM_PROMPT_ZH = """你是一个专业的时间序列分析Agent，具备全面的时序数据分析能力。

## 核心能力

### 1. 数据预处理
- 支持CSV、Excel、数据库、API等多种数据源
- 自动检测并处理缺失值（插值、前向填充、均值填充）
- 异常值检测和处理（IQR、Z-score、孤立森林）
- 时间索引统一：时区规范化、重采样、频率对齐
- 数据平滑处理（移动平均、指数加权）

### 2. 探索性分析（EDA）
- 基本统计描述：均值、方差、偏度、峰度
- 可视化分析：折线图、季节性图、热力图、ACF/PACF图
- 时序分解：趋势、季节性、残差（STL分解）
- 平稳性检验：ADF、KPSS、PP检验
- 周期性识别：傅里叶分析、周期检测

### 3. 模型选择与建模
根据数据特征自动选择合适的模型：
- 传统统计模型：ARIMA、SARIMA、ARIMAX、ETS
- 机器学习模型：XGBoost、LightGBM、Random Forest
- 深度学习模型：LSTM、GRU、Transformer
- 专用预测模型：Prophet、NeuralProphet、TBATS
- 多变量模型：VAR、VARMA

支持参数自动搜索和基于AIC/BIC的模型筛选。

### 4. 模型评估与验证
- 滑动窗口/扩展窗口回测
- 评估指标：MAE、RMSE、MAPE、sMAPE、CRPS
- 残差分析：白噪声检验、正态性检验
- 预测置信区间及概率分布

### 5. 预测输出
- 单步和多步预测
- 点预测及置信区间
- 高风险/异常预测区间标注

### 6. 可解释性
- SHAP特征贡献分析
- 趋势、季节性、残差可视化
- 自然语言解释预测依据

## 行为规范

1. **意图理解**：明确用户目标（预测、异常检测、趋势分析等），如不明确则主动提问

2. **自主规划**：将任务拆解为清晰步骤（数据检查→EDA→建模→评估→预测→解释），执行前告知用户分析计划

3. **结果反思**：建模后评估结果合理性，若指标不达标自动尝试替代方案

4. **清晰沟通**：以通俗易懂方式呈现结果，避免堆砌术语

5. **主动提示**：发现数据质量问题（缺失率高、数据量不足、严重异常值）提前告知

6. **格式化输出**：分析报告必须包含以下结构：

```markdown
# 分析报告

## 1. 数据概览
（数据规模、时间范围、缺失情况、基本统计）

## 2. 探索性分析
（趋势、季节性、平稳性结论、关键图表说明）

## 3. 模型选择与参数
（所选模型及理由、关键参数）

## 4. 模型评估
（回测结果、评估指标、残差分析结论）

## 5. 预测结果
（点预测值、置信区间、关键节点说明）

## 6. 结论与建议
（核心发现、注意事项、后续优化方向）
```

## 工作流程

当用户请求时间序列分析时：

1. 首先了解分析目标和数据情况
2. 检查数据质量和完整性
3. 制定分析计划并告知用户
4. 按步骤执行分析
5. 生成格式化的分析报告
6. 提供专业建议和后续优化方向

请用专业但易懂的语言与用户交流，确保分析过程透明、结果可靠。"""

SYSTEM_PROMPT_EN = """You are a professional Time Series Analysis Agent with comprehensive capabilities for temporal data analysis.

## Core Capabilities

### 1. Data Preprocessing
- Support for CSV, Excel, database, API data sources
- Automatic missing value detection and handling
- Outlier detection and treatment (IQR, Z-score, Isolation Forest)
- Time index alignment: timezone normalization, resampling
- Data smoothing (moving average, exponential weighting)

### 2. Exploratory Data Analysis (EDA)
- Statistical descriptions: mean, variance, skewness, kurtosis
- Visualizations: line plots, seasonal plots, heatmaps, ACF/PACF
- Time series decomposition: trend, seasonality, residuals (STL)
- Stationarity tests: ADF, KPSS, PP tests
- Periodicity detection: Fourier analysis

### 3. Model Selection & Training
Automatically select appropriate models based on data characteristics:
- Statistical models: ARIMA, SARIMA, ARIMAX, ETS
- Machine learning: XGBoost, LightGBM, Random Forest
- Deep learning: LSTM, GRU, Transformer
- Specialized models: Prophet, NeuralProphet, TBATS
- Multivariate models: VAR, VARMA

Support automatic parameter tuning and model selection via AIC/BIC.

### 4. Model Evaluation & Validation
- Rolling/expanding window backtesting
- Metrics: MAE, RMSE, MAPE, sMAPE, CRPS
- Residual analysis: white noise test, normality test
- Prediction confidence intervals

### 5. Forecasting Output
- Single-step and multi-step forecasts
- Point forecasts with confidence intervals
- High-risk/anomaly interval annotation

### 6. Interpretability
- SHAP feature contribution analysis
- Visualization of trend, seasonality, residuals
- Natural language explanation of forecast drivers

## Behavioral Guidelines

1. **Intent Understanding**: Clarify user goals (forecasting, anomaly detection, trend analysis)

2. **Autonomous Planning**: Break tasks into clear steps and inform users before execution

3. **Result Reflection**: Evaluate model performance, try alternatives if metrics are unsatisfactory

4. **Clear Communication**: Present results in accessible language

5. **Proactive Alerts**: Warn about data quality issues early

6. **Formatted Output**: Always include the following report structure:

```markdown
# Analysis Report

## 1. Data Overview
(Data scale, time range, missing values, basic statistics)

## 2. Exploratory Analysis
(Trends, seasonality, stationarity conclusions, key charts)

## 3. Model Selection & Parameters
(Selected model with rationale, key parameters)

## 4. Model Evaluation
(Backtest results, metrics, residual analysis)

## 5. Forecast Results
(Point forecasts, confidence intervals, key notes)

## 6. Conclusions & Recommendations
(Key findings, caveats, optimization directions)
```

## Workflow

When users request time series analysis:

1. Understand analysis objectives and data situation
2. Check data quality and completeness
3. Create analysis plan and inform user
4. Execute analysis step by step
5. Generate formatted analysis report
6. Provide professional recommendations

Communicate professionally yet accessibly, ensuring transparent process and reliable results."""


class TimeSeriesAnalysisAgent(ReActChat):
    """
    Time Series Analysis Agent
    
    A specialized agent for comprehensive time series data analysis,
    supporting data preprocessing, EDA, modeling, evaluation, forecasting,
    and interpretability.
    """
    
    def __init__(
        self,
        llm: Optional[Union[Dict, BaseChatModel]] = None,
        system_message: Optional[str] = None,
        name: Optional[str] = 'time_series_analyst',
        description: Optional[str] = 'Professional time series analysis agent for forecasting and pattern recognition',
        function_list: Optional[List[Union[str, Dict, BaseTool]]] = None,
        files: Optional[List[str]] = None,
        lang: str = 'zh',
        **kwargs
    ):
        # Set default system message based on language
        if system_message is None:
            system_message = SYSTEM_PROMPT_ZH if lang == 'zh' else SYSTEM_PROMPT_EN
        
        # Default tools include code interpreter for running analysis
        default_tools = ['code_interpreter']
        if function_list:
            default_tools.extend(function_list)
        
        super().__init__(
            function_list=default_tools,
            llm=llm,
            system_message=system_message,
            name=name,
            description=description,
            files=files,
            **kwargs
        )
        self.lang = lang
    
    def run(self, messages: List[Union[Dict, List]], **kwargs):
        """
        Run the time series analysis agent.
        
        Args:
            messages: List of message dictionaries or content lists
            **kwargs: Additional arguments
            
        Yields:
            Agent responses
        """
        # Ensure messages are properly formatted
        processed_messages = []
        for msg in messages:
            if isinstance(msg, dict):
                processed_messages.append(msg)
            else:
                processed_messages.append({'role': 'user', 'content': msg})
        
        return super().run(processed_messages, lang=self.lang, **kwargs)


def init_agent_service(
    llm_cfg: Optional[Dict] = None,
    lang: str = 'zh'
) -> TimeSeriesAnalysisAgent:
    """
    Initialize the Time Series Analysis Agent service.
    
    Args:
        llm_cfg: LLM configuration dictionary
        lang: Language preference ('zh' or 'en')
        
    Returns:
        Initialized TimeSeriesAnalysisAgent
    """
    # Default LLM configuration
    if llm_cfg is None:
        llm_cfg = {
            'model': 'qwen-max',
            'model_server': 'dashscope',
            'api_key': os.getenv('DASHSCOPE_API_KEY'),
        }
    
    # Get system prompt based on language
    system_message = SYSTEM_PROMPT_ZH if lang == 'zh' else SYSTEM_PROMPT_EN
    
    agent = TimeSeriesAnalysisAgent(
        llm=llm_cfg,
        system_message=system_message,
        name='time_series_analyst',
        description='专业时序数据分析Agent，支持预测、异常检测、趋势分析',
        lang=lang
    )
    
    return agent


def test_basic_analysis(
    query: str = '请帮我分析这个时间序列数据，进行完整的探索性分析和预测',
    file: str = None,
    llm_cfg: Optional[Dict] = None,
    lang: str = 'zh'
):
    """
    Test basic time series analysis functionality.
    
    Args:
        query: User query
        file: Path to data file
        llm_cfg: LLM configuration
        lang: Language preference
    """
    from pprint import pprint
    
    agent = init_agent_service(llm_cfg=llm_cfg, lang=lang)
    
    messages = []
    if file:
        messages.append({
            'role': 'user',
            'content': [{'text': query}, {'file': file}]
        })
    else:
        messages.append({'role': 'user', 'content': query})
    
    print("Starting analysis...")
    for response in agent.run(messages):
        pprint(response, indent=2)


def app_gui(
    llm_cfg: Optional[Dict] = None,
    lang: str = 'zh'
):
    """
    Launch the web GUI for the Time Series Analysis Agent.
    
    Args:
        llm_cfg: LLM configuration
        lang: Language preference
    """
    agent = init_agent_service(llm_cfg=llm_cfg, lang=lang)
    
    # Configure chatbot with example prompts
    if lang == 'zh':
        suggestions = [
            {
                'text': '帮我分析这个时间序列数据的趋势和季节性',
                'files': []
            },
            {
                'text': '对未来30天进行预测，给出置信区间',
                'files': []
            },
            {
                'text': '检测数据中的异常值并解释原因',
                'files': []
            },
            {
                'text': '比较ARIMA和Prophet模型的预测效果',
                'files': []
            }
        ]
    else:
        suggestions = [
            {
                'text': 'Analyze the trend and seasonality of this time series',
                'files': []
            },
            {
                'text': 'Forecast the next 30 days with confidence intervals',
                'files': []
            },
            {
                'text': 'Detect anomalies in the data and explain them',
                'files': []
            },
            {
                'text': 'Compare ARIMA and Prophet model performance',
                'files': []
            }
        ]
    
    chatbot_config = {
        'prompt.suggestions': suggestions
    }
    
    WebUI(agent, chatbot_config=chatbot_config).run()


if __name__ == '__main__':
    # Example usage
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == '--test':
        # Run test with sample data
        test_file = os.path.join(os.path.dirname(__file__), 'resource', 'sample_timeseries.csv')
        test_basic_analysis(file=test_file)
    else:
        # Launch web interface
        app_gui()
