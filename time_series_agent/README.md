# Time Series Analysis Agent

一个基于 Qwen-Agent 构建的专业时间序列分析 Agent。

## 功能特性

### 1. 数据预处理
- 加载 CSV/Excel 格式的时间序列数据
- 自动处理缺失值（插值、前后填充）
- 异常值检测（IQR 方法）
- 时间索引设置和数据排序

### 2. 探索性数据分析 (EDA)
- 时间序列可视化
- 滚动统计量（均值、标准差）
- 数据分布分析
- ACF/PACF自相关图
- 描述性统计

### 3. 时间序列分解
- 趋势成分提取
- 季节性成分分解
- 残差分析
- 支持加法/乘法模型

### 4. 统计检验
- **平稳性检验**：ADF 检验、KPSS 检验
- **白噪声检验**：Ljung-Box 检验
- 详细的检验结果解释

### 5. 预测建模
支持多种预测模型：

#### 传统统计模型
- **ARIMA/SARIMA**：自回归积分滑动平均模型
- **指数平滑**：Holt-Winters 方法

#### 现代模型
- **Prophet**：Facebook 开源的可加性时间序列模型

#### 机器学习方法
- **随机森林**：基于特征工程的树模型
- 支持滞后特征、滚动特征等

### 6. 异常检测
- **统计方法**：Z-score、IQR
- **孤立森林**：基于机器学习的异常检测
- **动态阈值**：基于移动窗口的检测方法

### 7. 模型评估
- MAE（平均绝对误差）
- RMSE（均方根误差）
- MAPE（平均绝对百分比误差）
- 置信区间可视化

### 8. 高级可视化
- 月度/年度模式分析
- 热力图（按小时和星期）
- 箱线图分布
- 滞后图

## 安装依赖

```bash
pip install pandas numpy matplotlib seaborn statsmodels scikit-learn
pip install prophet  # 可选，用于 Prophet 模型
```

## 使用方法

### 基本使用

```python
from time_series_agent import TimeSeriesAgent

# 创建 agent
agent = TimeSeriesAgent()

# 准备消息
messages = [
    {'role': 'user', 'content': '请帮我分析这个销售数据文件：sales_data.csv，包含 date 和 sales 两列'}
]

# 执行分析
for response in agent.run(messages=messages):
    print(response)
```

### 工具调用示例

```python
from qwen_agent.tools import TimeSeriesAnalysisTool

tool = TimeSeriesAnalysisTool()

# 加载数据
result = tool.call({
    'task': 'load_data',
    'data_path': 'sales_data.csv',
    'time_column': 'date',
    'value_column': 'sales'
})

# 探索性分析
result = tool.call({
    'task': 'eda',
    'data_path': 'sales_data.csv',
    'time_column': 'date',
    'value_column': 'sales'
})

# 平稳性检验
result = tool.call({
    'task': 'stationarity_test',
    'data_path': 'sales_data.csv',
    'time_column': 'date',
    'value_column': 'sales',
    'test_type': 'all'
})

# ARIMA 预测
result = tool.call({
    'task': 'forecast_arima',
    'data_path': 'sales_data.csv',
    'time_column': 'date',
    'value_column': 'sales',
    'forecast_steps': 30,
    'model_type': 'arima'
})

# Prophet 预测
result = tool.call({
    'task': 'forecast_prophet',
    'data_path': 'sales_data.csv',
    'time_column': 'date',
    'value_column': 'sales',
    'forecast_steps': 30,
    'model_type': 'prophet'
})

# 异常检测
result = tool.call({
    'task': 'anomaly_detection',
    'data_path': 'sales_data.csv',
    'time_column': 'date',
    'value_column': 'sales',
    'anomaly_method': 'statistical'
})
```

## 任务类型

| 任务 | 描述 |
|------|------|
| `load_data` | 加载并显示数据基本信息 |
| `preprocess` | 数据预处理（缺失值、异常值） |
| `eda` | 探索性数据分析 |
| `decompose` | 时间序列分解 |
| `stationarity_test` | 平稳性检验 |
| `forecast_arima` | ARIMA 模型预测 |
| `forecast_prophet` | Prophet 模型预测 |
| `forecast_ml` | 机器学习模型预测 |
| `anomaly_detection` | 异常检测 |
| `evaluate` | 模型评估 |
| `visualize` | 高级可视化 |

## 参数说明

### 通用参数
- `task`: 分析任务类型（必填）
- `data_path`: 数据文件路径
- `time_column`: 时间列名（默认：'date'）
- `value_column`: 目标值列名（默认：'value'）

### 预测相关参数
- `forecast_steps`: 预测步数（默认：10）
- `model_type`: 模型类型 ['arima', 'prophet', 'exponential_smoothing', 'ml']
- `seasonal_period`: 季节周期（默认：12）
- `confidence_level`: 置信水平（默认：0.95）

### 检验相关参数
- `test_type`: 检验类型 ['adf', 'kpss', 'ljung_box', 'all']

### 异常检测参数
- `anomaly_method`: 检测方法 ['statistical', 'isolation_forest', 'dynamic']

## 示例数据格式

```csv
date,sales
2023-01-01,100
2023-01-02,120
2023-01-03,115
...
```

或 Excel 格式，包含时间列和数值列。

## 输出示例

Agent 会生成：
1. **分析代码**：自动生成 Python 分析代码
2. **执行结果**：通过 code_interpreter 执行并返回结果
3. **可视化图表**：时间序列图、预测图、异常点标记等
4. **统计报告**：检验结果、评估指标、模型参数等
5. **文字解释**：对结果的专业解读和建议

## 应用场景

- 📈 销售预测
- 💰 股票/金融时间序列分析
- ⚡ 能源消耗预测
- 🚦 交通流量分析
- 🏭 设备故障预警
- 🌤️ 气象数据分析
- 📊 网站流量预测
- 🏥 医疗需求预测

## 注意事项

1. 确保数据文件路径正确
2. 时间列需要能被解析为 datetime 格式
3. 建议至少有几十个数据点以获得可靠结果
4. Prophet 模型需要单独安装
5. 对于季节性数据，正确设置 seasonal_period 参数

## 扩展开发

可以通过继承 `TimeSeriesAgent` 类或添加新的工具方法来扩展功能：

```python
class CustomTimeSeriesAgent(TimeSeriesAgent):
    def __init__(self, cfg=None):
        super().__init__(cfg)
        # 添加自定义配置
```

## License

Apache License 2.0
