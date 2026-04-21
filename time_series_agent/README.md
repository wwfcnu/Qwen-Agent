# 时间序列分析 Agent

一个功能完整的时间序列分析智能体，提供数据加载、预处理、统计分析、可视化和预测建模的全流程支持。

## 📁 项目结构

```
time_series_agent/
├── agent.py              # 主 Agent 类，统一接口
├── tools/
│   ├── loader.py         # 数据加载模块
│   ├── preprocessor.py   # 数据预处理模块
│   ├── visualizer.py     # 可视化模块
│   ├── analyzer.py       # 统计分析模块
│   └── forecaster.py     # 预测建模模块
├── README.md             # 本文档
└── requirements.txt      # 依赖包列表
```

## ✨ 核心功能

### 1. 数据加载 (`load`)
- 支持多种格式：CSV、Excel、Parquet、JSON
- 自动检测日期列和数值列
- 自动推断时间频率（秒级、分钟级、小时级、天级、周级、月级等）
- 提供详细的元信息报告

### 2. 数据预处理 (`preprocess`)
- **缺失值处理**：插值、前向/后向填充、均值/中位数填充
- **异常值检测**：IQR 方法、Z-Score、MAD 方法
- **异常值移除**：替换为 NaN、均值、中位数或截断
- **重采样**：升采样/降采样，支持多种聚合方法
- **数据变换**：对数、平方根、Box-Cox、差分、百分比变化

### 3. 统计分析 (`analyze`)
- **ADF 检验**：Augmented Dickey-Fuller 单位根检验（平稳性）
- **KPSS 检验**：Kwiatkowski-Phillips-Schmidt-Shin 检验（平稳性）
- **白噪声检验**：Ljung-Box 检验
- **正态性检验**：Shapiro-Wilk、Anderson-Darling、Jarque-Bera、D'Agostino
- **综合分析**：一键执行所有检验并给出建模建议

### 4. 数据可视化 (`visualize`)
- **时序图**：多序列对比展示
- **分解图**：趋势、季节性、残差分解
- **ACF/PACF 图**：自相关和偏自相关分析
- **分布图**：直方图 + KDE + 正态拟合
- **热力图**：按年月展示数据模式

### 5. 预测建模 (`forecast`)
- **ARIMA**：自动参数选择（网格搜索 AIC 最小化）
- **SARIMA**：季节性 ARIMA 模型
- **自动建模**：比较多个模型，选择最优
- **预测评估**：MAE、RMSE、MAPE、sMAPE、R² 等指标

## 🚀 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 基本使用

```python
from agent import TimeSeriesAgent

# 创建 Agent 实例
agent = TimeSeriesAgent(verbose=True)

# 1. 加载数据
agent.load('your_data.csv')

# 2. 查看数据摘要
agent.summary()

# 3. 可视化
agent.visualize('line')              # 时序图
agent.visualize('decomposition')     # 分解图
agent.visualize('acf_pacf')          # ACF/PACF 图

# 4. 统计分析
agent.analyze('comprehensive')       # 综合分析

# 5. 建模预测
agent.forecast('auto', steps=30)     # 自动选择最佳模型并预测 30 步
```

## 📖 详细 API

### 加载数据

```python
agent.load(
    file_path,           # 文件路径
    date_column=None,    # 日期列名（可选，自动检测）
    value_columns=None   # 值列列表（可选，自动检测）
)
```

### 预处理

```python
# 处理缺失值
agent.preprocess('handle_missing', method='interpolate')

# 检测异常值
agent.preprocess('detect_outliers', method='iqr', threshold=1.5)

# 移除异常值
agent.preprocess('remove_outliers', method='iqr', replacement='median')

# 重采样
agent.preprocess('resample', freq='W', method='mean')

# 数据变换
agent.preprocess('transform', transformation='log_diff')
```

### 统计分析

```python
# ADF 平稳性检验
agent.analyze('adf', column='target_column')

# KPSS 平稳性检验
agent.analyze('kpss', column='target_column')

# 白噪声检验
agent.analyze('white_noise', column='target_column')

# 正态性检验
agent.analyze('normality', column='target_column')

# 综合分析（推荐）
agent.analyze('comprehensive', column='target_column')
```

### 可视化

```python
# 时序图
agent.visualize('line', title='我的时间序列')

# 分解图
agent.visualize('decomposition', model='additive')

# ACF/PACF 图
agent.visualize('acf_pacf', lags=40)

# 分布图
agent.visualize('distribution')

# 热力图
agent.visualize('heatmap', agg_period='M')
```

### 预测建模

```python
# ARIMA 模型
agent.forecast('arima', steps=30, order=(1, 1, 1))

# SARIMA 模型
agent.forecast('sarima', steps=30)

# 自动建模（推荐）
agent.forecast('auto', steps=30)
```

## 🔧 工具函数

每个模块也提供独立的工具函数，可直接调用：

```python
from tools.loader import load_time_series_data
from tools.preprocessor import preprocess_time_series
from tools.visualizer import visualize_time_series
from tools.analyzer import analyze_time_series
from tools.forecaster import forecast_time_series

# 示例
result = load_time_series_data('data.csv')
result = analyze_time_series(data_json, 'comprehensive')
```

## 📊 输出说明

所有方法返回统一的字典格式：

```python
{
    'success': True/False,
    'error': None 或错误信息,
    'data/metadata/result': 具体结果数据
}
```

可视化结果包含 base64 编码的图片，可直接在 Jupyter 中显示：

```python
from IPython.display import Image, display

result = agent.visualize('line')
if result['status'] == 'success':
    # 需要自行解码 base64 显示
    pass
```

## 💡 最佳实践

1. **数据探索先行**：先使用 `summary()` 和 `visualize('line')` 了解数据
2. **平稳性检查**：建模前务必进行 `analyze('comprehensive')`
3. **非平稳处理**：如序列非平稳，使用 `preprocess('transform', transformation='diff')`
4. **自动建模**：优先使用 `forecast('auto')` 让系统选择最优模型
5. **残差诊断**：检查模型诊断中的残差白噪声检验结果

## ⚠️ 注意事项

- ARIMA 模型至少需要 20 个数据点
- SARIMA 模型至少需要 30 个数据点
- 某些统计检验对样本量有要求
- 自动参数选择可能需要较长时间（网格搜索）

## 📄 License

MIT License
