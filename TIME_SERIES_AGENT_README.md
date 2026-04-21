# 时间序列分析 Agent (Time Series Analysis Agent)

基于 Qwen-Agent 框架开发的专业时间序列分析 Agent，提供全链路时序数据分析能力。

## 核心功能

### 1. 数据预处理
- **多源数据接入**: 支持 CSV、Excel、数据库、API 等多种数据源
- **缺失值处理**: 自动检测并处理缺失值（插值、前向填充、均值填充等）
- **异常值检测**: IQR、Z-score、孤立森林等方法
- **时间索引统一**: 时区规范化、重采样（上采样/下采样）、频率对齐
- **数据平滑**: 移动平均、指数加权等

### 2. 探索性分析 (EDA)
- **统计描述**: 均值、方差、偏度、峰度
- **可视化分析**: 折线图、季节性图、热力图、ACF/PACF 自相关图
- **时序分解**: 趋势、季节性、残差（STL 分解、经典加法/乘法分解）
- **平稳性检验**: ADF 检验、KPSS 检验、PP 检验
- **周期性识别**: 傅里叶分析、周期检测

### 3. 模型选择与建模
根据数据特征自动选择合适的模型：
- **传统统计模型**: ARIMA、SARIMA、ARIMAX、ETS（指数平滑）
- **机器学习模型**: XGBoost、LightGBM、Random Forest（结合特征工程）
- **深度学习模型**: LSTM、GRU、Transformer、Temporal Fusion Transformer
- **专用预测模型**: Prophet、NeuralProphet、TBATS
- **多变量模型**: VAR、VARMA、动态因子模型

支持参数自动搜索（auto_arima、贝叶斯优化）及基于 AIC/BIC 的模型筛选。

### 4. 模型评估与验证
- **回测框架**: 滑动窗口或扩展窗口回测
- **评估指标**: MAE、RMSE、MAPE、sMAPE、CRPS
- **残差分析**: 白噪声检验、正态性检验
- **置信区间**: 预测置信区间及概率预测分布

### 5. 预测输出
- **预测类型**: 单步预测与多步预测（递归预测、直接多输出预测）
- **输出格式**: 点预测结果及置信区间
- **风险标注**: 高风险或异常预测区间标注

### 6. 可解释性
- **SHAP 分析**: 关键特征对预测的贡献
- **可视化**: 趋势、季节性和残差分解结果
- **自然语言解释**: 预测依据和关键驱动因素

## 安装

```bash
# 安装基础依赖
pip install qwen-agent

# 如需 GUI 功能
pip install "qwen-agent[gui]"

# 推荐安装时序分析相关库
pip install pandas numpy matplotlib seaborn statsmodels prophet scikit-learn
```

## 使用方法

### 方法一：Web GUI 界面

```python
from qwen_agent.agents import app_gui

# 启动 Web 界面
app_gui()
```

访问显示的 URL 即可在浏览器中使用。

### 方法二：命令行交互模式

```bash
cd examples
python time_series_analysis_agent.py --cli
```

### 方法三：编程调用

```python
from qwen_agent.agents import TimeSeriesAnalysisAgent, init_agent_service

# 初始化 Agent
llm_cfg = {
    'model': 'qwen-max',
    'model_server': 'dashscope',
    'api_key': 'YOUR_API_KEY',
}

agent = init_agent_service(llm_cfg=llm_cfg, lang='zh')

# 进行分析
messages = [{
    'role': 'user',
    'content': [
        {'text': '请对这个时间序列数据进行完整分析并预测未来 7 天'},
        {'file': 'your_data.csv'}
    ]
}]

for response in agent.run(messages):
    print(response[-1].content)
```

### 方法四：运行测试示例

```bash
cd examples
python time_series_analysis_agent.py --test
```

## 分析报告格式

每次分析任务完成后，Agent 会生成以下结构的报告：

```markdown
# 分析报告

## 1. 数据概览
- 数据规模
- 时间范围
- 缺失情况
- 基本统计

## 2. 探索性分析
- 趋势分析
- 季节性分析
- 平稳性结论
- 关键图表说明

## 3. 模型选择与参数
- 所选模型及理由
- 关键参数

## 4. 模型评估
- 回测结果
- 评估指标
- 残差分析结论

## 5. 预测结果
- 点预测值
- 置信区间
- 关键节点说明

## 6. 结论与建议
- 核心发现
- 注意事项
- 后续优化方向
```

## 行为规范

1. **意图理解**: 明确用户目标（预测、异常检测、趋势分析等），如不明确则主动提问

2. **自主规划**: 将任务拆解为清晰步骤（数据检查→EDA→建模→评估→预测→解释），执行前告知用户分析计划

3. **结果反思**: 建模后评估结果合理性，若指标不达标自动尝试替代方案

4. **清晰沟通**: 以通俗易懂方式呈现结果，避免堆砌术语

5. **主动提示**: 发现数据质量问题（缺失率高、数据量不足、严重异常值）提前告知

6. **格式化输出**: 所有分析报告均按标准格式输出

## 示例场景

### 销售预测
```python
query = "分析过去一年的销售数据，预测下个季度的销售趋势"
```

### 股票分析
```python
query = "对这支股票进行技术分析，识别支撑位和阻力位"
```

### 异常检测
```python
query = "检测传感器数据中的异常点，并分析可能原因"
```

### 需求预测
```python
query = "基于历史需求数据，优化库存管理策略"
```

## 文件结构

```
/workspace
├── qwen_agent/
│   └── agents/
│       └── time_series_analysis.py    # 时序分析 Agent 实现
├── examples/
│   ├── time_series_analysis_agent.py  # 使用示例
│   └── resource/
│       └── sample_timeseries.csv      # 示例数据
└── TIME_SERIES_AGENT_README.md        # 本文档
```

## API 参考

### TimeSeriesAnalysisAgent

主要类，继承自 ReActChat，提供时序分析专用功能。

**参数:**
- `llm`: LLM 配置字典或 BaseChatModel 实例
- `system_message`: 系统提示词（可选）
- `name`: Agent 名称
- `description`: Agent 描述
- `function_list`: 工具列表
- `files`: 初始文件列表
- `lang`: 语言偏好 ('zh' 或 'en')

### init_agent_service

初始化 Agent 服务的便捷函数。

**参数:**
- `llm_cfg`: LLM 配置字典
- `lang`: 语言偏好

**返回:**
- TimeSeriesAnalysisAgent 实例

### app_gui

启动 Web GUI 界面的函数。

**参数:**
- `llm_cfg`: LLM 配置字典
- `lang`: 语言偏好

## 注意事项

1. 首次使用需要配置 LLM API Key（如 DashScope）
2. 大数据集可能需要较长处理时间
3. 某些高级模型需要额外安装依赖（如 Prophet、torch 等）
4. GUI 功能需要安装额外的依赖包

## 许可证

Apache License 2.0
