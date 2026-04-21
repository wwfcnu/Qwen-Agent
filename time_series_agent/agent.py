"""
时间序列分析 Agent 主模块
集成所有工具，提供统一的 Agent 接口
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from typing import Optional, Dict, Any, List
import json

# 导入所有工具
from tools.loader import load_time_series_data, TimeSeriesLoader
from tools.preprocessor import preprocess_time_series, TimeSeriesPreprocessor
from tools.visualizer import visualize_time_series, TimeSeriesVisualizer
from tools.analyzer import analyze_time_series, TimeSeriesAnalyzer
from tools.forecaster import forecast_time_series, TimeSeriesForecaster


class TimeSeriesAgent:
    """
    时间序列分析 Agent
    
    功能：
    - 数据加载与探索
    - 数据预处理（缺失值、异常值、重采样、变换）
    - 统计分析（平稳性检验、白噪声检验、正态性检验）
    - 可视化（时序图、分解图、ACF/PACF、分布图、热力图）
    - 建模预测（ARIMA、SARIMA 自动建模）
    """
    
    def __init__(self, verbose: bool = True):
        """
        初始化 Agent
        
        参数:
            verbose: 是否输出详细信息
        """
        self.verbose = verbose
        self.data = None
        self.metadata = None
        self.model_result = None
        
        # 初始化工具
        self.loader = TimeSeriesLoader()
        self.preprocessor = TimeSeriesPreprocessor()
        self.visualizer = TimeSeriesVisualizer()
        self.analyzer = TimeSeriesAnalyzer()
        self.forecaster = TimeSeriesForecaster()
        
        # 工具描述（用于 Agent 自我说明）
        self.tools_description = {
            'load_data': '加载时间序列数据文件（CSV/Excel/Parquet/JSON）',
            'preprocess': '数据预处理（处理缺失值、检测/移除异常值、重采样、数据变换）',
            'analyze': '统计分析（ADF/KPSS 平稳性检验、Ljung-Box 白噪声检验、正态性检验）',
            'visualize': '数据可视化（时序图、分解图、ACF/PACF 图、分布图、热力图）',
            'forecast': '建模预测（ARIMA/SARIMA 自动建模、预测、评估）'
        }
    
    def load(self, file_path: str, **kwargs) -> Dict[str, Any]:
        """
        加载时间序列数据
        
        参数:
            file_path: 文件路径
            **kwargs: 传递给加载器的额外参数
            
        返回:
            加载结果
        """
        if self.verbose:
            print(f"正在加载数据：{file_path}")
        
        result = self.loader.load_data(file_path, **kwargs)
        
        if result['success']:
            self.data = result['data']
            self.metadata = result['metadata']
            if self.verbose:
                print(f"✓ 成功加载 {self.metadata['num_observations']} 条记录")
                print(f"  频率：{self.metadata['frequency']}")
                print(f"  时间范围：{self.metadata['start_date']} 至 {self.metadata['end_date']}")
                print(f"  序列数：{self.metadata['num_series']}")
        else:
            if self.verbose:
                print(f"✗ 加载失败：{result['error']}")
        
        return result
    
    def preprocess(self, operation: str, **kwargs) -> Dict[str, Any]:
        """
        数据预处理
        
        参数:
            operation: 操作类型 ('handle_missing', 'detect_outliers', 'remove_outliers', 'resample', 'transform')
            **kwargs: 操作的具体参数
            
        返回:
            预处理结果
        """
        if self.data is None:
            return {'success': False, 'error': '请先加载数据'}
        
        if self.verbose:
            print(f"正在执行预处理操作：{operation}")
        
        # 将数据转换为 JSON 格式供工具函数使用
        data_json = self._data_to_json(self.data)
        result = preprocess_time_series(data_json, operation, **kwargs)
        result_dict = json.loads(result)
        
        if result_dict['status'] == 'success' and self.verbose:
            print(f"✓ 成功执行 {operation} 操作")
        
        return result_dict
    
    def analyze(self, analysis_type: str, column: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        """
        统计分析
        
        参数:
            analysis_type: 分析类型 ('adf', 'kpss', 'white_noise', 'normality', 'comprehensive')
            column: 要分析的列，None 表示第一列
            **kwargs: 分析的具体参数
            
        返回:
            分析结果
        """
        if self.data is None:
            return {'success': False, 'error': '请先加载数据'}
        
        if self.verbose:
            print(f"正在执行统计分析：{analysis_type}")
        
        data_json = self._data_to_json(self.data)
        if column:
            kwargs['column'] = column
        
        result = analyze_time_series(data_json, analysis_type, **kwargs)
        result_dict = json.loads(result)
        
        if result_dict['status'] == 'success' and self.verbose:
            interp = result_dict.get('interpretation', {})
            if isinstance(interp, dict) and 'conclusion' in interp:
                print(f"✓ 分析结论：{interp['conclusion']}")
            elif isinstance(interp, dict) and 'summary' in interp:
                print(f"✓ 分析完成")
        
        return result_dict
    
    def visualize(self, plot_type: str, **kwargs) -> Dict[str, Any]:
        """
        数据可视化
        
        参数:
            plot_type: 图表类型 ('line', 'decomposition', 'acf_pacf', 'distribution', 'heatmap')
            **kwargs: 绘图的具体参数
            
        返回:
            可视化结果（包含 base64 编码的图片）
        """
        if self.data is None:
            return {'success': False, 'error': '请先加载数据'}
        
        if self.verbose:
            print(f"正在生成可视化图表：{plot_type}")
        
        data_json = self._data_to_json(self.data)
        result = visualize_time_series(data_json, plot_type, **kwargs)
        result_dict = json.loads(result)
        
        if result_dict['status'] == 'success' and self.verbose:
            print(f"✓ 成功生成 {plot_type} 图")
        
        return result_dict
    
    def forecast(self, model_type: str = 'auto', steps: int = 10, column: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        """
        建模预测
        
        参数:
            model_type: 模型类型 ('arima', 'sarima', 'auto')
            steps: 预测步数
            column: 要预测的列，None 表示第一列
            **kwargs: 模型的具体参数
            
        返回:
            预测结果
        """
        if self.data is None:
            return {'success': False, 'error': '请先加载数据'}
        
        if self.verbose:
            print(f"正在建立预测模型：{model_type}")
        
        data_json = self._data_to_json(self.data)
        if column:
            kwargs['column'] = column
        
        if model_type == 'auto':
            operation = 'auto_model'
        elif model_type == 'arima':
            operation = 'fit_arima'
        elif model_type == 'sarima':
            operation = 'fit_sarima'
        else:
            return {'success': False, 'error': f'不支持的模型类型：{model_type}'}
        
        result = forecast_time_series(data_json, operation, **kwargs)
        result_dict = json.loads(result)
        
        if result_dict['status'] == 'success':
            self.model_result = result_dict.get('result')
            if self.verbose:
                if 'best_model' in result_dict.get('result', {}):
                    print(f"✓ 最佳模型：{result_dict['result']['best_model']}")
                else:
                    print(f"✓ 模型拟合完成")
        
        return result_dict
    
    def summary(self) -> Dict[str, Any]:
        """
        生成数据摘要报告
        
        返回:
            数据摘要
        """
        if self.data is None:
            return {'success': False, 'error': '请先加载数据'}
        
        summary = {
            'data_info': self.metadata,
            'statistics': {},
            'missing_values': self.data.isna().sum().to_dict(),
            'description': []
        }
        
        # 计算每个序列的统计信息
        for col in self.data.columns:
            series = self.data[col].dropna()
            summary['statistics'][col] = {
                'count': len(series),
                'mean': float(series.mean()),
                'std': float(series.std()),
                'min': float(series.min()),
                'max': float(series.max()),
                'median': float(series.median())
            }
        
        # 生成描述
        summary['description'].append(f"数据集包含 {self.metadata['num_observations']} 个时间点，{self.metadata['num_series']} 个序列")
        summary['description'].append(f"时间范围：{self.metadata['start_date']} 至 {self.metadata['end_date']}")
        summary['description'].append(f"数据频率：{self.metadata['frequency']}")
        
        total_missing = sum(self.data.isna().sum())
        if total_missing > 0:
            summary['description'].append(f"缺失值总数：{total_missing} ({total_missing / (len(self.data) * len(self.data.columns)) * 100:.2f}%)")
        else:
            summary['description'].append("无缺失值")
        
        return {'success': True, 'summary': summary}
    
    def _data_to_json(self, data) -> str:
        """将 DataFrame 转换为 JSON 字符串"""
        return json.dumps({
            'data': data.to_dict(),
            'index': [str(idx) for idx in data.index]
        }, default=str)
    
    def get_available_tools(self) -> Dict[str, str]:
        """获取可用工具列表"""
        return self.tools_description.copy()
    
    def help(self) -> str:
        """显示帮助信息"""
        help_text = """
时间序列分析 Agent 使用指南
==========================

可用操作：
----------
1. load(file_path, **kwargs)
   加载时间序列数据文件
   参数：file_path (文件路径), date_column (日期列名，可选), value_columns (值列列表，可选)

2. preprocess(operation, **kwargs)
   数据预处理
   操作类型：
   - handle_missing: method ('interpolate', 'ffill', 'bfill', 'mean', 'median', 'zero')
   - detect_outliers: method ('iqr', 'zscore', 'mad'), threshold (阈值)
   - remove_outliers: method, threshold, replacement ('nan', 'mean', 'median', 'clip')
   - resample: freq ('D', 'H', 'W', 'M'), method ('mean', 'sum', 'first', 'last')
   - transform: transformation ('log', 'sqrt', 'diff', 'log_diff', 'percent_change')

3. analyze(analysis_type, column=None, **kwargs)
   统计分析
   分析类型：
   - adf: ADF 平稳性检验
   - kpss: KPSS 平稳性检验
   - white_noise: Ljung-Box 白噪声检验
   - normality: 正态性检验
   - comprehensive: 综合分析（包含以上所有）

4. visualize(plot_type, **kwargs)
   数据可视化
   图表类型：
   - line: 时间序列线图
   - decomposition: 时间序列分解图
   - acf_pacf: ACF 和 PACF 图
   - distribution: 数据分布图
   - heatmap: 热力图

5. forecast(model_type='auto', steps=10, column=None, **kwargs)
   建模预测
   模型类型：'arima', 'sarima', 'auto'

6. summary()
   生成数据摘要报告

示例：
------
agent = TimeSeriesAgent()
agent.load('data.csv')
agent.summary()
agent.visualize('line')
agent.analyze('comprehensive')
agent.forecast('auto', steps=30)
"""
        return help_text


# 创建全局 Agent 实例的便捷函数
def create_agent(verbose: bool = True) -> TimeSeriesAgent:
    """创建时间序列分析 Agent 实例"""
    return TimeSeriesAgent(verbose=verbose)


if __name__ == '__main__':
    print("=" * 60)
    print("时间序列分析 Agent")
    print("=" * 60)
    
    # 显示帮助
    agent = TimeSeriesAgent()
    print(agent.help())
