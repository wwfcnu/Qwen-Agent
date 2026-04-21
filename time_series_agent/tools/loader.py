"""
时间序列分析工具 - 数据加载模块
支持多种格式的时间序列数据加载和自动检测
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, Any, Union
import os


class TimeSeriesLoader:
    """时间序列数据加载器"""
    
    def __init__(self):
        self.supported_formats = ['.csv', '.xlsx', '.xls', '.parquet', '.json']
    
    def load_data(
        self, 
        file_path: str, 
        date_column: Optional[str] = None,
        value_columns: Optional[list] = None,
        freq: Optional[str] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        加载时间序列数据
        
        参数:
            file_path: 文件路径
            date_column: 日期列名，如果不指定则自动检测
            value_columns: 值列名列表，如果不指定则自动检测数值列
            freq: 时间频率 (如 'D', 'H', 'M', 'Y')，不指定则自动推断
            **kwargs: 传递给 pandas 读取函数的额外参数
            
        返回:
            包含数据、元信息和状态的字典
        """
        try:
            # 检查文件是否存在
            if not os.path.exists(file_path):
                return {
                    'success': False,
                    'error': f'文件不存在: {file_path}',
                    'data': None,
                    'metadata': None
                }
            
            # 根据文件扩展名选择读取方法
            ext = os.path.splitext(file_path)[1].lower()
            
            if ext == '.csv':
                df = pd.read_csv(file_path, **kwargs)
            elif ext in ['.xlsx', '.xls']:
                df = pd.read_excel(file_path, **kwargs)
            elif ext == '.parquet':
                df = pd.read_parquet(file_path, **kwargs)
            elif ext == '.json':
                df = pd.read_json(file_path, **kwargs)
            else:
                return {
                    'success': False,
                    'error': f'不支持的文件格式: {ext}，支持的格式: {self.supported_formats}',
                    'data': None,
                    'metadata': None
                }
            
            # 自动检测日期列
            if date_column is None:
                date_column = self._detect_date_column(df)
                if date_column is None:
                    return {
                        'success': False,
                        'error': '未找到日期列，请手动指定 date_column 参数',
                        'data': None,
                        'metadata': None
                    }
            
            # 转换日期列
            df[date_column] = pd.to_datetime(df[date_column], errors='coerce')
            
            # 检查日期转换是否成功
            if df[date_column].isna().all():
                return {
                    'success': False,
                    'error': f'日期列 "{date_column}" 转换失败，请检查数据格式',
                    'data': None,
                    'metadata': None
                }
            
            # 设置日期索引
            df = df.set_index(date_column)
            df = df.sort_index()
            
            # 自动检测值列
            if value_columns is None:
                value_columns = df.select_dtypes(include=[np.number]).columns.tolist()
                if not value_columns:
                    return {
                        'success': False,
                        'error': '未找到数值列，请手动指定 value_columns 参数',
                        'data': None,
                        'metadata': None
                    }
            
            # 提取值列
            df_values = df[value_columns]
            
            # 自动推断频率
            if freq is None:
                freq = self._infer_frequency(df_values.index)
            
            # 构建元信息
            metadata = {
                'file_path': file_path,
                'date_column': date_column,
                'value_columns': value_columns,
                'frequency': freq,
                'start_date': str(df_values.index.min()),
                'end_date': str(df_values.index.max()),
                'num_observations': len(df_values),
                'num_series': len(value_columns),
                'missing_values': df_values.isna().sum().to_dict(),
                'columns_info': {col: {'dtype': str(df_values[col].dtype), 
                                       'min': float(df_values[col].min()) if not df_values[col].empty else None,
                                       'max': float(df_values[col].max()) if not df_values[col].empty else None,
                                       'mean': float(df_values[col].mean()) if not df_values[col].empty else None}
                                for col in value_columns}
            }
            
            return {
                'success': True,
                'error': None,
                'data': df_values,
                'metadata': metadata
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'加载数据时出错: {str(e)}',
                'data': None,
                'metadata': None
            }
    
    def _detect_date_column(self, df: pd.DataFrame) -> Optional[str]:
        """自动检测日期列"""
        # 常见的日期列名
        common_date_names = ['date', 'time', 'datetime', 'timestamp', 'ds', 'index', '时间', '日期']
        
        # 首先检查常见列名
        for col in df.columns:
            if col.lower() in common_date_names:
                return col
        
        # 尝试将每列转换为日期
        for col in df.columns:
            try:
                converted = pd.to_datetime(df[col], errors='coerce')
                # 如果大部分值都能成功转换，则认为是日期列
                if converted.notna().sum() / len(df) > 0.8:
                    return col
            except:
                continue
        
        # 如果索引是日期类型
        if pd.api.types.is_datetime64_any_dtype(df.index):
            return None  # 不需要指定，已经作为索引
        
        return None
    
    def _infer_frequency(self, index: pd.DatetimeIndex) -> str:
        """推断时间序列频率"""
        if len(index) < 2:
            return 'unknown'
        
        # 计算时间差
        diffs = index.to_series().diff().dropna()
        
        if len(diffs) == 0:
            return 'unknown'
        
        # 获取中位数时间差（避免异常值影响）
        median_diff = diffs.median()
        
        # 根据时间差推断频率
        total_seconds = median_diff.total_seconds()
        
        if total_seconds < 60:
            return 'S'  # 秒级
        elif total_seconds < 3600:
            return 'T'  # 分钟级
        elif total_seconds < 86400:
            return 'H'  # 小时级
        elif total_seconds < 604800:
            return 'D'  # 天级
        elif total_seconds < 2592000:
            return 'W'  # 周级
        elif total_seconds < 7776000:
            return 'M'  # 月级
        elif total_seconds < 31536000:
            return 'Q'  # 季度
        else:
            return 'Y'  # 年级


# 工具函数，供 Agent 调用
def load_time_series_data(
    file_path: str,
    date_column: Optional[str] = None,
    value_columns: Optional[list] = None,
    freq: Optional[str] = None
) -> str:
    """
    加载时间序列数据的工具函数
    
    参数:
        file_path: 文件路径
        date_column: 日期列名（可选）
        value_columns: 值列名列表（可选）
        freq: 时间频率（可选）
    
    返回:
        JSON 格式的加载结果
    """
    import json
    
    loader = TimeSeriesLoader()
    result = loader.load_data(file_path, date_column, value_columns, freq)
    
    if result['success']:
        # 将 DataFrame 转换为可序列化的格式
        data_summary = {
            'head': result['data'].head(10).to_dict(),
            'shape': list(result['data'].shape),
            'index_type': str(type(result['data'].index))
        }
        
        output = {
            'status': 'success',
            'message': f'成功加载 {result["metadata"]["num_observations"]} 条记录，{result["metadata"]["num_series"]} 个序列',
            'metadata': result['metadata'],
            'data_summary': data_summary
        }
    else:
        output = {
            'status': 'error',
            'message': result['error'],
            'metadata': None,
            'data_summary': None
        }
    
    return json.dumps(output, ensure_ascii=False, indent=2, default=str)


if __name__ == '__main__':
    # 测试代码
    print("时间序列加载器模块已就绪")
