"""
时间序列分析工具 - 数据预处理模块
支持缺失值处理、异常值检测、重采样、变换等操作
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, Any, List, Union
from scipy import stats


class TimeSeriesPreprocessor:
    """时间序列数据预处理器"""
    
    def __init__(self):
        pass
    
    def handle_missing_values(
        self,
        data: pd.DataFrame,
        method: str = 'interpolate',
        limit: Optional[int] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        处理缺失值
        
        参数:
            data: 输入数据
            method: 处理方法 ('drop', 'ffill', 'bfill', 'interpolate', 'mean', 'median', 'zero')
            limit: 最大连续填充数量
            **kwargs: 传递给插值方法的额外参数
            
        返回:
            包含处理后数据和统计信息的字典
        """
        try:
            original_missing = data.isna().sum().sum()
            
            if method == 'drop':
                result = data.dropna()
            elif method == 'ffill':
                result = data.fillna(method='ffill', limit=limit)
            elif method == 'bfill':
                result = data.fillna(method='bfill', limit=limit)
            elif method == 'interpolate':
                result = data.interpolate(method='time', limit=limit, **kwargs)
            elif method == 'mean':
                result = data.fillna(data.mean())
            elif method == 'median':
                result = data.fillna(data.median())
            elif method == 'zero':
                result = data.fillna(0)
            else:
                return {
                    'success': False,
                    'error': f'不支持的缺失值处理方法：{method}',
                    'data': None,
                    'statistics': None
                }
            
            remaining_missing = result.isna().sum().sum()
            
            statistics = {
                'original_missing_count': int(original_missing),
                'remaining_missing_count': int(remaining_missing),
                'method_used': method,
                'missing_by_column_before': data.isna().sum().to_dict(),
                'missing_by_column_after': result.isna().sum().to_dict()
            }
            
            return {
                'success': True,
                'error': None,
                'data': result,
                'statistics': statistics
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'处理缺失值时出错：{str(e)}',
                'data': None,
                'statistics': None
            }
    
    def detect_outliers(
        self,
        data: pd.DataFrame,
        method: str = 'iqr',
        threshold: float = 1.5,
        columns: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        检测异常值
        
        参数:
            data: 输入数据
            method: 检测方法 ('iqr', 'zscore', 'mad')
            threshold: 阈值
            columns: 要检测的列，None 表示所有列
            
        返回:
            包含异常值信息的字典
        """
        try:
            if columns is None:
                columns = data.columns.tolist()
            
            outlier_info = {}
            outlier_mask = pd.DataFrame(False, index=data.index, columns=columns)
            
            for col in columns:
                if col not in data.columns:
                    continue
                    
                series = data[col].dropna()
                
                if method == 'iqr':
                    Q1 = series.quantile(0.25)
                    Q3 = series.quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - threshold * IQR
                    upper_bound = Q3 + threshold * IQR
                    mask = (data[col] < lower_bound) | (data[col] > upper_bound)
                    
                elif method == 'zscore':
                    mean = series.mean()
                    std = series.std()
                    if std == 0:
                        mask = pd.Series(False, index=data.index)
                    else:
                        z_scores = np.abs((data[col] - mean) / std)
                        mask = z_scores > threshold
                        
                elif method == 'mad':
                    median = series.median()
                    mad = np.median(np.abs(series - median))
                    if mad == 0:
                        mask = pd.Series(False, index=data.index)
                    else:
                        modified_z_scores = 0.6745 * np.abs(data[col] - median) / mad
                        mask = modified_z_scores > threshold
                else:
                    return {
                        'success': False,
                        'error': f'不支持的异常值检测方法：{method}',
                        'outlier_info': None,
                        'outlier_mask': None
                    }
                
                outlier_mask[col] = mask
                outlier_info[col] = {
                    'num_outliers': int(mask.sum()),
                    'outlier_indices': data.index[mask].tolist(),
                    'outlier_values': data.loc[mask, col].tolist()
                }
            
            total_outliers = int(outlier_mask.any(axis=1).sum())
            
            return {
                'success': True,
                'error': None,
                'outlier_info': outlier_info,
                'outlier_mask': outlier_mask,
                'summary': {
                    'total_outliers': total_outliers,
                    'outlier_percentage': round(total_outliers / len(data) * 100, 2) if len(data) > 0 else 0,
                    'method_used': method,
                    'threshold_used': threshold
                }
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'检测异常值时出错：{str(e)}',
                'outlier_info': None,
                'outlier_mask': None,
                'summary': None
            }
    
    def remove_outliers(
        self,
        data: pd.DataFrame,
        method: str = 'iqr',
        threshold: float = 1.5,
        replacement: str = 'nan'
    ) -> Dict[str, Any]:
        """
        移除或替换异常值
        
        参数:
            data: 输入数据
            method: 检测方法 ('iqr', 'zscore', 'mad')
            threshold: 阈值
            replacement: 替换方法 ('nan', 'mean', 'median', 'interpolate', 'clip')
            
        返回:
            包含处理后数据的字典
        """
        # 先检测异常值
        detection_result = self.detect_outliers(data, method, threshold)
        
        if not detection_result['success']:
            return detection_result
        
        outlier_mask = detection_result['outlier_mask']
        result = data.copy()
        
        for col in result.columns:
            if replacement == 'nan':
                result.loc[outlier_mask[col], col] = np.nan
            elif replacement == 'mean':
                mean_val = result.loc[~outlier_mask[col], col].mean()
                result.loc[outlier_mask[col], col] = mean_val
            elif replacement == 'median':
                median_val = result.loc[~outlier_mask[col], col].median()
                result.loc[outlier_mask[col], col] = median_val
            elif replacement == 'interpolate':
                result.loc[outlier_mask[col], col] = np.nan
                result[col] = result[col].interpolate(method='time')
            elif replacement == 'clip':
                if method == 'iqr':
                    series = data[col].dropna()
                    Q1 = series.quantile(0.25)
                    Q3 = series.quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - threshold * IQR
                    upper_bound = Q3 + threshold * IQR
                    result[col] = result[col].clip(lower_bound, upper_bound)
        
        return {
            'success': True,
            'error': None,
            'data': result,
            'detection_summary': detection_result['summary'],
            'replacement_method': replacement
        }
    
    def resample(
        self,
        data: pd.DataFrame,
        freq: str,
        method: str = 'mean',
        **kwargs
    ) -> Dict[str, Any]:
        """
        重采样时间序列
        
        参数:
            data: 输入数据（必须有 DatetimeIndex）
            freq: 目标频率 ('D', 'H', 'W', 'M', 'Q', 'Y' 等)
            method: 聚合方法 ('mean', 'sum', 'first', 'last', 'min', 'max', 'ohlc')
            **kwargs: 传递给 resample 的额外参数
            
        返回:
            包含重采样后数据的字典
        """
        try:
            if not isinstance(data.index, pd.DatetimeIndex):
                return {
                    'success': False,
                    'error': '数据必须有 DatetimeIndex 才能进行重采样',
                    'data': None,
                    'statistics': None
                }
            
            if method == 'mean':
                result = data.resample(freq, **kwargs).mean()
            elif method == 'sum':
                result = data.resample(freq, **kwargs).sum()
            elif method == 'first':
                result = data.resample(freq, **kwargs).first()
            elif method == 'last':
                result = data.resample(freq, **kwargs).last()
            elif method == 'min':
                result = data.resample(freq, **kwargs).min()
            elif method == 'max':
                result = data.resample(freq, **kwargs).max()
            elif method == 'ohlc':
                result = data.resample(freq, **kwargs).ohlc()
            elif method == 'asfreq':
                result = data.asfreq(freq, **kwargs)
            else:
                return {
                    'success': False,
                    'error': f'不支持的聚合方法：{method}',
                    'data': None,
                    'statistics': None
                }
            
            statistics = {
                'original_length': len(data),
                'resampled_length': len(result),
                'original_freq': pd.infer_freq(data.index) or 'unknown',
                'target_freq': freq,
                'method_used': method,
                'missing_after_resample': result.isna().sum().to_dict()
            }
            
            return {
                'success': True,
                'error': None,
                'data': result,
                'statistics': statistics
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'重采样时出错：{str(e)}',
                'data': None,
                'statistics': None
            }
    
    def transform(
        self,
        data: pd.DataFrame,
        transformation: str = 'log',
        columns: Optional[List[str]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        对时间序列进行变换
        
        参数:
            data: 输入数据
            transformation: 变换类型 ('log', 'sqrt', 'boxcox', 'diff', 'log_diff', 'percent_change')
            columns: 要变换的列，None 表示所有列
            **kwargs: 传递给变换函数的额外参数
            
        返回:
            包含变换后数据的字典
        """
        try:
            if columns is None:
                columns = data.columns.tolist()
            
            result = data.copy()
            
            for col in columns:
                if col not in result.columns:
                    continue
                
                if transformation == 'log':
                    # 处理非正值
                    min_val = result[col].min()
                    if min_val <= 0:
                        shift = abs(min_val) + 1
                        result[col] = np.log(result[col] + shift)
                    else:
                        result[col] = np.log(result[col])
                        
                elif transformation == 'sqrt':
                    min_val = result[col].min()
                    if min_val < 0:
                        shift = abs(min_val)
                        result[col] = np.sqrt(result[col] + shift)
                    else:
                        result[col] = np.sqrt(result[col])
                        
                elif transformation == 'boxcox':
                    # Box-Cox 变换需要正值
                    series = result[col].dropna()
                    if (series > 0).all():
                        transformed, lambda_param = stats.boxcox(series)
                        result.loc[series.index, col] = transformed
                    else:
                        min_val = series.min()
                        if min_val <= 0:
                            shift = abs(min_val) + 1
                            shifted = series + shift
                            transformed, lambda_param = stats.boxcox(shifted)
                            result.loc[series.index, col] = transformed
                            
                elif transformation == 'diff':
                    order = kwargs.get('order', 1)
                    result[col] = result[col].diff(order)
                    
                elif transformation == 'log_diff':
                    min_val = result[col].min()
                    if min_val <= 0:
                        shift = abs(min_val) + 1
                        result[col] = np.log(result[col] + shift).diff()
                    else:
                        result[col] = np.log(result[col]).diff()
                        
                elif transformation == 'percent_change':
                    periods = kwargs.get('periods', 1)
                    result[col] = result[col].pct_change(periods)
                    
                else:
                    return {
                        'success': False,
                        'error': f'不支持的变换类型：{transformation}',
                        'data': None,
                        'statistics': None
                    }
            
            statistics = {
                'transformation_type': transformation,
                'columns_transformed': columns,
                'original_stats': {col: {'mean': float(data[col].mean()), 
                                         'std': float(data[col].std())} 
                                  for col in columns if col in data.columns},
                'transformed_stats': {col: {'mean': float(result[col].mean()), 
                                            'std': float(result[col].std())} 
                                     for col in columns if col in result.columns}
            }
            
            return {
                'success': True,
                'error': None,
                'data': result,
                'statistics': statistics
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'变换时出错：{str(e)}',
                'data': None,
                'statistics': None
            }


# 工具函数，供 Agent 调用
def preprocess_time_series(
    data_json: str,
    operation: str,
    **kwargs
) -> str:
    """
    预处理时间序列数据的工具函数
    
    参数:
        data_json: JSON 格式的 DataFrame 数据
        operation: 操作类型 ('handle_missing', 'detect_outliers', 'remove_outliers', 'resample', 'transform')
        **kwargs: 操作的具体参数
    
    返回:
        JSON 格式的处理结果
    """
    import json
    
    try:
        # 解析输入数据
        data_dict = json.loads(data_json)
        data = pd.DataFrame(data_dict['data'])
        if 'index' in data_dict and data_dict['index']:
            data.index = pd.to_datetime(data_dict['index'])
        
        preprocessor = TimeSeriesPreprocessor()
        
        if operation == 'handle_missing':
            result = preprocessor.handle_missing_values(data, **kwargs)
        elif operation == 'detect_outliers':
            result = preprocessor.detect_outliers(data, **kwargs)
            # 移除 outlier_mask（不可序列化）
            if result['success']:
                result.pop('outlier_mask', None)
        elif operation == 'remove_outliers':
            result = preprocessor.remove_outliers(data, **kwargs)
        elif operation == 'resample':
            result = preprocessor.resample(data, **kwargs)
        elif operation == 'transform':
            result = preprocessor.transform(data, **kwargs)
        else:
            return json.dumps({
                'status': 'error',
                'message': f'不支持的操作类型：{operation}'
            }, ensure_ascii=False, indent=2)
        
        if result['success']:
            # 将 DataFrame 转换为可序列化的格式
            output = {
                'status': 'success',
                'message': f'成功执行 {operation} 操作',
                'data': {
                    'data': result['data'].head(20).to_dict(),
                    'shape': list(result['data'].shape)
                },
                'statistics': result.get('statistics') or result.get('summary') or result.get('detection_summary')
            }
        else:
            output = {
                'status': 'error',
                'message': result['error'],
                'data': None,
                'statistics': None
            }
        
        return json.dumps(output, ensure_ascii=False, indent=2, default=str)
        
    except Exception as e:
        return json.dumps({
            'status': 'error',
            'message': f'预处理时出错：{str(e)}'
        }, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    print("时间序列预处理器模块已就绪")
