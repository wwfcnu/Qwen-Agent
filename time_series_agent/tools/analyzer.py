"""
时间序列分析工具 - 统计分析模块
支持平稳性检验、白噪声检验、正态性检验等
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, Any, List, Union
from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from scipy.stats import shapiro, anderson, jarque_bera, normaltest


class TimeSeriesAnalyzer:
    """时间序列统计分析器"""
    
    def __init__(self):
        pass
    
    def test_stationarity_adf(
        self,
        data: pd.Series,
        max_lags: Optional[int] = None,
        regression: str = 'c'
    ) -> Dict[str, Any]:
        """
        ADF 单位根检验（Augmented Dickey-Fuller Test）
        
        参数:
            data: 单变量时间序列
            max_lags: 最大滞后阶数，None 表示自动选择
            regression: 回归类型 ('c' 常数项，'ct' 常数项 + 趋势项，'ctt' 常数项 + 趋势项 + 趋势平方，'n' 无)
            
        返回:
            包含检验结果的字典
        """
        try:
            if not isinstance(data, pd.Series):
                if isinstance(data, pd.DataFrame):
                    if len(data.columns) > 1:
                        return {
                            'success': False,
                            'error': 'ADF 检验只能用于单变量序列',
                            'result': None,
                            'interpretation': None
                        }
                    data = data.iloc[:, 0]
                else:
                    return {
                        'success': False,
                        'error': '输入必须是 Series 或单列 DataFrame',
                        'result': None,
                        'interpretation': None
                    }
            
            # 去除 NaN
            data_clean = data.dropna()
            
            if len(data_clean) < 10:
                return {
                    'success': False,
                    'error': '数据点太少，无法进行 ADF 检验',
                    'result': None,
                    'interpretation': None
                }
            
            # 执行 ADF 检验
            result = adfuller(data_clean, maxlag=max_lags, regression=regression, autolag='AIC')
            
            adf_stat = result[0]
            p_value = result[1]
            critical_values = result[4]
            n_used = result[3]
            
            # 解释结果
            alpha = 0.05
            is_stationary = p_value < alpha
            
            interpretation = {
                'is_stationary': is_stationary,
                'confidence_level': f"{(1-alpha)*100}%",
                'summary': f"ADF 统计量 = {adf_stat:.4f}, p 值 = {p_value:.4f}",
                'conclusion': "拒绝原假设，序列是平稳的" if is_stationary else "不能拒绝原假设，序列是非平稳的",
                'recommendation': "可以直接建模" if is_stationary else "建议进行差分处理使序列平稳"
            }
            
            return {
                'success': True,
                'error': None,
                'result': {
                    'adf_statistic': float(adf_stat),
                    'p_value': float(p_value),
                    'critical_values': {k: float(v) for k, v in critical_values.items()},
                    'n_observations': int(n_used),
                    'max_lags_used': max_lags
                },
                'interpretation': interpretation
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'ADF 检验出错：{str(e)}',
                'result': None,
                'interpretation': None
            }
    
    def test_stationarity_kpss(
        self,
        data: pd.Series,
        regression: str = 'c',
        nlags: Optional[str] = 'auto'
    ) -> Dict[str, Any]:
        """
        KPSS 平稳性检验（Kwiatkowski-Phillips-Schmidt-Shin Test）
        
        参数:
            data: 单变量时间序列
            regression: 回归类型 ('c' 常数项，'ct' 常数项 + 趋势项)
            nlags: 滞后阶数 ('auto' 自动选择，或整数)
            
        返回:
            包含检验结果的字典
        """
        try:
            if not isinstance(data, pd.Series):
                if isinstance(data, pd.DataFrame):
                    if len(data.columns) > 1:
                        return {
                            'success': False,
                            'error': 'KPSS 检验只能用于单变量序列',
                            'result': None,
                            'interpretation': None
                        }
                    data = data.iloc[:, 0]
                else:
                    return {
                        'success': False,
                        'error': '输入必须是 Series 或单列 DataFrame',
                        'result': None,
                        'interpretation': None
                    }
            
            # 去除 NaN
            data_clean = data.dropna()
            
            if len(data_clean) < 10:
                return {
                    'success': False,
                    'error': '数据点太少，无法进行 KPSS 检验',
                    'result': None,
                    'interpretation': None
                }
            
            # 执行 KPSS 检验
            result = kpss(data_clean, regression=regression, nlags=nlags)
            
            kpss_stat = result[0]
            p_value = result[1]
            critical_values = result[3]
            
            # 解释结果（KPSS 的原假设是平稳的）
            alpha = 0.05
            is_stationary = p_value > alpha
            
            interpretation = {
                'is_stationary': is_stationary,
                'confidence_level': f"{(1-alpha)*100}%",
                'summary': f"KPSS 统计量 = {kpss_stat:.4f}, p 值 = {p_value:.4f}",
                'conclusion': "不能拒绝原假设，序列是平稳的" if is_stationary else "拒绝原假设，序列是非平稳的",
                'recommendation': "可以直接建模" if is_stationary else "建议进行差分处理使序列平稳"
            }
            
            return {
                'success': True,
                'error': None,
                'result': {
                    'kpss_statistic': float(kpss_stat),
                    'p_value': float(p_value),
                    'critical_values': {k: float(v) for k, v in critical_values.items()},
                    'regression_type': regression,
                    'lags_used': nlags
                },
                'interpretation': interpretation
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'KPSS 检验出错：{str(e)}',
                'result': None,
                'interpretation': None
            }
    
    def test_white_noise(
        self,
        data: pd.Series,
        lags: Optional[int] = None,
        boxpierce: bool = False
    ) -> Dict[str, Any]:
        """
        Ljung-Box 白噪声检验
        
        参数:
            data: 单变量时间序列
            lags: 滞后阶数，None 表示自动选择
            boxpierce: 是否使用 Box-Pierce 检验（默认使用 Ljung-Box）
            
        返回:
            包含检验结果的字典
        """
        try:
            if not isinstance(data, pd.Series):
                if isinstance(data, pd.DataFrame):
                    if len(data.columns) > 1:
                        return {
                            'success': False,
                            'error': '白噪声检验只能用于单变量序列',
                            'result': None,
                            'interpretation': None
                        }
                    data = data.iloc[:, 0]
                else:
                    return {
                        'success': False,
                        'error': '输入必须是 Series 或单列 DataFrame',
                        'result': None,
                        'interpretation': None
                    }
            
            # 去除 NaN
            data_clean = data.dropna()
            
            if len(data_clean) < 10:
                return {
                    'success': False,
                    'error': '数据点太少，无法进行白噪声检验',
                    'result': None,
                    'interpretation': None
                }
            
            # 自动选择 lags
            if lags is None:
                lags = min(20, len(data_clean) // 5)
            
            # 执行 Ljung-Box 检验
            result = acorr_ljungbox(data_clean, lags=[lags], return_df=True)
            
            lb_stat = result['lb_stat'].values[0]
            p_value = result['lb_pvalue'].values[0]
            
            # 解释结果
            alpha = 0.05
            is_white_noise = p_value > alpha
            
            interpretation = {
                'is_white_noise': is_white_noise,
                'confidence_level': f"{(1-alpha)*100}%",
                'summary': f"Ljung-Box 统计量 = {lb_stat:.4f}, p 值 = {p_value:.4f}",
                'conclusion': "不能拒绝原假设，序列是白噪声" if is_white_noise else "拒绝原假设，序列不是白噪声",
                'recommendation': "序列没有预测价值" if is_white_noise else "序列存在自相关，可以建模预测"
            }
            
            return {
                'success': True,
                'error': None,
                'result': {
                    'ljung_box_statistic': float(lb_stat),
                    'p_value': float(p_value),
                    'lags_tested': lags,
                    'test_type': 'Box-Pierce' if boxpierce else 'Ljung-Box'
                },
                'interpretation': interpretation
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'白噪声检验出错：{str(e)}',
                'result': None,
                'interpretation': None
            }
    
    def test_normality(
        self,
        data: pd.Series,
        method: str = 'all'
    ) -> Dict[str, Any]:
        """
        正态性检验
        
        参数:
            data: 单变量时间序列
            method: 检验方法 ('shapiro', 'anderson', 'jarque_bera', 'd_agostino', 'all')
            
        返回:
            包含检验结果的字典
        """
        try:
            if not isinstance(data, pd.Series):
                if isinstance(data, pd.DataFrame):
                    if len(data.columns) > 1:
                        return {
                            'success': False,
                            'error': '正态性检验只能用于单变量序列',
                            'result': None,
                            'interpretation': None
                        }
                    data = data.iloc[:, 0]
                else:
                    return {
                        'success': False,
                        'error': '输入必须是 Series 或单列 DataFrame',
                        'result': None,
                        'interpretation': None
                    }
            
            # 去除 NaN
            data_clean = data.dropna()
            
            if len(data_clean) < 10:
                return {
                    'success': False,
                    'error': '数据点太少，无法进行正态性检验',
                    'result': None,
                    'interpretation': None
                }
            
            results = {}
            interpretations = {}
            
            alpha = 0.05
            
            # Shapiro-Wilk 检验（适合小样本）
            if method in ['shapiro', 'all']:
                if len(data_clean) <= 5000:
                    stat, p_value = shapiro(data_clean)
                    is_normal = p_value > alpha
                    results['shapiro'] = {
                        'statistic': float(stat),
                        'p_value': float(p_value)
                    }
                    interpretations['shapiro'] = {
                        'is_normal': is_normal,
                        'conclusion': "不能拒绝原假设，数据服从正态分布" if is_normal else "拒绝原假设，数据不服从正态分布"
                    }
                else:
                    interpretations['shapiro'] = {'note': '样本量超过 5000，跳过 Shapiro 检验'}
            
            # Anderson-Darling 检验
            if method in ['anderson', 'all']:
                result = anderson(data_clean)
                # 找到临界值中对应 alpha=0.05 的
                critical_idx = np.argmin(np.abs(np.array([0.15, 0.10, 0.05, 0.025, 0.01]) - 0.05))
                critical_value = result.critical_values[critical_idx]
                is_normal = result.statistic < critical_value
                results['anderson'] = {
                    'statistic': float(result.statistic),
                    'critical_value_at_5%': float(critical_value),
                    'significance_levels': list(result.significance_level)
                }
                interpretations['anderson'] = {
                    'is_normal': is_normal,
                    'conclusion': "不能拒绝原假设，数据服从正态分布" if is_normal else "拒绝原假设，数据不服从正态分布"
                }
            
            # Jarque-Bera 检验（适合大样本）
            if method in ['jarque_bera', 'all']:
                stat, p_value, _, _ = jarque_bera(data_clean)
                is_normal = p_value > alpha
                results['jarque_bera'] = {
                    'statistic': float(stat),
                    'p_value': float(p_value)
                }
                interpretations['jarque_bera'] = {
                    'is_normal': is_normal,
                    'conclusion': "不能拒绝原假设，数据服从正态分布" if is_normal else "拒绝原假设，数据不服从正态分布"
                }
            
            # D'Agostino's K^2 检验
            if method in ['d_agostino', 'all']:
                stat, p_value = normaltest(data_clean)
                is_normal = p_value > alpha
                results['d_agostino'] = {
                    'statistic': float(stat),
                    'p_value': float(p_value)
                }
                interpretations['d_agostino'] = {
                    'is_normal': is_normal,
                    'conclusion': "不能拒绝原假设，数据服从正态分布" if is_normal else "拒绝原假设，数据不服从正态分布"
                }
            
            # 综合判断
            normal_count = sum(1 for interp in interpretations.values() 
                             if isinstance(interp, dict) and interp.get('is_normal', False))
            total_tests = sum(1 for interp in interpretations.values() 
                            if isinstance(interp, dict) and 'is_normal' in interp)
            
            overall_is_normal = normal_count >= total_tests / 2 if total_tests > 0 else None
            
            return {
                'success': True,
                'error': None,
                'result': results,
                'interpretations': interpretations,
                'summary': {
                    'overall_is_normal': overall_is_normal,
                    'tests_performed': list(results.keys()),
                    'normal_tests_count': normal_count,
                    'total_tests': total_tests
                }
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'正态性检验出错：{str(e)}',
                'result': None,
                'interpretations': None,
                'summary': None
            }
    
    def comprehensive_analysis(
        self,
        data: pd.Series,
        column_name: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        综合统计分析（包括所有检验）
        
        参数:
            data: 单变量时间序列
            column_name: 列名（用于报告）
            
        返回:
            包含综合分析结果的字典
        """
        try:
            if not isinstance(data, pd.Series):
                if isinstance(data, pd.DataFrame):
                    if len(data.columns) > 1:
                        return {
                            'success': False,
                            'error': '综合分析只能用于单变量序列',
                            'results': None,
                            'summary': None
                        }
                    data = data.iloc[:, 0]
                else:
                    return {
                        'success': False,
                        'error': '输入必须是 Series 或单列 DataFrame',
                        'results': None,
                        'summary': None
                    }
            
            # 执行所有检验
            adf_result = self.test_stationarity_adf(data)
            kpss_result = self.test_stationarity_kpss(data)
            white_noise_result = self.test_white_noise(data)
            normality_result = self.test_normality(data, method='all')
            
            # 综合判断
            is_stationary = (adf_result.get('interpretation', {}).get('is_stationary', False) or
                           kpss_result.get('interpretation', {}).get('is_stationary', False))
            is_white_noise = white_noise_result.get('interpretation', {}).get('is_white_noise', False)
            is_normal = normality_result.get('summary', {}).get('overall_is_normal', None)
            
            # 建模建议
            recommendations = []
            if not is_stationary:
                recommendations.append("序列非平稳，建议进行差分处理")
            if is_white_noise:
                recommendations.append("序列是白噪声，可能没有预测价值")
            else:
                recommendations.append("序列存在可预测的模式")
            if is_normal is False:
                recommendations.append("残差可能不服从正态分布，考虑变换或使用稳健方法")
            
            summary = {
                'column_name': column_name or 'unknown',
                'data_points': len(data.dropna()),
                'is_stationary': is_stationary,
                'is_white_noise': is_white_noise,
                'is_normal': is_normal,
                'modeling_recommendations': recommendations,
                'suitable_for_arima': is_stationary and not is_white_noise,
                'may_need_transformation': is_normal is False
            }
            
            return {
                'success': True,
                'error': None,
                'results': {
                    'adf_test': adf_result,
                    'kpss_test': kpss_result,
                    'white_noise_test': white_noise_result,
                    'normality_test': normality_result
                },
                'summary': summary
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'综合分析出错：{str(e)}',
                'results': None,
                'summary': None
            }


# 工具函数，供 Agent 调用
def analyze_time_series(
    data_json: str,
    analysis_type: str,
    **kwargs
) -> str:
    """
    分析时间序列数据的工具函数
    
    参数:
        data_json: JSON 格式的 DataFrame 数据
        analysis_type: 分析类型 ('adf', 'kpss', 'white_noise', 'normality', 'comprehensive')
        **kwargs: 分析的具体参数
    
    返回:
        JSON 格式的分析结果
    """
    import json
    
    try:
        # 解析输入数据
        data_dict = json.loads(data_json)
        data = pd.DataFrame(data_dict['data'])
        if 'index' in data_dict and data_dict['index']:
            data.index = pd.to_datetime(data_dict['index'])
        
        analyzer = TimeSeriesAnalyzer()
        
        # 获取要分析的列
        column = kwargs.pop('column', None)
        if column:
            data_series = data[column]
        else:
            data_series = data.iloc[:, 0]
        
        if analysis_type == 'adf':
            result = analyzer.test_stationarity_adf(data_series, **kwargs)
        elif analysis_type == 'kpss':
            result = analyzer.test_stationarity_kpss(data_series, **kwargs)
        elif analysis_type == 'white_noise':
            result = analyzer.test_white_noise(data_series, **kwargs)
        elif analysis_type == 'normality':
            result = analyzer.test_normality(data_series, **kwargs)
        elif analysis_type == 'comprehensive':
            result = analyzer.comprehensive_analysis(data_series, column_name=column)
        else:
            return json.dumps({
                'status': 'error',
                'message': f'不支持的分析类型：{analysis_type}'
            }, ensure_ascii=False, indent=2)
        
        if result['success']:
            output = {
                'status': 'success',
                'message': f'成功完成 {analysis_type} 分析',
                'result': result.get('result') or result.get('results'),
                'interpretation': result.get('interpretation') or result.get('interpretations') or result.get('summary')
            }
        else:
            output = {
                'status': 'error',
                'message': result['error'],
                'result': None,
                'interpretation': None
            }
        
        return json.dumps(output, ensure_ascii=False, indent=2, default=str)
        
    except Exception as e:
        return json.dumps({
            'status': 'error',
            'message': f'分析时出错：{str(e)}'
        }, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    print("时间序列分析器模块已就绪")
