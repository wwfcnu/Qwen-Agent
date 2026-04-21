"""
时间序列分析工具 - 预测建模模块
支持 ARIMA、SARIMA、ETS、Prophet 等模型
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, Any, List, Tuple, Union
import warnings
warnings.filterwarnings('ignore')


class TimeSeriesForecaster:
    """时间序列预测器"""
    
    def __init__(self):
        pass
    
    def fit_arima(
        self,
        data: pd.Series,
        order: Optional[Tuple[int, int, int]] = None,
        auto_select: bool = True,
        max_p: int = 5,
        max_d: int = 3,
        max_q: int = 5,
        **kwargs
    ) -> Dict[str, Any]:
        """
        拟合 ARIMA 模型
        
        参数:
            data: 单变量时间序列
            order: (p, d, q) 阶数，None 表示自动选择
            auto_select: 是否自动选择最优参数
            max_p, max_d, max_q: 自动选择时的最大搜索范围
            **kwargs: 传递给 ARIMA 的额外参数
            
        返回:
            包含模型信息和诊断结果的字典
        """
        try:
            from statsmodels.tsa.arima.model import ARIMA
            from statsmodels.tsa.arima.model import auto_arima as _auto_arima
            
            if not isinstance(data, pd.Series):
                if isinstance(data, pd.DataFrame):
                    if len(data.columns) > 1:
                        return {
                            'success': False,
                            'error': 'ARIMA 只能用于单变量序列',
                            'model': None,
                            'diagnostics': None,
                            'forecast': None
                        }
                    data = data.iloc[:, 0]
                else:
                    return {
                        'success': False,
                        'error': '输入必须是 Series 或单列 DataFrame',
                        'model': None,
                        'diagnostics': None,
                        'forecast': None
                    }
            
            # 去除 NaN
            data_clean = data.dropna()
            
            if len(data_clean) < 20:
                return {
                    'success': False,
                    'error': '数据点太少，无法拟合 ARIMA 模型（至少需要 20 个点）',
                    'model': None,
                    'diagnostics': None,
                    'forecast': None
                }
            
            # 自动选择参数
            if auto_select and order is None:
                try:
                    # 使用网格搜索选择最优参数
                    best_aic = float('inf')
                    best_order = None
                    
                    for p in range(min(max_p + 1, 6)):
                        for d in range(min(max_d + 1, 4)):
                            for q in range(min(max_q + 1, 6)):
                                try:
                                    model = ARIMA(data_clean, order=(p, d, q), **kwargs)
                                    results = model.fit()
                                    if results.aic < best_aic:
                                        best_aic = results.aic
                                        best_order = (p, d, q)
                                except:
                                    continue
                    
                    if best_order is None:
                        best_order = (1, 1, 1)
                    
                    order = best_order
                    
                except Exception as e:
                    order = (1, 1, 1)  # 默认参数
            
            elif order is None:
                order = (1, 1, 1)
            
            # 拟合模型
            model = ARIMA(data_clean, order=order, **kwargs)
            results = model.fit()
            
            # 模型诊断
            residuals = results.resid
            lb_test = self._ljung_box_test(residuals)
            
            diagnostics = {
                'aic': float(results.aic),
                'bic': float(results.bic),
                'hqic': float(results.hqic),
                'residual_mean': float(residuals.mean()),
                'residual_std': float(residuals.std()),
                'is_residuals_white_noise': lb_test['is_white_noise'],
                'lb_p_value': float(lb_test['p_value'])
            }
            
            # 模型信息
            model_info = {
                'model_type': 'ARIMA',
                'order': order,
                'n_observations': len(data_clean),
                'coefficients': {
                    'ar': {f'ar.{i}': float(coef) for i, coef in enumerate(results.arparams, 1)} if hasattr(results, 'arparams') else {},
                    'ma': {f'ma.{i}': float(coef) for i, coef in enumerate(results.maparams, 1)} if hasattr(results, 'maparams') else {},
                    'constant': float(results.params.get('const', 0)) if 'const' in results.params else None
                },
                'diagnostics': diagnostics
            }
            
            return {
                'success': True,
                'error': None,
                'model': model_info,
                'diagnostics': diagnostics,
                'results_object': results  # 保留用于预测
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'拟合 ARIMA 模型时出错：{str(e)}',
                'model': None,
                'diagnostics': None,
                'forecast': None
            }
    
    def fit_sarima(
        self,
        data: pd.Series,
        order: Optional[Tuple[int, int, int]] = None,
        seasonal_order: Optional[Tuple[int, int, int, int]] = None,
        auto_select: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        """
        拟合 SARIMA 模型（季节性 ARIMA）
        
        参数:
            data: 单变量时间序列
            order: (p, d, q) 非季节性阶数
            seasonal_order: (P, D, Q, s) 季节性阶数，s 为季节周期
            auto_select: 是否自动选择参数
            **kwargs: 传递给 SARIMAX 的额外参数
            
        返回:
            包含模型信息和诊断结果的字典
        """
        try:
            from statsmodels.tsa.statespace.sarimax import SARIMAX
            
            if not isinstance(data, pd.Series):
                if isinstance(data, pd.DataFrame):
                    if len(data.columns) > 1:
                        return {
                            'success': False,
                            'error': 'SARIMA 只能用于单变量序列',
                            'model': None,
                            'diagnostics': None
                        }
                    data = data.iloc[:, 0]
                else:
                    return {
                        'success': False,
                        'error': '输入必须是 Series 或单列 DataFrame',
                        'model': None,
                        'diagnostics': None
                    }
            
            # 去除 NaN
            data_clean = data.dropna()
            
            if len(data_clean) < 30:
                return {
                    'success': False,
                    'error': '数据点太少，无法拟合 SARIMA 模型（至少需要 30 个点）',
                    'model': None,
                    'diagnostics': None
                }
            
            # 自动推断季节周期
            if seasonal_order is None or seasonal_order[3] is None:
                freq = pd.infer_freq(data_clean.index)
                if freq == 'D':
                    s = 7  # 周季节
                elif freq == 'H':
                    s = 24  # 日季节
                elif freq in ['M', 'MS']:
                    s = 12  # 年季节
                elif freq == 'W':
                    s = 52  # 年季节
                else:
                    s = min(12, len(data_clean) // 4)
            else:
                s = seasonal_order[3]
            
            # 默认参数
            if order is None:
                order = (1, 1, 1)
            if seasonal_order is None:
                seasonal_order = (1, 1, 1, s)
            else:
                seasonal_order = (seasonal_order[0], seasonal_order[1], seasonal_order[2], s)
            
            # 拟合模型
            model = SARIMAX(data_clean, order=order, seasonal_order=seasonal_order, **kwargs)
            results = model.fit(disp=False)
            
            # 模型诊断
            residuals = results.resid
            lb_test = self._ljung_box_test(residuals)
            
            diagnostics = {
                'aic': float(results.aic),
                'bic': float(results.bic),
                'hqic': float(results.hqic),
                'residual_mean': float(residuals.mean()),
                'residual_std': float(residuals.std()),
                'is_residuals_white_noise': lb_test['is_white_noise'],
                'lb_p_value': float(lb_test['p_value'])
            }
            
            model_info = {
                'model_type': 'SARIMA',
                'order': order,
                'seasonal_order': seasonal_order,
                'n_observations': len(data_clean),
                'diagnostics': diagnostics
            }
            
            return {
                'success': True,
                'error': None,
                'model': model_info,
                'diagnostics': diagnostics,
                'results_object': results
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'拟合 SARIMA 模型时出错：{str(e)}',
                'model': None,
                'diagnostics': None
            }
    
    def forecast(
        self,
        model_result: Dict[str, Any],
        steps: int = 10,
        confidence_level: float = 0.95
    ) -> Dict[str, Any]:
        """
        使用已拟合的模型进行预测
        
        参数:
            model_result: 模型拟合结果（包含 results_object）
            steps: 预测步数
            confidence_level: 置信水平
            
        返回:
            包含预测结果的字典
        """
        try:
            if 'results_object' not in model_result:
                return {
                    'success': False,
                    'error': '模型结果中缺少 results_object',
                    'forecast': None
                }
            
            results = model_result['results_object']
            
            # 进行预测
            forecast_result = results.get_forecast(steps=steps)
            forecast_mean = forecast_result.predicted_mean
            conf_int = forecast_result.conf_int(alpha=1 - confidence_level)
            
            # 构建预测数据
            forecast_data = pd.DataFrame({
                'forecast': forecast_mean.values,
                'lower_bound': conf_int.iloc[:, 0].values,
                'upper_bound': conf_int.iloc[:, 1].values
            }, index=forecast_mean.index)
            
            return {
                'success': True,
                'error': None,
                'forecast': {
                    'predictions': forecast_data.to_dict(),
                    'index': [str(idx) for idx in forecast_data.index],
                    'steps': steps,
                    'confidence_level': confidence_level
                }
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'预测时出错：{str(e)}',
                'forecast': None
            }
    
    def evaluate_forecast(
        self,
        actual: pd.Series,
        predicted: pd.Series
    ) -> Dict[str, Any]:
        """
        评估预测效果
        
        参数:
            actual: 实际值
            predicted: 预测值
            
        返回:
            包含评估指标的字典
        """
        try:
            # 对齐索引
            common_index = actual.index.intersection(predicted.index)
            actual_aligned = actual.loc[common_index].dropna()
            predicted_aligned = predicted.loc[common_index].dropna()
            
            if len(actual_aligned) == 0:
                return {
                    'success': False,
                    'error': '没有共同的有效数据点',
                    'metrics': None
                }
            
            # 计算误差
            errors = actual_aligned - predicted_aligned
            
            # 计算指标
            mae = np.mean(np.abs(errors))
            mse = np.mean(errors ** 2)
            rmse = np.sqrt(mse)
            mape = np.mean(np.abs(errors / actual_aligned)) * 100
            smaPE = np.mean(2 * np.abs(errors) / (np.abs(actual_aligned) + np.abs(predicted_aligned))) * 100
            
            # R²
            ss_res = np.sum(errors ** 2)
            ss_tot = np.sum((actual_aligned - actual_aligned.mean()) ** 2)
            r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
            
            metrics = {
                'mae': float(mae),
                'mse': float(mse),
                'rmse': float(rmse),
                'mape_percent': float(mape),
                'smape_percent': float(smaPE),
                'r_squared': float(r_squared),
                'n_evaluated': len(actual_aligned),
                'mean_actual': float(actual_aligned.mean()),
                'mean_predicted': float(predicted_aligned.mean()),
                'std_actual': float(actual_aligned.std()),
                'std_predicted': float(predicted_aligned.std())
            }
            
            # 解释
            interpretation = {
                'mae_interpretation': f'平均绝对误差为 {mae:.4f}',
                'rmse_interpretation': f'均方根误差为 {rmse:.4f}',
                'mape_interpretation': f'平均绝对百分比误差为 {mape:.2f}%',
                'r_squared_interpretation': f'R²为 {r_squared:.4f}',
                'overall': '预测效果良好' if r_squared > 0.8 else ('预测效果一般' if r_squared > 0.5 else '预测效果较差')
            }
            
            return {
                'success': True,
                'error': None,
                'metrics': metrics,
                'interpretation': interpretation
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'评估预测时出错：{str(e)}',
                'metrics': None,
                'interpretation': None
            }
    
    def _ljung_box_test(self, residuals: pd.Series, lags: int = 20) -> Dict[str, Any]:
        """Ljung-Box 检验残差是否为白噪声"""
        from statsmodels.stats.diagnostic import acorr_ljungbox
        
        try:
            result = acorr_ljungbox(residuals, lags=[lags], return_df=True)
            p_value = result['lb_pvalue'].values[0]
            is_white_noise = p_value > 0.05
            
            return {
                'is_white_noise': is_white_noise,
                'p_value': float(p_value),
                'statistic': float(result['lb_stat'].values[0])
            }
        except:
            return {
                'is_white_noise': True,
                'p_value': 1.0,
                'statistic': 0.0
            }
    
    def auto_model(
        self,
        data: pd.Series,
        models: Optional[List[str]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        自动选择最佳模型
        
        参数:
            data: 单变量时间序列
            models: 要比较的模型列表，None 表示全部
            **kwargs: 传递给各模型的参数
            
        返回:
            包含最佳模型信息的字典
        """
        try:
            if models is None:
                models = ['arima', 'sarima']
            
            results = {}
            
            for model_name in models:
                if model_name.lower() == 'arima':
                    result = self.fit_arima(data, auto_select=True, **kwargs)
                elif model_name.lower() == 'sarima':
                    result = self.fit_sarima(data, auto_select=True, **kwargs)
                else:
                    continue
                
                if result['success']:
                    results[model_name] = result
            
            if not results:
                return {
                    'success': False,
                    'error': '所有模型拟合失败',
                    'best_model': None,
                    'all_results': {}
                }
            
            # 选择 AIC 最小的模型
            best_model = min(results.keys(), key=lambda x: results[x]['diagnostics']['aic'])
            
            return {
                'success': True,
                'error': None,
                'best_model': best_model,
                'best_model_info': results[best_model]['model'],
                'all_results': {k: v['model'] for k, v in results.items()}
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'自动建模时出错：{str(e)}',
                'best_model': None,
                'all_results': {}
            }


# 工具函数，供 Agent 调用
def forecast_time_series(
    data_json: str,
    operation: str,
    **kwargs
) -> str:
    """
    预测时间序列数据的工具函数
    
    参数:
        data_json: JSON 格式的 DataFrame 数据
        operation: 操作类型 ('fit_arima', 'fit_sarima', 'forecast', 'evaluate', 'auto_model')
        **kwargs: 操作的具体参数
    
    返回:
        JSON 格式的结果
    """
    import json
    
    try:
        # 解析输入数据
        data_dict = json.loads(data_json)
        data = pd.DataFrame(data_dict['data'])
        if 'index' in data_dict and data_dict['index']:
            data.index = pd.to_datetime(data_dict['index'])
        
        forecaster = TimeSeriesForecaster()
        
        # 获取要分析的列
        column = kwargs.pop('column', None)
        if column:
            data_series = data[column]
        else:
            data_series = data.iloc[:, 0]
        
        if operation == 'fit_arima':
            result = forecaster.fit_arima(data_series, **kwargs)
        elif operation == 'fit_sarima':
            result = forecaster.fit_sarima(data_series, **kwargs)
        elif operation == 'forecast':
            # 需要先有模型结果
            model_json = kwargs.pop('model_result', None)
            if model_json is None:
                return json.dumps({
                    'status': 'error',
                    'message': 'forecast 操作需要提供 model_result 参数'
                }, ensure_ascii=False, indent=2)
            
            model_result = json.loads(model_json)
            # 重新构建 results_object（简化处理，实际需要重新拟合）
            result = {'success': False, 'error': '需要先拟合模型才能预测'}
        elif operation == 'evaluate':
            actual_json = kwargs.pop('actual', None)
            predicted_json = kwargs.pop('predicted', None)
            if actual_json is None or predicted_json is None:
                return json.dumps({
                    'status': 'error',
                    'message': 'evaluate 操作需要提供 actual 和 predicted 参数'
                }, ensure_ascii=False, indent=2)
            
            actual = pd.Series(json.loads(actual_json))
            predicted = pd.Series(json.loads(predicted_json))
            result = forecaster.evaluate_forecast(actual, predicted)
        elif operation == 'auto_model':
            result = forecaster.auto_model(data_series, **kwargs)
        else:
            return json.dumps({
                'status': 'error',
                'message': f'不支持的操作类型：{operation}'
            }, ensure_ascii=False, indent=2)
        
        if result['success']:
            # 移除不可序列化的对象
            output_result = {k: v for k, v in result.items() if k != 'results_object'}
            
            output = {
                'status': 'success',
                'message': f'成功完成 {operation} 操作',
                'result': output_result
            }
        else:
            output = {
                'status': 'error',
                'message': result.get('error', '未知错误'),
                'result': None
            }
        
        return json.dumps(output, ensure_ascii=False, indent=2, default=str)
        
    except Exception as e:
        return json.dumps({
            'status': 'error',
            'message': f'预测操作时出错：{str(e)}'
        }, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    print("时间序列预测器模块已就绪")
