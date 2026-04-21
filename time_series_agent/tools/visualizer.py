"""
时间序列分析工具 - 可视化模块
支持多种时间序列图表绘制
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, Any, List, Tuple
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import io
import base64


class TimeSeriesVisualizer:
    """时间序列数据可视化器"""
    
    def __init__(self, style: str = 'seaborn-v0_8'):
        plt.style.use(style if style in plt.style.available else 'default')
        self.fig_size = (12, 6)
        self.dpi = 100
    
    def plot_time_series(
        self,
        data: pd.DataFrame,
        title: str = '时间序列图',
        columns: Optional[List[str]] = None,
        figsize: Optional[Tuple[int, int]] = None,
        save_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        绘制时间序列线图
        
        参数:
            data: 时间序列数据
            title: 图表标题
            columns: 要绘制的列，None 表示所有列
            figsize: 图表大小
            save_path: 保存路径（可选）
            
        返回:
            包含图表信息的字典
        """
        try:
            if columns is None:
                columns = data.columns.tolist()
            
            fig, ax = plt.subplots(figsize=figsize or self.fig_size, dpi=self.dpi)
            
            for col in columns:
                if col in data.columns:
                    ax.plot(data.index, data[col], label=col, linewidth=1.5)
            
            ax.set_xlabel('日期')
            ax.set_ylabel('值')
            ax.set_title(title)
            ax.legend(loc='best')
            ax.grid(True, alpha=0.3)
            
            # 自动调整日期格式
            fig.autofmt_xdate()
            
            # 保存或转换为 base64
            img_buffer = io.BytesIO()
            plt.savefig(img_buffer, format='png', bbox_inches='tight')
            img_buffer.seek(0)
            img_base64 = base64.b64encode(img_buffer.read()).decode('utf-8')
            
            if save_path:
                plt.savefig(save_path, bbox_inches='tight')
            
            plt.close(fig)
            
            return {
                'success': True,
                'error': None,
                'image_base64': img_base64,
                'save_path': save_path,
                'description': f'绘制了 {len(columns)} 个序列的时间序列图'
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'绘制时间序列图时出错：{str(e)}',
                'image_base64': None,
                'save_path': None,
                'description': None
            }
    
    def plot_decomposition(
        self,
        data: pd.Series,
        model: str = 'additive',
        period: Optional[int] = None,
        figsize: Optional[Tuple[int, int]] = None,
        save_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        绘制时间序列分解图（趋势、季节、残差）
        
        参数:
            data: 单变量时间序列
            model: 分解模型 ('additive' 或 'multiplicative')
            period: 季节周期，None 表示自动推断
            figsize: 图表大小
            save_path: 保存路径
            
        返回:
            包含图表信息的字典
        """
        try:
            if not isinstance(data, pd.Series):
                if isinstance(data, pd.DataFrame):
                    if len(data.columns) > 1:
                        return {
                            'success': False,
                            'error': '分解图只能用于单变量序列，请指定单一列',
                            'image_base64': None,
                            'save_path': None,
                            'description': None
                        }
                    data = data.iloc[:, 0]
                else:
                    return {
                        'success': False,
                        'error': '输入必须是 Series 或单列 DataFrame',
                        'image_base64': None,
                        'save_path': None,
                        'description': None
                    }
            
            # 自动推断周期
            if period is None:
                freq = pd.infer_freq(data.index)
                if freq == 'D':
                    period = 7  # 周季节
                elif freq == 'H':
                    period = 24  # 日季节
                elif freq in ['M', 'MS']:
                    period = 12  # 年季节
                elif freq == 'W':
                    period = 52  # 年季节
                else:
                    period = min(10, len(data) // 2)
            
            # 执行分解
            result = seasonal_decompose(data, model=model, period=period, extrapolate_trend='freq')
            
            # 绘制分解图
            fig, axes = plt.subplots(4, 1, figsize=(figsize[0], figsize[1] * 1.5) if figsize else (12, 10), dpi=self.dpi)
            
            # 原始数据
            axes[0].plot(result.observed.index, result.observed.values, label='观测值')
            axes[0].set_ylabel('观测值')
            axes[0].legend(loc='upper left')
            axes[0].grid(True, alpha=0.3)
            
            # 趋势
            axes[1].plot(result.trend.index, result.trend.values, label='趋势', color='red')
            axes[1].set_ylabel('趋势')
            axes[1].legend(loc='upper left')
            axes[1].grid(True, alpha=0.3)
            
            # 季节
            axes[2].plot(result.seasonal.index, result.seasonal.values, label='季节', color='green')
            axes[2].set_ylabel('季节')
            axes[2].legend(loc='upper left')
            axes[2].grid(True, alpha=0.3)
            
            # 残差
            axes[3].plot(result.resid.index, result.resid.values, label='残差', color='purple')
            axes[3].set_ylabel('残差')
            axes[3].legend(loc='upper left')
            axes[3].grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            # 保存或转换为 base64
            img_buffer = io.BytesIO()
            plt.savefig(img_buffer, format='png', bbox_inches='tight')
            img_buffer.seek(0)
            img_base64 = base64.b64encode(img_buffer.read()).decode('utf-8')
            
            if save_path:
                plt.savefig(save_path, bbox_inches='tight')
            
            plt.close(fig)
            
            return {
                'success': True,
                'error': None,
                'image_base64': img_base64,
                'save_path': save_path,
                'description': f'使用时间序列分解 ({model} 模型，周期={period})',
                'decomposition_stats': {
                    'trend_mean': float(result.trend.mean()) if not result.trend.isna().all() else None,
                    'seasonal_std': float(result.seasonal.std()) if not result.seasonal.isna().all() else None,
                    'resid_std': float(result.resid.std()) if not result.resid.isna().all() else None
                }
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'绘制分解图时出错：{str(e)}',
                'image_base64': None,
                'save_path': None,
                'description': None
            }
    
    def plot_acf_pacf(
        self,
        data: pd.Series,
        lags: Optional[int] = None,
        figsize: Optional[Tuple[int, int]] = None,
        save_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        绘制 ACF 和 PACF 图
        
        参数:
            data: 单变量时间序列
            lags: 滞后阶数，None 表示自动选择
            figsize: 图表大小
            save_path: 保存路径
            
        返回:
            包含图表信息的字典
        """
        try:
            if not isinstance(data, pd.Series):
                if isinstance(data, pd.DataFrame):
                    if len(data.columns) > 1:
                        return {
                            'success': False,
                            'error': 'ACF/PACF 图只能用于单变量序列，请指定单一列',
                            'image_base64': None,
                            'save_path': None,
                            'description': None
                        }
                    data = data.iloc[:, 0]
                else:
                    return {
                        'success': False,
                        'error': '输入必须是 Series 或单列 DataFrame',
                        'image_base64': None,
                        'save_path': None,
                        'description': None
                    }
            
            # 去除 NaN
            data_clean = data.dropna()
            
            if len(data_clean) < 10:
                return {
                    'success': False,
                    'error': '数据点太少，无法计算 ACF/PACF',
                    'image_base64': None,
                    'save_path': None,
                    'description': None
                }
            
            # 自动选择 lags
            if lags is None:
                lags = min(40, len(data_clean) // 4)
            
            fig, axes = plt.subplots(2, 1, figsize=figsize or (12, 8), dpi=self.dpi)
            
            # ACF 图
            plot_acf(data_clean, lags=lags, ax=axes[0], alpha=0.05)
            axes[0].set_title('自相关函数 (ACF)')
            axes[0].set_xlabel('滞后')
            axes[0].set_ylabel('自相关系数')
            
            # PACF 图
            plot_pacf(data_clean, lags=lags, ax=axes[1], alpha=0.05)
            axes[1].set_title('偏自相关函数 (PACF)')
            axes[1].set_xlabel('滞后')
            axes[1].set_ylabel('偏自相关系数')
            
            plt.tight_layout()
            
            # 保存或转换为 base64
            img_buffer = io.BytesIO()
            plt.savefig(img_buffer, format='png', bbox_inches='tight')
            img_buffer.seek(0)
            img_base64 = base64.b64encode(img_buffer.read()).decode('utf-8')
            
            if save_path:
                plt.savefig(save_path, bbox_inches='tight')
            
            plt.close(fig)
            
            return {
                'success': True,
                'error': None,
                'image_base64': img_base64,
                'save_path': save_path,
                'description': f'绘制了 ACF 和 PACF 图 (lags={lags})'
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'绘制 ACF/PACF 图时出错：{str(e)}',
                'image_base64': None,
                'save_path': None,
                'description': None
            }
    
    def plot_distribution(
        self,
        data: pd.DataFrame,
        columns: Optional[List[str]] = None,
        figsize: Optional[Tuple[int, int]] = None,
        save_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        绘制数据分布图（直方图 + KDE）
        
        参数:
            data: 时间序列数据
            columns: 要绘制的列，None 表示所有列
            figsize: 图表大小
            save_path: 保存路径
            
        返回:
            包含图表信息的字典
        """
        try:
            if columns is None:
                columns = data.columns.tolist()
            
            n_cols = len(columns)
            if n_cols == 0:
                return {
                    'success': False,
                    'error': '没有可绘制的列',
                    'image_base64': None,
                    'save_path': None,
                    'description': None
                }
            
            # 确定子图布局
            n_rows = (n_cols + 1) // 2
            fig, axes = plt.subplots(n_rows, 2, figsize=figsize or (14, 5 * n_rows), dpi=self.dpi)
            
            if n_cols == 1:
                axes = np.array([[axes[0], axes[1]]]) if n_rows == 1 else axes.reshape(1, -1)
            elif n_rows == 1:
                axes = axes.reshape(1, -1)
            
            for idx, col in enumerate(columns):
                row = idx // 2
                col_idx = idx % 2
                
                if col not in data.columns:
                    continue
                
                series = data[col].dropna()
                
                # 直方图 + KDE
                axes[row, col_idx].hist(series, bins=30, density=True, alpha=0.6, color='skyblue', edgecolor='black', label='直方图')
                
                # KDE
                from scipy.stats import gaussian_kde
                kde = gaussian_kde(series)
                x_range = np.linspace(series.min(), series.max(), 100)
                axes[row, col_idx].plot(x_range, kde(x_range), 'r-', linewidth=2, label='KDE')
                
                # 正态分布拟合
                mu, sigma = series.mean(), series.std()
                from scipy.stats import norm
                axes[row, col_idx].plot(x_range, norm.pdf(x_range, mu, sigma), 'g--', linewidth=2, label=f'正态拟合\nμ={mu:.2f}, σ={sigma:.2f}')
                
                axes[row, col_idx].set_xlabel('值')
                axes[row, col_idx].set_ylabel('密度')
                axes[row, col_idx].set_title(f'{col} 分布')
                axes[row, col_idx].legend(loc='best')
                axes[row, col_idx].grid(True, alpha=0.3)
            
            # 隐藏多余的子图
            for idx in range(len(columns), n_rows * 2):
                row = idx // 2
                col_idx = idx % 2
                if row < n_rows and col_idx < 2:
                    fig.delaxes(axes[row, col_idx])
            
            plt.tight_layout()
            
            # 保存或转换为 base64
            img_buffer = io.BytesIO()
            plt.savefig(img_buffer, format='png', bbox_inches='tight')
            img_buffer.seek(0)
            img_base64 = base64.b64encode(img_buffer.read()).decode('utf-8')
            
            if save_path:
                plt.savefig(save_path, bbox_inches='tight')
            
            plt.close(fig)
            
            return {
                'success': True,
                'error': None,
                'image_base64': img_base64,
                'save_path': save_path,
                'description': f'绘制了 {len(columns)} 个序列的分布图'
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'绘制分布图时出错：{str(e)}',
                'image_base64': None,
                'save_path': None,
                'description': None
            }
    
    def plot_heatmap(
        self,
        data: pd.DataFrame,
        column: Optional[str] = None,
        agg_period: str = 'M',
        figsize: Optional[Tuple[int, int]] = None,
        save_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        绘制时间序列热力图（按年月展示）
        
        参数:
            data: 时间序列数据
            column: 要绘制的列，None 表示第一列
            agg_period: 聚合周期 ('M' 月，'W' 周，'D' 日)
            figsize: 图表大小
            save_path: 保存路径
            
        返回:
            包含图表信息的字典
        """
        try:
            if column is None:
                column = data.columns[0]
            
            if column not in data.columns:
                return {
                    'success': False,
                    'error': f'列 {column} 不存在',
                    'image_base64': None,
                    'save_path': None,
                    'description': None
                }
            
            series = data[column].dropna()
            
            # 创建透视表
            if agg_period == 'M':
                series_resampled = series.resample('M').mean()
                years = series_resampled.index.year.unique()
                months = range(1, 13)
                
                pivot_data = pd.DataFrame(index=years, columns=months)
                
                for year in years:
                    for month in months:
                        mask = (series_resampled.index.year == year) & (series_resampled.index.month == month)
                        if mask.sum() > 0:
                            pivot_data.loc[year, month] = series_resampled[mask].values[0]
                
                xlabel = '月份'
                xticks = list(range(1, 13))
                xticklabels = ['1月', '2月', '3月', '4月', '5月', '6月', 
                              '7月', '8月', '9月', '10月', '11月', '12月']
                
            elif agg_period == 'W':
                series_resampled = series.resample('W').mean()
                years = series_resampled.index.year.unique()
                weeks = range(1, 53)
                
                pivot_data = pd.DataFrame(index=years, columns=weeks)
                
                for year in years:
                    for week in weeks:
                        mask = (series_resampled.index.year == year) & (series_resampled.index.isocalendar().week == week)
                        if mask.sum() > 0:
                            pivot_data.loc[year, week] = series_resampled[mask].values[0]
                
                xlabel = '周'
                xticks = list(range(1, 53, 4))
                xticklabels = [f'第{i}周' for i in xticks]
                
            else:  # 'D'
                series_resampled = series.resample('D').mean()
                months = series_resampled.index.to_period('M').unique()
                days = range(1, 32)
                
                pivot_data = pd.DataFrame(index=[str(m) for m in months], columns=days)
                
                for month in months:
                    month_start = month.start_time
                    month_end = month.end_time
                    mask = (series_resampled.index >= month_start) & (series_resampled.index <= month_end)
                    month_data = series_resampled[mask]
                    
                    for day in range(1, 32):
                        day_mask = month_data.index.day == day
                        if day_mask.sum() > 0:
                            pivot_data.loc[str(month), day] = month_data[day_mask].mean()
                
                xlabel = '日期'
                xticks = list(range(1, 32, 5))
                xticklabels = [f'{i}日' for i in xticks]
            
            # 绘制热力图
            fig, ax = plt.subplots(figsize=figsize or (14, 8), dpi=self.dpi)
            
            im = ax.imshow(pivot_data.values.astype(float), cmap='YlOrRd', aspect='auto')
            
            ax.set_xlabel(xlabel)
            ax.set_ylabel('年份')
            ax.set_title(f'{column} 热力图 (按{agg_period}聚合)')
            
            # 设置刻度
            ax.set_xticks(range(len(xticks)))
            ax.set_xticklabels(xticklabels, rotation=45)
            ax.set_yticks(range(len(pivot_data.index)))
            ax.set_yticklabels(pivot_data.index)
            
            # 添加颜色条
            cbar = plt.colorbar(im, ax=ax)
            cbar.set_label('平均值')
            
            plt.tight_layout()
            
            # 保存或转换为 base64
            img_buffer = io.BytesIO()
            plt.savefig(img_buffer, format='png', bbox_inches='tight')
            img_buffer.seek(0)
            img_base64 = base64.b64encode(img_buffer.read()).decode('utf-8')
            
            if save_path:
                plt.savefig(save_path, bbox_inches='tight')
            
            plt.close(fig)
            
            return {
                'success': True,
                'error': None,
                'image_base64': img_base64,
                'save_path': save_path,
                'description': f'绘制了 {column} 的热力图 (按{agg_period}聚合)'
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'绘制热力图时出错：{str(e)}',
                'image_base64': None,
                'save_path': None,
                'description': None
            }


# 工具函数，供 Agent 调用
def visualize_time_series(
    data_json: str,
    plot_type: str,
    **kwargs
) -> str:
    """
    可视化时间序列数据的工具函数
    
    参数:
        data_json: JSON 格式的 DataFrame 数据
        plot_type: 图表类型 ('line', 'decomposition', 'acf_pacf', 'distribution', 'heatmap')
        **kwargs: 绘图的具体参数
    
    返回:
        JSON 格式的可视化结果
    """
    import json
    
    try:
        # 解析输入数据
        data_dict = json.loads(data_json)
        data = pd.DataFrame(data_dict['data'])
        if 'index' in data_dict and data_dict['index']:
            data.index = pd.to_datetime(data_dict['index'])
        
        visualizer = TimeSeriesVisualizer()
        
        if plot_type == 'line':
            result = visualizer.plot_time_series(data, **kwargs)
        elif plot_type == 'decomposition':
            # 需要转换为 Series
            column = kwargs.pop('column', None)
            if column:
                data_series = data[column]
            else:
                data_series = data.iloc[:, 0]
            result = visualizer.plot_decomposition(data_series, **kwargs)
        elif plot_type == 'acf_pacf':
            column = kwargs.pop('column', None)
            if column:
                data_series = data[column]
            else:
                data_series = data.iloc[:, 0]
            result = visualizer.plot_acf_pacf(data_series, **kwargs)
        elif plot_type == 'distribution':
            result = visualizer.plot_distribution(data, **kwargs)
        elif plot_type == 'heatmap':
            result = visualizer.plot_heatmap(data, **kwargs)
        else:
            return json.dumps({
                'status': 'error',
                'message': f'不支持的图表类型：{plot_type}'
            }, ensure_ascii=False, indent=2)
        
        if result['success']:
            output = {
                'status': 'success',
                'message': f'成功生成 {plot_type} 图',
                'description': result['description'],
                'image_base64': result['image_base64'][:100] + '...' if result['image_base64'] else None,
                'image_length': len(result['image_base64']) if result['image_base64'] else 0,
                'additional_info': result.get('decomposition_stats')
            }
        else:
            output = {
                'status': 'error',
                'message': result['error'],
                'description': None,
                'image_base64': None,
                'image_length': 0,
                'additional_info': None
            }
        
        return json.dumps(output, ensure_ascii=False, indent=2, default=str)
        
    except Exception as e:
        return json.dumps({
            'status': 'error',
            'message': f'可视化时出错：{str(e)}'
        }, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    print("时间序列可视化器模块已就绪")
