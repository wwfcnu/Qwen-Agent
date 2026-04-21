"""
Example usage of Time Series Analysis Agent

This script demonstrates how to use the TimeSeriesAgent for various
time series analysis tasks.
"""

import os
import sys

# Add parent directory to path to import qwen_agent
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from time_series_agent.time_series_agent import TimeSeriesAnalysisTool


def create_sample_data():
    """Create sample time series data for demonstration"""
    import pandas as pd
    import numpy as np
    
    # Generate synthetic time series data with trend and seasonality
    dates = pd.date_range(start='2023-01-01', end='2023-12-31', freq='D')
    n = len(dates)
    
    # Trend component
    trend = np.linspace(100, 150, n)
    
    # Seasonal component (yearly)
    seasonal = 20 * np.sin(2 * np.pi * np.arange(n) / 365)
    
    # Random noise
    noise = np.random.normal(0, 5, n)
    
    # Combine components
    sales = trend + seasonal + noise
    
    # Add some anomalies
    sales[100] += 50
    sales[200] -= 40
    
    df = pd.DataFrame({
        'date': dates,
        'sales': sales
    })
    
    output_path = 'sample_sales_data.csv'
    df.to_csv(output_path, index=False)
    print(f"Sample data created: {output_path}")
    print(f"Data shape: {df.shape}")
    print(f"Date range: {dates[0]} to {dates[-1]}")
    
    return output_path


def example_basic_analysis(data_path):
    """Example: Basic time series analysis workflow"""
    print("\n" + "="*60)
    print("EXAMPLE 1: Basic Time Series Analysis")
    print("="*60)
    
    tool = TimeSeriesAnalysisTool()
    
    # Step 1: Load data
    print("\n[Step 1] Loading data...")
    result = tool.call({
        'task': 'load_data',
        'data_path': data_path,
        'time_column': 'date',
        'value_column': 'sales'
    })
    print(result)
    
    # Step 2: Preprocess
    print("\n[Step 2] Preprocessing data...")
    result = tool.call({
        'task': 'preprocess',
        'data_path': data_path,
        'time_column': 'date',
        'value_column': 'sales'
    })
    print(result)
    
    # Step 3: EDA
    print("\n[Step 3] Exploratory Data Analysis...")
    result = tool.call({
        'task': 'eda',
        'data_path': data_path,
        'time_column': 'date',
        'value_column': 'sales'
    })
    print(result)


def example_stationarity_test(data_path):
    """Example: Stationarity testing"""
    print("\n" + "="*60)
    print("EXAMPLE 2: Stationarity Tests")
    print("="*60)
    
    tool = TimeSeriesAnalysisTool()
    
    result = tool.call({
        'task': 'stationarity_test',
        'data_path': data_path,
        'time_column': 'date',
        'value_column': 'sales',
        'test_type': 'all'
    })
    print(result)


def example_decomposition(data_path):
    """Example: Time series decomposition"""
    print("\n" + "="*60)
    print("EXAMPLE 3: Time Series Decomposition")
    print("="*60)
    
    tool = TimeSeriesAnalysisTool()
    
    result = tool.call({
        'task': 'decompose',
        'data_path': data_path,
        'time_column': 'date',
        'value_column': 'sales',
        'seasonal_period': 30  # Monthly seasonality for daily data
    })
    print(result)


def example_forecasting(data_path):
    """Example: Time series forecasting"""
    print("\n" + "="*60)
    print("EXAMPLE 4: ARIMA Forecasting")
    print("="*60)
    
    tool = TimeSeriesAnalysisTool()
    
    result = tool.call({
        'task': 'forecast_arima',
        'data_path': data_path,
        'time_column': 'date',
        'value_column': 'sales',
        'forecast_steps': 30,
        'model_type': 'arima',
        'confidence_level': 0.95
    })
    print(result)


def example_anomaly_detection(data_path):
    """Example: Anomaly detection"""
    print("\n" + "="*60)
    print("EXAMPLE 5: Anomaly Detection")
    print("="*60)
    
    tool = TimeSeriesAnalysisTool()
    
    # Statistical method
    print("\n[Method 1] Statistical Approach (IQR)")
    result = tool.call({
        'task': 'anomaly_detection',
        'data_path': data_path,
        'time_column': 'date',
        'value_column': 'sales',
        'anomaly_method': 'statistical'
    })
    print(result)
    
    # Isolation Forest
    print("\n[Method 2] Isolation Forest")
    result = tool.call({
        'task': 'anomaly_detection',
        'data_path': data_path,
        'time_column': 'date',
        'value_column': 'sales',
        'anomaly_method': 'isolation_forest'
    })
    print(result)


def example_visualization(data_path):
    """Example: Advanced visualization"""
    print("\n" + "="*60)
    print("EXAMPLE 6: Advanced Visualization")
    print("="*60)
    
    tool = TimeSeriesAnalysisTool()
    
    result = tool.call({
        'task': 'visualize',
        'data_path': data_path,
        'time_column': 'date',
        'value_column': 'sales'
    })
    print(result)


def main():
    """Main function to run all examples"""
    print("Time Series Analysis Agent - Example Usage")
    print("="*60)
    
    # Create sample data
    data_path = create_sample_data()
    
    # Run examples
    try:
        example_basic_analysis(data_path)
        example_stationarity_test(data_path)
        example_decomposition(data_path)
        example_forecasting(data_path)
        example_anomaly_detection(data_path)
        example_visualization(data_path)
        
        print("\n" + "="*60)
        print("All examples completed!")
        print("="*60)
        
    except Exception as e:
        print(f"\nError during execution: {e}")
        print("Note: Some features may require additional packages:")
        print("  pip install pandas numpy matplotlib seaborn statsmodels scikit-learn")
        print("  pip install prophet  # For Prophet model")


if __name__ == '__main__':
    main()
