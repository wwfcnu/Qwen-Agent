# Copyright 2023 The Qwen team, Alibaba Group. All rights reserved.
# 
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# 
#    http://www.apache.org/licenses/LICENSE-2.0
# 
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Time Series Analysis Agent Example

This example demonstrates how to use the TimeSeriesAnalysisAgent for:
- Data preprocessing
- Exploratory Data Analysis (EDA)
- Model selection and training
- Model evaluation
- Forecasting
- Interpretability

Usage:
    python time_series_analysis_agent.py          # Launch web GUI
    python time_series_analysis_agent.py --test   # Run test with sample data
    python time_series_analysis_agent.py --cli    # Run CLI interactive mode
"""

import os
import sys
from pprint import pprint
from typing import Optional

from qwen_agent.agents import TimeSeriesAnalysisAgent, init_agent_service, app_gui


ROOT_RESOURCE = os.path.join(os.path.dirname(__file__), 'resource')


def init_agent_service_custom():
    """Initialize the Time Series Analysis Agent with custom configuration."""
    llm_cfg = {
        # Use Qwen-Max via DashScope
        'model': 'qwen-max',
        'model_server': 'dashscope',
        'api_key': os.getenv('DASHSCOPE_API_KEY'),
        
        # Alternative: Use local model
        # 'model': 'Qwen/Qwen2.5-72B-Instruct',
        # 'model_server': 'https://api.together.xyz',
        # 'api_key': os.getenv('TOGETHER_API_KEY'),
    }
    
    agent = init_agent_service(llm_cfg=llm_cfg, lang='zh')
    return agent


def test_full_analysis(
    query: str = '请对这个时间序列数据进行完整的分析，包括探索性分析、模型建立和未来 7 天的预测',
    file: Optional[str] = os.path.join(ROOT_RESOURCE, 'sample_timeseries.csv')
):
    """
    Test full time series analysis workflow.
    
    Args:
        query: Analysis query
        file: Path to time series data file
    """
    print("=" * 60)
    print("时间序列分析 Agent - 完整分析测试")
    print("=" * 60)
    
    # Initialize agent
    bot = init_agent_service_custom()
    
    # Prepare messages
    messages = []
    if file and os.path.exists(file):
        print(f"\n加载数据文件：{file}")
        messages.append({
            'role': 'user',
            'content': [{'text': query}, {'file': file}]
        })
    else:
        print("\n未提供数据文件，仅发送查询")
        messages.append({'role': 'user', 'content': query})
    
    # Run analysis
    print("\n开始分析...\n")
    print("-" * 60)
    
    response = []
    for response in bot.run(messages):
        # Print streaming response
        last_msg = response[-1]
        if hasattr(last_msg, 'content'):
            content = last_msg.content
            # Print only new content
            print(content[-500:] if len(content) > 500 else content)
            print("-" * 60)
    
    print("\n分析完成!")
    return response


def test_quick_forecast(
    query: str = '请对未来 5 个时间点进行快速预测',
    file: Optional[str] = os.path.join(ROOT_RESOURCE, 'sample_timeseries.csv')
):
    """
    Test quick forecasting functionality.
    
    Args:
        query: Forecast query
        file: Path to time series data file
    """
    print("=" * 60)
    print("时间序列分析 Agent - 快速预测测试")
    print("=" * 60)
    
    bot = init_agent_service_custom()
    
    messages = []
    if file and os.path.exists(file):
        messages.append({
            'role': 'user',
            'content': [{'text': query}, {'file': file}]
        })
    else:
        messages.append({'role': 'user', 'content': query})
    
    print("\n开始预测...\n")
    
    response = []
    for response in bot.run(messages):
        last_msg = response[-1]
        if hasattr(last_msg, 'content'):
            print(last_msg.content[-300:] if len(last_msg.content) > 300 else last_msg.content)
    
    return response


def app_cli():
    """
    Run the Time Series Analysis Agent in CLI interactive mode.
    """
    print("=" * 60)
    print("时间序列分析 Agent - 命令行交互模式")
    print("=" * 60)
    print("\n欢迎使用时间序列分析 Agent!")
    print("支持的分析类型:")
    print("  - 数据预处理（缺失值处理、异常值检测）")
    print("  - 探索性分析（趋势、季节性、平稳性检验）")
    print("  - 模型建立（ARIMA、Prophet、LSTM 等）")
    print("  - 模型评估（回测、指标计算）")
    print("  - 预测（单步/多步、置信区间）")
    print("  - 结果解释（SHAP 分析、驱动因素）")
    print("\n输入 'quit' 或 'exit' 退出程序")
    print("-" * 60)
    
    bot = init_agent_service_custom()
    
    messages = []
    
    while True:
        try:
            # Get user input
            query = input('\n请输入您的问题：').strip()
            
            if not query:
                print("问题不能为空!")
                continue
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("感谢使用，再见!")
                break
            
            # Ask for file path (optional)
            file = input('数据文件路径（直接回车跳过）：').strip()
            
            # Build message
            if not file:
                messages.append({'role': 'user', 'content': query})
            elif os.path.exists(file):
                messages.append({
                    'role': 'user',
                    'content': [{'text': query}, {'file': file}]
                })
            else:
                print(f"警告：文件 {file} 不存在，将不使用文件")
                messages.append({'role': 'user', 'content': query})
            
            # Run agent
            print("\n正在分析...")
            response = []
            for response in bot.run(messages):
                last_msg = response[-1]
                if hasattr(last_msg, 'content'):
                    print(f"\n{last_msg.content}")
            
            # Update message history
            messages.extend(response)
            
        except KeyboardInterrupt:
            print("\n\n中断操作，退出程序")
            break
        except Exception as e:
            print(f"\n发生错误：{e}")
            import traceback
            traceback.print_exc()


def main():
    """Main entry point."""
    if len(sys.argv) > 1:
        if sys.argv[1] == '--test':
            # Run full analysis test
            test_full_analysis()
        elif sys.argv[1] == '--forecast':
            # Run quick forecast test
            test_quick_forecast()
        elif sys.argv[1] == '--cli':
            # Run CLI interactive mode
            app_cli()
        elif sys.argv[1] == '--help':
            print(__doc__)
        else:
            print(f"未知参数：{sys.argv[1]}")
            print("使用方法:")
            print("  python time_series_analysis_agent.py          # 启动 Web GUI")
            print("  python time_series_analysis_agent.py --test   # 运行完整分析测试")
            print("  python time_series_analysis_agent.py --forecast  # 运行快速预测测试")
            print("  python time_series_analysis_agent.py --cli    # 命令行交互模式")
            print("  python time_series_analysis_agent.py --help   # 显示帮助信息")
    else:
        # Default: launch web GUI
        print("启动 Web GUI 界面...")
        print("请在浏览器中访问显示的地址")
        print("按 Ctrl+C 停止服务")
        app_gui()


if __name__ == '__main__':
    main()
