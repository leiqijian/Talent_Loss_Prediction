
import argparse
import time

import pandas as pd

def pd_set_option():
    """
    设置 pandas 显示选项
    """
    pd.set_option('display.max_columns', None,
        'display.max_rows', None,
        'display.expand_frame_repr', False,
        'display.max_colwidth', None)

def func_running_time(name):  
    """
    记算函数运行时间的装饰器函数
    """
    def decorator(func):     
        def wrapper(*args, **kwargs):       
            time_start = time.time()
            result = func(*args, **kwargs)
            time_end = time.time()
            print(f"{name} 运行时间: {time_end - time_start:.4f} 秒")
            return result
        return wrapper
    return decorator


def get_sys_args():
    """
    获取系统参数
    """
    parser = argparse.ArgumentParser(description='Chinese Text Classification')
    parser.add_argument('--model', type=str, required=True, help='choose a model: LGR,RF,DT,XGB')
    args = parser.parse_args()      

    return args

def check_train_data_is_continuous(train_df):
    """
    检查训练数据是否连续
    """
    df = train_df.copy()
    # 1. 先把整列一次性转成时间（只做一次！）
    df['time'] = pd.to_datetime(df['time'])

    # 2. 直接整列计算时差（向量化，无循环）
    # pandas diff () 是 C 语言编译执行 速度非常快！
    diff = df['time'].diff().dt.total_seconds() / 3600 

    # 3. 找出不等于1小时的行
    mask = diff != 1
    result = df[mask].copy()

    # 4. 打印你需要的内容（当前行、上一行、时差）
    for idx in result.index:
        if idx > 0:
            cur = df.loc[idx, 'time']
            last = df.loc[idx-1, 'time']
            h = diff[idx]
            print( f"当前时间: {cur} | 上一行时间: {last} | 时差: {h}")