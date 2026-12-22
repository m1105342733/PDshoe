import os

from scipy.signal import resample
import numpy as np
import pandas as pd

def get_files_recursively(directory):
    '''
        遍历获取文件
    :param directory:
    :return:
    '''
    files = []
    for root, dirs, filenames in os.walk(directory):
        for filename in filenames:
            files.append(os.path.join(root, filename))
    return files

def resample_waveform(waveform, num_resampled_samples):
    """
    对波形数据进行重采样。
    """
    # 计算原始和目标采样点数
    num_samples = len(waveform)

    # 使用 scipy.signal.resample 进行重采样
    resampled_waveform = resample(waveform, num_resampled_samples)
    return resampled_waveform


def check_first_five_non_positive(data):
    """
    检查一个 ndarray 的前 5 个值是否都小于等于 0。

    """
    # 获取前 5 个值
    first_five = data[:5]

    # 检查前 5 个值是否都小于等于 0
    return np.all(first_five <= 0)


def mean_of_ndarray_list(ndarray_list):
    """
    计算一个包含多个 ndarray 的列表的均值。

    """
    # 将列表中的所有 ndarray 堆叠成一个三维数组
    stacked_array = np.stack(ndarray_list, axis=0)

    # 计算均值
    mean_array = np.mean(stacked_array, axis=0)

    return mean_array