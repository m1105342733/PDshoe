import os

import matplotlib
import pandas as pd
import matplotlib.pyplot as plt

matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
matplotlib.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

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

odir  = r"F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\data\自测鞋子数据_Selected\1"
# odir = r'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\data\data2'
"""
补全
"""
setList = get_files_recursively(odir)



# df_re = pd.read_excel(r'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\data\自测鞋子数据_Selected\Final-自测鞋子数据统计.xlsx')
fontsize =30
linewidth= 5
tick_labelsize=20

for i in setList:
    if i.endswith('csv'):
        f_dir = os.path.dirname(i)
        f_name = os.path.basename(i).split('_')
        p_name = f_name[0]
        label = f_name[-1][:-4]
        data = pd.read_csv(i)
        # 提取需要归一化的列
        columns_to_normalize = ['axL', 'ayL', 'azL', 'gxL', 'gyL', 'gzL', 'axR', 'ayR', 'azR', 'gxR', 'gyR', 'gzR']

        # 绘制波形图
        plt.figure(figsize=(45, 30))

        # 子图1: L三轴加速度
        plt.subplot(4, 1, 1)
        plt.plot(data['axL'], label='axL', color='r', linewidth=linewidth)
        plt.plot(data['ayL'], label='ayL', color='g', linewidth=linewidth)
        plt.plot(data['azL'], label='azL', color='b', linewidth=linewidth)
        plt.plot(data['step_cycleL'], label='azL', color='C1', linewidth=linewidth)
        plt.title('L三轴加速度',fontsize=fontsize)
        plt.xlabel('时间',fontsize=fontsize)
        plt.ylabel('归一化值',fontsize=fontsize)
        plt.legend(fontsize=fontsize)
        plt.grid(True)
        plt.tick_params(labelsize = tick_labelsize)  # 设置坐标轴刻度字体大小

        # 子图2: L三轴角速度
        plt.subplot(4, 1, 2)
        plt.plot(data['gxL'], label='gxL', color='r', linewidth=linewidth)
        plt.plot(data['gyL'], label='gyL', color='g', linewidth=linewidth)
        plt.plot(data['gzL'], label='gzL', color='b', linewidth=linewidth)

        plt.title('L三轴角速度',fontsize=fontsize)
        plt.xlabel('时间',fontsize=fontsize)
        plt.ylabel('归一化值',fontsize=fontsize)
        plt.legend(fontsize=fontsize)
        plt.grid(True)
        plt.tick_params(labelsize = tick_labelsize)   # 设置坐标轴刻度字体大小

        # 子图3: R三轴加速度
        plt.subplot(4, 1, 3)

        plt.plot(data['axR'], label='axR', color='m', linewidth=linewidth)
        plt.plot(data['ayR'], label='ayR', color='c', linewidth=linewidth)
        plt.plot(data['azR'], label='azR', color='y', linewidth=linewidth)
        plt.title('R三轴角速度',fontsize=fontsize)
        plt.xlabel('时间',fontsize=fontsize)
        plt.ylabel('归一化值',fontsize=fontsize)
        plt.legend(fontsize=fontsize)
        plt.grid(True)
        plt.tick_params(labelsize = tick_labelsize)   # 设置坐标轴刻度字体大小

        # 子图4: R三轴角速度
        plt.subplot(4, 1, 4)
        plt.plot(data['gxR'], label='gxR', color='m', linewidth=linewidth)
        plt.plot(data['gyR'], label='gyR', color='c', linewidth=linewidth)
        plt.plot(data['gzR'], label='gzR', color='y', linewidth=linewidth)
        plt.title('R三轴角速度',fontsize=fontsize)
        plt.xlabel('时间',fontsize=fontsize)
        plt.ylabel('归一化值',fontsize=fontsize)
        plt.legend(fontsize=fontsize)
        plt.grid(True)
        plt.tick_params(labelsize = tick_labelsize)   # 设置坐标轴刻度字体大小

        # 显示图形
        plt.tight_layout()
        # plt.show()

        # 保存图像（可选）
        plt.savefig(fr'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\data\plt1\old\{p_name}_{label}.png')


