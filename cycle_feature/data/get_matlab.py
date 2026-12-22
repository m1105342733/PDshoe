import os

import matlab.engine
import pandas as pd
eng = matlab.engine.start_matlab()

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


odir = r'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\data\自测鞋子数据_Selected\NEW_data'
"""
补全
"""
setList = get_files_recursively(odir)

df = pd.DataFrame()
namedict = {}
n = 0



# df_re = pd.read_excel(r'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\data\自测鞋子数据_Selected\Final-自测鞋子数据统计.xlsx')

for i in setList[:]:
    if i.endswith('csv'):
        if '1765948154810863616.csv' not in i:
            continue
        f_dir = os.path.dirname(i)

        if f_dir.split('\\')[-2] not in namedict:
            namedict[f_dir.split('\\')[-2]] = n
            n = n + 1
        patinet_name = f_dir.split('\\')[-2]
        if patinet_name  in []:
            pass

        label = 'off' if ('基线' in f_dir.split('\\')[-1]) or ('off' in f_dir.split('\\')[-1]) else 'on'

        outname = 'F:\yanProject\Bioinformatics_Group\\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\data\data2_copy'+ '\\' + patinet_name + '_' + label + '.csv'

        eng.my_compute_acc_euler_app(i, outname,nargout=0)