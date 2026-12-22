import cycle_feature.data.mytool as mytool
import os
import pandas as pd
import numpy as np

def get_seq_data():
    odir = r'P:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\data\data1207'
    setList = mytool.get_files_recursively(odir)
    outdata = []
    data_pair = []
    seq_label = []
    name = []
    for i in setList[:]:
        if i.endswith('csv'):
            f_dir = os.path.dirname(i)
            f_name = os.path.basename(i).split('_')
            p_name = f_name[0]
            label = f_name[-1][:-4]
            if  label=='off':
                name.append(p_name)
                data0 = pd.read_csv(i)
                data1 = pd.read_csv(i.replace('off','on'))
                # 拼接on/off
                data = np.concatenate((data0.values, data1.values), axis=1)
                outdata.append(data)
    return outdata, name

from sklearn.cluster import (SpectralClustering, KMeans, DBSCAN,
                             AgglomerativeClustering,HDBSCAN,MeanShift,
                             AffinityPropagation,OPTICS)
from tslearn.clustering import KShape,TimeSeriesKMeans
from stumpy import mstump
import umap
from sklearn.manifold import Isomap
from sklearn.cluster import DBSCAN
from tslearn.metrics import dtw_path_from_metric


class dtw():
    def __init__(self):
        # self.model = HDBSCAN(min_cluster_size=2)

        self.model = AgglomerativeClustering(n_clusters=4)
            # SpectralClustering(n_clusters=4, affinity='precomputed')
    def _dtw_distance(self, x, y):
        """
        计算两个时间序列之间的 DTW 距离
        x: shape = (sz_x, d)
        y: shape = (sz_y, d)
        """
        path, cost = dtw_path_from_metric(x, y, metric="euclidean")
        return cost

    def _compute_pairwise_dtw(self, data):
        """
        data: shape = (n_ts, sz, d)
        returns: distance_matrix.shape = (n_ts, n_ts)
        """
        n_ts = data.shape[0]
        distances = np.zeros((n_ts, n_ts))

        for i in range(n_ts):
            for j in range(i + 1, n_ts):
                dist = self._dtw_distance(data[i], data[j])
                distances[i, j] = dist
                distances[j, i] = dist  # 对称矩阵

        return distances

    def plot_dtw_heatmap(self, distance_matrix, patient_names, labels=None):
        """
        绘制 DTW 距离热图，并可选显示聚类标签颜色条
        :param distance_matrix: (n_ts, n_ts) 的 DTW 距离矩阵
        :param patient_names: 病人名称列表
        :param labels: 聚类标签数组，shape = (n_ts,)
        """
        import seaborn as sns
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
        plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

        n_ts = len(patient_names)

        plt.figure(figsize=(10, 8))

        if labels is not None:
            unique_labels = np.unique(labels)
            cmap = plt.cm.tab10
            row_colors =[cmap(i) for i in unique_labels]

            g = sns.clustermap(
                distance_matrix,
                cmap='viridis',
                xticklabels=patient_names,
                yticklabels=patient_names,
                row_colors=row_colors,
                cbar_kws={'label': 'DTW Distance'},
                figsize=(10, 8)
            )
        else:
            sns.heatmap(
                distance_matrix,
                cmap='viridis',
                xticklabels=patient_names,
                yticklabels=patient_names,
                cbar_kws={'label': 'DTW Distance'}
            )

        plt.title("DTW Distance Matrix Heatmap")
        plt.xticks(rotation=90)
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.show()
    def predict(self, data):
        """
        data: shape = (n_ts, sz, d)
        返回每个样本的聚类标签
        """
        data = (data - np.min(data, axis=(0, 1))) / (
                  np.max(data, axis=(0, 1)) - np.min(data, axis=(0, 1)))
        distance_matrix = self._compute_pairwise_dtw(data)

        distance_matrix_normalized = distance_matrix / (distance_matrix.max() + 1e-8)

        S = np.exp(-distance_matrix_normalized ** 2 / 0.1)
        labels = self.model.fit_predict(S)
        # labels = self.model.fit_predict(distance_matrix)
        # Step 3: 绘制热图
        self.plot_dtw_heatmap(distance_matrix, patient_names
                              # ,labels
                              )
        return labels




class umap_km():
    def __init__(self):
        self.model1 = umap.UMAP(n_components=30)
        self.model2 =  KMeans(n_clusters=4)
    def  predict(self, data):
        data = data.reshape(data.shape[0], -1)
        data = self.model1.fit_transform(data)
        labels = self.model2.fit_predict(data)
        return labels

class timeseries():
    def __init__(self):
        self.model =  TimeSeriesKMeans(n_clusters=4, metric="dtw")
    def  predict(self, data):
        labels = self.model.fit_predict(data)
        return labels

class optics():
    def __init__(self):
        self.model = OPTICS(min_samples=3)
    def  predict(self, data):
        data = data.reshape(data.shape[0], -1)
        labels = self.model.fit_predict(data)
        return labels

class affinity():
    def __init__(self):
        self.model = AffinityPropagation()
    def  predict(self, data):
        data = data.reshape(data.shape[0], -1)
        labels = self.model.fit_predict(data)
        return labels

class meanshift():     # 这个一个分一类
    def __init__(self):
        self.model = MeanShift(bandwidth=1)
    def  predict(self, data):
        data = data.reshape(data.shape[0], -1)
        labels = self.model.fit_predict(data)
        return labels




class kshape():
    def __init__(self):
        self.model =  KShape(n_clusters=2)
    def  predict(self, data):
        # truncated_fileArray = data.reshape(data.shape[0], -1)
        data = (data - np.min(data, axis=(0, 1))) / (
                  np.max(data, axis=(0, 1)) - np.min(data, axis=(0, 1)))
        labels = self.model.fit_predict(data)
        return labels



class ms():
    def  predict(self, data):
        data=data.transpose(0,2,1)
        n_samples, n_timesteps, n_features = data.shape
        all_mp_features = []
        window_size = 51
        for i in range(n_samples):
            ts = data[i]
            mp, _ = mstump(ts, m=window_size)
            mp_feature = mp.mean(axis=0)
            all_mp_features.append(mp_feature)
        all_mp_features = np.array(all_mp_features)
        optimal_k = 4
        kmeans = KMeans(n_clusters=optimal_k, n_init=10, random_state=42)
        labels = kmeans.fit_predict(all_mp_features)
        return labels


class kmeans():
    def __init__(self):
        self.model = KMeans(n_clusters=4, random_state=0)
    def  predict(self, data):
        truncated_fileArray = data.reshape(data.shape[0], -1)
        labels = self.model.fit_predict(truncated_fileArray)
        return labels


class SpectralC():
    def __init__(self):
        self.model = SpectralClustering(n_clusters=2, affinity='nearest_neighbors', random_state=0)
    def predict(self, data):
        truncated_fileArray = data.reshape(data.shape[0], -1)
        labels = self.model.fit_predict(truncated_fileArray)
        return labels

class Dbscan():
    def __init__(self):
        self.model = DBSCAN(eps=0.5, min_samples=5)
    def predict(self, data):
        truncated_fileArray = data.reshape(data.shape[0], -1)
        labels = self.model.fit_predict(truncated_fileArray)
        return labels


class HDbscan():
    def __init__(self):
        self.model = HDBSCAN(min_cluster_size=2)
    def predict(self, data):
        truncated_fileArray = data.reshape(data.shape[0], -1)
        labels = self.model.fit_predict(truncated_fileArray)
        return labels



class AgglomerativeC():
    def __init__(self):
        self.model = AgglomerativeClustering(n_clusters=4)
    def predict(self, data):
        truncated_fileArray = data.reshape(data.shape[0], -1)
        labels = self.model.fit_predict(truncated_fileArray)
        return labels



cluster_methods = {
    'dtw':dtw(),
    'umap_km':umap_km(),
    'TimeSeriesKMeans':timeseries(),
    'OPTICS':optics(),
    'AffinityPropagation':affinity(),
    'MeanShift':meanshift(),
    # 'kshape':kshape(),
    # 'ms':ms(),
    'KMeans': kmeans(),
    'SpectralClustering': SpectralC(),
    'DBSCAN': Dbscan(),
    'AgglomerativeClustering': AgglomerativeC(),
    'HDBSCAN': HDbscan(),
}

# name_value_dict = {
#     "伍小军": 2,
#     "渠桂春": 3,
#     "黄燕": 4,
#     "王爱娇": 3,
#     "杨玉娥": 3,
#     "王风华": 2,
#     "张淑君": 4,
#     "张桂莲": 3,
#     "温小云": 2,
#     "索继增": 2,
#     "蔡海珍": 3,
#     "刘天真": 2,
#     "田倚和": 2,
#     "温立科": 3,
#     "侯威": 4,
#     "董晋峰": 3,
#     "苏双根": 2,
#     "任秋荣": 3,
#     "高如浓": 2,
#     "格日勒": 3,
#     "李兰娥": -1,  # 假设此处数值为空
#     "李淑媛": 2,
#     "刘东": 2,
#     "马格义": 3,
#     "石国柱": -1,  # 假设此处数值为空
#     "田国军": -1,  # 假设此处数值为空
#     "王国精": 3,
#     "王素华": 3,
#     "辛洪德": -1,  # 假设此处数值为空
#     "张东华": 2,
#     "张连英": 2,
#     "张琪": -1,  # 假设此处数值为空
#     "赵敏": -1,  # 假设此处数值为空
#     "周关胜": 3
# }  # 真实标签


name_value_dict = {
    "伍小军": (2, (55, 51), 20, (52, 32), 0.38),
    "渠桂春": (3, (56, 50), 18, (60, 31), 0.58),
    "黄燕": (4, (46, 13), 39, (60, 26), 0.53),
    "王爱娇": (3, (56, 56), 24, (70, 28), 0.60),
    "杨玉娥": (3, (53, 44), 40, (47, 21), 0.55),
    "王风华": (2, (55, 49), 29, (36, 20), 0.44),
    "张淑君": (4, (54, 38), 31, (64, 35), 0.45),
    "张桂莲": (3, (55, 35), 39, (71, 24), 0.66),
    "温小云": (2, (52, 47), 54, (82, 55), 0.33),
    "索继增": (2, (52, 45), 33, (69, 47), 0.32),
    "蔡海珍": (3, (47, 43), 49, (55, 31), 0.44),
    "刘天真": (2, (55, 49), 48, (68, 40), 0.41),
    "田倚和": (2, (55, 50), 26, (55, 29), 0.47),
    "温立科": (3, (56, 46), 42, (59, 26), 0.56),
    "侯威": (4, (51, 37), 31, (74, 28), 0.62),
    "董晋峰": (3, (54, 35), 34, (60, 26), 0.57),
    "苏双根": (2, (-1, -1), -1, (47, 30), 0.36),
    "任秋荣": (3, (53, 38), 40, (70, 42), 0.40),
    "高如浓": (2, (50, 48), 49, (58, 32), 0.45),
    "格日勒": (3, (48, 38), 57, (47, 19), 0.60),
    "李兰娥": (-1, (-1, -1), -1, (52, 32), 0.39),
    "李淑媛": (2, (56, 50), 68, (53, 24), 0.55),
    "刘东": (2, (56, 54), 18, (46, 26), 0.43),
    "马格义": (3, (51, 48), 35, (49, 24), 0.48),
    "石国柱": (-1, (-1, -1), -1, (47, 29), 0.40),
    "田国军": (-1, (-1, -1), -1, (54, 32), 0.41),
    "王国精": (3, (54, 46), 34, (84, 37), 0.56),
    "王素华": (3, (53, 47), 18, (39, 21), 0.46),
    "辛洪德": (-1, (-1, -1), -1, (47, 27), 0.42),
    "张东华": (2, (53, 42), 19, (49, 25), 0.49),
    "张连英": (2, (54, 48), 47, (38, 25), 0.34),
    "张琪": (-1, (-1, -1), -1, (39, 24), 0.39),
    "赵敏": (-1, (-1, -1), -1, (44, 31), 0.31),
    "周关胜": (3, (55, 41), 26, (77, 29), 0.62)
}


if __name__ == '__main__':
    fileList, patient_names = get_seq_data()
    min_length = min(len(data) for data in fileList)
    truncated_fileList = [data[:min_length] for data in fileList]
    truncated_fileArray = np.array(truncated_fileList)
    cluster_labels = {}
    for name, model in cluster_methods.items():
        labels = model.predict(truncated_fileArray)
        cluster_labels[name] = labels
        label_dict = dict(zip(patient_names, labels))  # 聚类标签
        cluster_true_label_map = {}
        for name1, cluster_label in label_dict.items():
            true_label = name_value_dict.get(name1, -1)
            if cluster_label not in cluster_true_label_map:
                cluster_true_label_map[cluster_label] = []
            cluster_true_label_map[cluster_label].append((name1,true_label))
        print(name)
        for cluster_label, entries in cluster_true_label_map.items():
            print(f"Cluster {cluster_label}:")
            for name1, gait_data in entries:
                padded_name = f"{name1}占" if len(name1) == 2 else name1  #
                print(f"  - {padded_name} : {gait_data}")
        print('                                ')







        import matplotlib.pyplot as plt
        sorted_names = sorted(name_value_dict.keys(),
                              key=lambda x: name_value_dict[x][-1]
                              )
        label = [label_dict[name] for name in sorted_names]
        # 定义颜色映射：比如 0 -> 'red', 1 -> 'green' 等
        color_map = {-1:'gray',0: 'red', 1: 'green', 2: 'blue', 3: 'orange', 4: 'purple', 5: 'yellow'}
        # 为每个 bar 分配颜色
        # colors = [color_map[label[i]] if name_value_dict[sorted_names[i]][-1] != -1 else 'gray' for i in
        #           range(len(label))]

        colors = [color_map.get(label_dict[sorted_names[i]], 'black') for i in range(len(label))]
        label = [i + 1 for i in label]
        y = [name_value_dict[name][-1] for name in sorted_names]
        plt.figure(figsize=(10, 8))
        plt.bar(sorted_names, y, color=colors)
        plt.xticks(rotation=45, size=8)
        plt.title(f"{name} 按属性 改善率 排序后的柱状图，y表示改善率，颜色表示聚类标签")
        plt.xlabel("病人姓名", )
        plt.ylabel("聚类标签")
        plt.tight_layout()
        plt.show()

        sorted_names = sorted(name_value_dict.keys(),
                              key=lambda x: name_value_dict[x][2]
                              )
        label = [label_dict[name] for name in sorted_names]
        # 定义颜色映射：比如 0 -> 'red', 1 -> 'green' 等
        color_map = {-1: 'gray',0: 'red', 1: 'green', 2: 'blue', 3: 'orange', 4: 'purple', 5: 'yellow', 6: 'pink'}
        # 为每个 bar 分配颜色
        # colors = [color_map[label[i]] if name_value_dict[sorted_names[i]][2] != -1 else 'gray' for i in
        #           range(len(label))]
        colors = [color_map.get(label_dict[sorted_names[i]], 'black') for i in range(len(label))]
        label = [i + 1 for i in label]
        y = [name_value_dict[name][2] for name in sorted_names]
        plt.figure(figsize=(10, 8))
        plt.bar(sorted_names, y, color=colors)
        plt.xticks(rotation=45, size=8)
        plt.title(f"{name} 按属性 PDQ39 排序后的柱状图，灰色表示空值，y表示label")
        plt.xlabel("病人姓名", )
        plt.ylabel("聚类标签")
        plt.tight_layout()
        plt.show()

        sorted_names = sorted(name_value_dict.keys(),
                              key=lambda x: name_value_dict[x][0]
                              )
        label = [label_dict[name] for name in sorted_names]
        # 定义颜色映射：比如 0 -> 'red', 1 -> 'green' 等
        color_map = {-1: 'gray', 0: 'red', 1: 'green', 2: 'blue', 3: 'orange', 4: 'purple', 5: 'yellow', 6: 'pink'}
        # 为每个 bar 分配颜色
        # colors = [color_map[name_value_dict[sorted_names[i]][0]] for i in range(len(label))]
        colors = [color_map.get(label_dict[sorted_names[i]], 'black') for i in range(len(label))]
        label = [i + 1 for i in label]
        y = [name_value_dict[name][0] for name in sorted_names]
        plt.figure(figsize=(10, 8))
        plt.bar(sorted_names, y, color=colors)
        plt.xticks(rotation=45, size=8)
        plt.title(f"{name} 按属性  病期  排序后的柱状图，颜色表示聚类，y表示 病期")
        plt.xlabel("病人姓名", )
        plt.ylabel("聚类标签")
        plt.tight_layout()
        plt.show()
        print()

        sorted_names = sorted(label_dict.keys(),
                              key=lambda x: label_dict[x]
                              )
        label = [label_dict[name] for name in sorted_names]
        color_map = {-1: 'gray', 0: 'red', 1: 'green', 2: 'blue', 3: 'orange', 4: 'purple', 5: 'yellow', 6: 'pink'}
        # 为每个 bar 分配颜色
        colors = [color_map.get(label_dict[sorted_names[i]], 'black') for i in range(len(label))]

        y = [name_value_dict[name][-1] for name in sorted_names]
        plt.figure(figsize=(10, 8))
        plt.bar(sorted_names, y, color=colors)
        plt.xticks(rotation=45, size=8)
        plt.title(f"{name}  按 聚类排序 后的柱状图，颜色表示类别 y表示改善率")
        plt.xlabel("病人姓名", )
        plt.ylabel("改善率")
        plt.tight_layout()
        plt.show()
        print()

        sorted_names = sorted(label_dict.keys(),
                              key=lambda x: label_dict[x]
                              )
        label = [label_dict[name] for name in sorted_names]
        color_map = {-1: 'gray', 0: 'red', 1: 'green', 2: 'blue', 3: 'orange', 4: 'purple', 5: 'yellow', 6: 'pink'}
        # 为每个 bar 分配颜色
        colors = [color_map.get(label_dict[sorted_names[i]], 'black') for i in range(len(label))]

        y = [name_value_dict[name][2] for name in sorted_names]
        plt.figure(figsize=(10, 8))
        plt.bar(sorted_names, y, color=colors)
        plt.xticks(rotation=45, size=8)
        plt.title(f"{name}  按 聚类排序 后的柱状图，颜色表示类别 y表示PDQ39")
        plt.xlabel("病人姓名", )
        plt.ylabel("PDQ39")
        plt.tight_layout()
        plt.show()
        print()

        sorted_names = sorted(label_dict.keys(),
                              key=lambda x: label_dict[x]
                              )
        label = [label_dict[name] for name in sorted_names]
        color_map = {-1: 'gray', 0: 'red', 1: 'green', 2: 'blue', 3: 'orange', 4: 'purple', 5: 'yellow', 6: 'pink'}
        # 为每个 bar 分配颜色
        colors = [color_map.get(label_dict[sorted_names[i]], 'black') for i in range(len(label))]

        y = [name_value_dict[name][0] for name in sorted_names]
        plt.figure(figsize=(10, 8))
        plt.bar(sorted_names, y, color=colors)
        plt.xticks(rotation=45, size=8)
        plt.title(f"{name} 按 聚类排序 后的柱状图，颜色表示类别 y表示病期")
        plt.xlabel("病人姓名", )
        plt.ylabel("病期")
        plt.tight_layout()
        plt.show()
        print()
