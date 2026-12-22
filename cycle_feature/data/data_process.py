import os

import matplotlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import cycle_feature.data.mytool as mytool

matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
matplotlib.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

def plt_filter_data(data, dir):
    plt.figure(figsize=(20, 20))

    col = list(data.columns)
    d = data.values

    for j in range(1,10):
        plt.subplot(3, 3, j)
        plt.plot(d[:,j-1], label=col[j-1], color='#50aa4b')
        plt.plot(d[:,j+9-1], label=col[j+9-1], color='#704ba3')
        # plt.legend()

        if j % 3 == 0:
            title = "acceleration"
        elif j % 3 == 1:
            title = "angular velocity"
        else:
            title = "Euler angle"

          # 设置子图的标题
        plt.title(title, fontsize=20)

        # 修改坐标刻度的字体大小
        plt.xticks(fontsize=20)
        plt.yticks(fontsize=20)

    plt.savefig(dir)


def extract_cycles_list(data):
    #extract 0
    cycle_L = []
    cycle_R = []
    temp_L_list = []
    temp_R_list = []

    L = 1

    R = 1
    for i in range(len(data)):
        if L - data.iloc[i, 6] == -1:
            cycle_L.append(temp_L_list)
            temp_L_list = []
        if R - data.iloc[i, 13] == -1:
            cycle_R.append(temp_R_list)
            temp_R_list = []
        if data.iloc[i, 6] == 0:
            temp_L_list.append(i)
        if data.iloc[i, 13] == 0:
            temp_R_list.append(i)

        L = data.iloc[i, 6]
        R = data.iloc[i, 13]
        # if L == 1 and data.iloc[i,6] == 0:
        #     cycle_L.append(i-1)
        #     temp_L = 1
        # if R == 1 and data.iloc[i,13] == 0:
        #     cycle_R.append(i-1)
        #     temp_R = 1
    return cycle_L, cycle_R


def extract_cycles_list1(data):
    cycle_L = []
    cycle_R = []
    temp_L =[]
    temp_R =[]
    diffR = data.iloc[:, 13].diff()
    diffL = data.iloc[:, 6].diff()

    for i in range(len(data)):
        temp_L.append(i)
        temp_R.append(i)
        if diffL[i] == -1:
            cycle_L.append(temp_L)
            temp_L = []

        if diffR[i] == -1:
            cycle_R.append(temp_R)
            temp_R = []

    return cycle_L,cycle_R

def extract_cycles_values(data, cycle_L, cycle_R):
    ax_L_values = []
    ay_L_values = []
    az_L_values = []
    gx_L_values = []
    gy_L_values = []
    gz_L_values = []
    ax_R_values = []
    ay_R_values = []
    az_R_values = []
    gx_R_values = []
    gy_R_values = []
    gz_R_values = []
    cycle_L_values = []
    cycle_R_values = []
    temp_L_index = 0
    temp_R_index = 0
    for i in cycle_L:
        # cycle_L_values.append(data.iloc[temp_L_index:i+1,0:7].values)
        # ax_L_values.append(data.iloc[temp_L_index:i+1,0].values)
        # ay_L_values.append(data.iloc[temp_L_index:i+1,1].values)
        # az_L_values.append(data.iloc[temp_L_index:i+1,2].values)
        # gx_L_values.append(data.iloc[temp_L_index:i+1,3].values)
        # gy_L_values.append(data.iloc[temp_L_index:i+1,4].values)
        # gz_L_values.append(data.iloc[temp_L_index:i+1,5].values)
        if len(i) <= 20:
            continue
        ax_L_values.append(data.iloc[i, 0].values)
        ay_L_values.append(data.iloc[i, 1].values)
        az_L_values.append(data.iloc[i, 2].values)
        gx_L_values.append(data.iloc[i, 3].values)
        gy_L_values.append(data.iloc[i, 4].values)
        gz_L_values.append(data.iloc[i, 5].values)
        # temp_L_index = i+1
    for i in cycle_R:
        if len(i) <= 20:
            continue
        # cycle_R_values.append(data.iloc[temp_R_index:i+1, 7:].values)
        ax_R_values.append(data.iloc[i, 7].values)
        ay_R_values.append(data.iloc[i, 8].values)
        az_R_values.append(data.iloc[i, 9].values)
        gx_R_values.append(data.iloc[i, 10].values)
        gy_R_values.append(data.iloc[i, 11].values)
        gz_R_values.append(data.iloc[i, 12].values)

        # temp_R_index = i+1

    Cycle_data = [ax_L_values, ay_L_values, az_L_values, gx_L_values, gy_L_values, gz_L_values,
                  ax_R_values, ay_R_values, az_R_values, gx_R_values, gy_R_values, gz_R_values]
    return Cycle_data


#[np.std(Cycle_data[3][i]) for i in range(len(Cycle_data[3]))]
def clear_data(Cycle_data):
    for j in range(len(Cycle_data)):
        # print(j)
        temp_list = []
        flag1 = np.array([np.std(Cycle_data[j][a]) for a in range(len(Cycle_data[j]))])
        q1 = np.percentile(flag1, 40)
        q3 = np.percentile(flag1, 95)
        m = np.mean(flag1)
        for i in range(len(flag1)):
            # if flag1[i] < q3 and flag1[i] >q1 :
            if flag1[i] > m:
                a = Cycle_data[j][i]
                if j in [0, 1, 6, 7]:
                    if mytool.check_first_five_non_positive(a):
                        a = -a

                temp_list.append(mytool.resample_waveform(a, 30))
        if temp_list==[]:

            print("error")

        Cycle_data[j] = temp_list
    mean = []
    for j in range(len(Cycle_data)):
        mean.append(mytool.mean_of_ndarray_list(Cycle_data[j]))

    return mean


def clear_data1(Cycle_data):
    for j in range(len(Cycle_data)):
        # print(j)
        temp_list = []
        flag1 = np.array([np.std(Cycle_data[j][a]) for a in range(len(Cycle_data[j]))])
        q1 = np.percentile(flag1, 40)
        q3 = np.percentile(flag1, 95)
        m = np.mean(flag1)
        for i in range(len(flag1)):
            # if flag1[i] < q3 and flag1[i] >q1 :
            if flag1[i] > m:
                a = Cycle_data[j][i]
                if j in [0, 1, 6, 7]:
                    if mytool.check_first_five_non_positive(a):
                        a = -a

                temp_list.append(mytool.resample_waveform(a, 50))
        if temp_list==[]:

            print("error")

        Cycle_data[j] = temp_list
    min = 1000
    for i in range(len(Cycle_data)):
        if min > len(Cycle_data[i]):
            min = len(Cycle_data[i])
    for i in range(len(Cycle_data)):
        Cycle_data[i] = Cycle_data[i][:min]

    c = np.array(Cycle_data).reshape(12,-1)


    return c
class dateSet:
    def __init__(self):
        self.gait_data = None
        self.get_gait()
        self.data,self.data_pair,self.label = self.get_seq_data()

        self.score = self.get_Score()
        self.columns_to_normalize = ['axL', 'ayL', 'azL', 'gxL', 'gyL', 'gzL', 'axR', 'ayR', 'azR', 'gxR', 'gyR',
                                     'gzR']
        # self.data = self.data[:,[0,1,2,3,4,5,6,7,8,9,10,11],:]
        self.normalize_data()
        # self.data = self.data.reshape(self.data.shape[0]*2,2,-1,-1)
        self.ir= self.get_Improve_Rate()
        self.Ir = np.array(self.ir)[:,1].astype(float)
        self.flodList_r = self.splitData_r()
        self.flodList_c = self.splitData_c()

    def splitData_r(self):
        from sklearn.model_selection import KFold, StratifiedKFold
        kfold = KFold(n_splits=5, shuffle=True, random_state=42)
        flodList = []
        for flod_k, (train_indices, test_indices) in enumerate(kfold.split(self.Ir)):
            flodList.append([train_indices, test_indices])
        return flodList

    def splitData_c(self):
        from sklearn.model_selection import KFold, StratifiedKFold
        kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        flodList = []
        for flod_k, (train_indices, test_indices) in enumerate(kfold.split(self.data, self.label)):
            flodList.append([train_indices, test_indices])
        return flodList

    def get_data_r(self,k):
        train_index, test_index = self.flodList_r[k][0], self.flodList_r[k][1]

        train_data = []
        test_data = []
        train_ir = []
        test_ir = []

        train_gait = []
        test_gait = []

        for i in train_index:

            sub_name = self.ir[i][0]
            on_i =self.data_pair.index((sub_name,'on'))
            off_i = self.data_pair.index((sub_name, 'off'))
            train_data.append(self.data[off_i])
            train_data.append(self.data[on_i])
            train_ir.append(self.Ir[i])
            train_gait.append(
                self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == 'off')].iloc[:,
                4:-1].values.squeeze())
            train_gait.append(
                self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == 'on')].iloc[:,
                4:-1].values.squeeze())

        for i in test_index:

            sub_name = self.ir[i][0]
            on_i = self.data_pair.index((sub_name, 'on'))
            off_i = self.data_pair.index((sub_name, 'off'))
            test_data.append(self.data[off_i])
            test_data.append(self.data[on_i])
            test_ir.append(self.Ir[i])

            test_gait.append(
                self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == 'off')].iloc[:, 4:-1].values.squeeze())
            test_gait.append(
                self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == 'on')].iloc[:, 4:-1].values.squeeze())

        train_data = np.array(train_data)
        test_data = np.array(test_data)
        train_ir = np.array(train_ir)
        test_ir = np.array(test_ir)
        train_gait = np.array(train_gait).astype(float)
        test_gait = np.array(test_gait).astype(float)

        return train_data, test_data, train_ir, test_ir,train_gait,test_gait

    def get_data_c(self, k):
        train_index, test_index = self.flodList_c[k][0], self.flodList_c[k][1]

        train_data = []
        test_data = []
        train_label = []
        test_label = []

        train_gait = []
        test_gait = []

        for i in train_index:
            sub_name = self.data_pair[i][0]
            on_off = self.data_pair[i][1]
            label = self.label[i]
            train_label.append(label)
            data_i = self.data_pair.index((sub_name, on_off))
            train_data.append(self.data[data_i])


            train_gait.append(
                self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == on_off)].iloc[:,
                4:-1].values.squeeze())


        for i in test_index:
            sub_name = self.data_pair[i][0]
            on_off = self.data_pair[i][1]
            label = self.label[i]
            test_label.append(label)

            data_i = self.data_pair.index((sub_name, on_off))
            test_data.append(self.data[data_i])

            test_gait.append(
                self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == on_off)].iloc[:,
                4:-1].values.squeeze())


        train_data = np.array(train_data)
        test_data = np.array(test_data)
        test_label = np.array(test_label).squeeze()
        train_label = np.array(train_label).squeeze()
        train_gait = np.array(train_gait).astype(float)
        test_gait = np.array(test_gait).astype(float)

        return train_data, test_data, train_label, test_label, train_gait, test_gait


    def get_data_s(self, k):
        train_index, test_index = self.flodList_c[k][0], self.flodList_c[k][1]

        train_data = []
        test_data = []
        train_score= []
        test_score = []

        train_gait = []
        test_gait = []

        for i in train_index:
            sub_name = self.data_pair[i][0]
            on_off = self.data_pair[i][1]
            score = self.score[i]
            train_score.append(score)
            data_i = self.data_pair.index((sub_name, on_off))
            train_data.append(self.data[data_i])


            train_gait.append(
                self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == on_off)].iloc[:,
                4:-1].values.squeeze())


        for i in test_index:
            sub_name = self.data_pair[i][0]
            on_off = self.data_pair[i][1]
            score = self.score[i]
            test_score.append(score)

            data_i = self.data_pair.index((sub_name, on_off))
            test_data.append(self.data[data_i])

            test_gait.append(
                self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == on_off)].iloc[:,
                4:-1].values.squeeze())


        train_data = np.array(train_data)
        test_data = np.array(test_data)
        test_score = np.array(test_score).squeeze()
        train_score = np.array(train_score).squeeze()
        train_gait = np.array(train_gait).astype(float)
        test_gait = np.array(test_gait).astype(float)

        return train_data, test_data, train_score, test_score, train_gait, test_gait



    def normalize_data(self):
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
        normalized_data = np.zeros_like(self.data)
        # 对每个 (38, 30) 的切片进行归一化
        for i in range(self.data.shape[1]):
            # 提取第 i 个 (38, 30) 的切片
            slice_data = self.data[:, i, :]
            flat_slice = slice_data.reshape(-1, 1)

            # 对切片进行归一化
            normalized_flat_slice = scaler.fit_transform(flat_slice)
            # 将归一化后的数组重塑回 (38, 30) 的形状
            normalized_slice = normalized_flat_slice.reshape(slice_data.shape)

            # 将归一化后的切片放回原位置
            normalized_data[:, i, :] = normalized_slice
        self.data = normalized_data

    def get_seq_data(self):
        odir = r'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\data\data1'
        setList = mytool.get_files_recursively(odir)

        outdata = []

        data_pair = []

        seq_label = []

        for i in setList:
            if i.endswith('csv'):
                f_dir = os.path.dirname(i)
                f_name = os.path.basename(i).split('_')
                p_name = f_name[0]
                label = f_name[-1][:-4]

                data = pd.read_csv(i)

                # 提取需要归一化的列
                columns_to_normalize = ['axL', 'ayL', 'azL', 'gxL', 'gyL', 'gzL', 'axR', 'ayR', 'azR', 'gxR', 'gyR',
                                        'gzR']
                # 归一化数据
                #  for col in columns_to_normalize:
                #      data[col] = (data[col] - data[col].min()) / (data[col].max() - data[col].min())

                cycle_L, cycle_R = extract_cycles_list(data)
                Cycle_data = extract_cycles_values(data, cycle_L, cycle_R)
                mean = clear_data(Cycle_data)
                outdata.append(mean)
                data_pair.append((p_name, label))
                seq_label.append(0 if label == 'off' else 1)
        outdata = np.array(outdata)[:,[0,1,2,3,4,5,6,7,8,9,10,11],:]
        return outdata, data_pair, np.array(seq_label)




    def get_gait(self):
        f = r'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\data\自测鞋子数据_Selected\自测鞋子数据_Selected——步态参数对比结果.csv'
        df = pd.read_csv(f)
        c = list(df.columns)
        c1 = c[2:-2]
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
        df = df.iloc[2:, :]
        df[c1] = scaler.fit_transform(df[c1].values)


        self.gait_data = df
    def get_Improve_Rate(self):

        Ir = []
        temp = []
        df_re = pd.read_excel(
            r'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\data'
            r'\自测鞋子数据_Selected\Final-自测鞋子数据统计.xlsx')

        for i, j in self.data_pair:

            if i not in temp:
                temp.append(i)
                Ir.append((i,df_re[df_re['姓名'] == i].iloc[:, -1].values[0]))

        return Ir




    def get_Score(self):

        score = []

        df_re = pd.read_excel(
            r'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\data'
            r'\自测鞋子数据_Selected\Final-自测鞋子数据统计.xlsx')

        from sklearn.preprocessing import MinMaxScaler as Scaler
        scaler = Scaler()

        df_re[['Off', 'On']] = scaler.fit_transform(df_re[['Off', 'On']].values.reshape(-1,1)).reshape(-1,2)

        for i, j in self.data_pair:

            score.append(df_re[df_re['姓名'] == i].loc[:, j.title()].values[0])

        return np.array(score)

class dateSet1118:
    def __init__(self):
        self.gait_data = None
        # self.get_gait()
        self.data,self.data_pair,self.label = self.get_seq_data()

        self.score = self.get_Score()
        self.columns_to_normalize = ['axL', 'ayL', 'azL', 'gxL', 'gyL', 'gzL', 'axR', 'ayR', 'azR', 'gxR', 'gyR',
                                     'gzR']
        # self.data = self.data[:,[0,1,2,3,4,5,6,7,8,9,10,11],:]
        self.normalize_data()
        # self.data1 = self.data.reshape(self.data.shape[0]*2,2,-1,-1)
        self.ir= self.get_Improve_Rate()
        self.Ir = np.array(self.ir)[:,1].astype(float)
        self.flodList_r = self.splitData_r()
        self.flodList_c = self.splitData_c()

    def splitData_r(self):
        from sklearn.model_selection import KFold, StratifiedKFold
        kfold = KFold(n_splits=5, shuffle=True, random_state=42)
        flodList = []
        for flod_k, (train_indices, test_indices) in enumerate(kfold.split(self.Ir)):
            flodList.append([train_indices, test_indices])
        return flodList

    def splitData_c(self):
        from sklearn.model_selection import KFold, StratifiedKFold
        kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        flodList = []
        for flod_k, (train_indices, test_indices) in enumerate(kfold.split(self.data, self.label)):
            flodList.append([train_indices, test_indices])
        return flodList



    def write_kfold(self,k):
        train_index, test_index = self.flodList_c[k][0], self.flodList_c[k][1]

        train_data = []
        test_data = []
        train_label = []
        test_label = []

        train_score= []
        test_score = []


        for i in train_index:
            sub_name = self.data_pair[i][0]
            on_off = self.data_pair[i][1]
            label = self.label[i]
            score = self.score[i]
            train_score.append(score)
            train_label.append(label)
            data_i = self.data_pair.index((sub_name, on_off))
            train_data.append(self.data[data_i])


        for i in test_index:
            sub_name = self.data_pair[i][0]
            on_off = self.data_pair[i][1]
            label = self.label[i]
            test_label.append(label)
            score = self.score[i]
            test_score.append(score)

            data_i = self.data_pair.index((sub_name, on_off))
            test_data.append(self.data[data_i])

        train_data = np.array(train_data)
        test_data = np.array(test_data)
        test_label = np.array(test_label).squeeze()
        train_label = np.array(train_label).squeeze()
        train_score = np.array(train_score).squeeze()
        test_score = np.array(test_score).squeeze()

        train_all = np.concatenate([train_score.reshape(len(train_score),1),train_label.reshape(len(train_label),1),train_data.reshape(train_data.shape[0],-1)],axis=1)
        test_all = np.concatenate([test_score.reshape(len(test_score),1),test_label.reshape(len(test_label),1),test_data.reshape(test_data.shape[0],-1)],axis=1)

        col = ['score','label']+[nnn for nnn in range(360)]

        df_train = pd.DataFrame(train_all,columns=col)
        df_test = pd.DataFrame(test_all,columns=col)

        df_test.to_csv(rf'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\data\fake_r_data1\kflod{k+1}\true_test.csv',index=False)
        df_train.to_csv(rf'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\data\fake_r_data1\kflod{k+1}\data_enhance.csv',index=False)






    def get_data_r(self,k):
        train_index, test_index = self.flodList_r[k][0], self.flodList_r[k][1]

        train_data = []
        test_data = []
        train_ir = []
        test_ir = []

        train_gait = []
        test_gait = []

        for i in train_index:

            sub_name = self.ir[i][0]
            on_i =self.data_pair.index((sub_name,'on'))
            off_i = self.data_pair.index((sub_name, 'off'))
            train_data.append(self.data[off_i])
            train_data.append(self.data[on_i])
            train_ir.append(self.Ir[i])
            # train_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == 'off')].iloc[:,
            #     4:-1].values.squeeze())
            # train_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == 'on')].iloc[:,
            #     4:-1].values.squeeze())

        for i in test_index:

            sub_name = self.ir[i][0]
            on_i = self.data_pair.index((sub_name, 'on'))
            off_i = self.data_pair.index((sub_name, 'off'))
            test_data.append(self.data[off_i])
            test_data.append(self.data[on_i])
            test_ir.append(self.Ir[i])

            # test_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == 'off')].iloc[:, 4:-1].values.squeeze())
            # test_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == 'on')].iloc[:, 4:-1].values.squeeze())

        train_data = np.array(train_data)
        test_data = np.array(test_data)
        train_ir = np.array(train_ir)
        test_ir = np.array(test_ir)
        train_gait = np.array(train_gait).astype(float)
        test_gait = np.array(test_gait).astype(float)

        return train_data, test_data, train_ir, test_ir,train_data, test_data

    def get_data_c(self, k):
        train_index, test_index = self.flodList_c[k][0], self.flodList_c[k][1]

        train_data = []
        test_data = []
        train_label = []
        test_label = []

        train_gait = []
        test_gait = []

        for i in train_index:
            sub_name = self.data_pair[i][0]
            on_off = self.data_pair[i][1]
            label = self.label[i]
            train_label.append(label)
            data_i = self.data_pair.index((sub_name, on_off))
            train_data.append(self.data[data_i])


            # train_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == on_off)].iloc[:,
            #     4:-1].values.squeeze())


        for i in test_index:
            sub_name = self.data_pair[i][0]
            on_off = self.data_pair[i][1]
            label = self.label[i]
            test_label.append(label)

            data_i = self.data_pair.index((sub_name, on_off))
            test_data.append(self.data[data_i])

            # test_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == on_off)].iloc[:,
            #     4:-1].values.squeeze())


        train_data = np.array(train_data)
        test_data = np.array(test_data)
        test_label = np.array(test_label).squeeze()
        train_label = np.array(train_label).squeeze()
        train_gait = np.array(train_gait).astype(float)
        test_gait = np.array(test_gait).astype(float)

        return train_data, test_data, train_label, test_label, train_gait, test_gait


    def get_data_s(self, k):
        train_index, test_index = self.flodList_c[k][0], self.flodList_c[k][1]

        train_data = []
        test_data = []
        train_score= []
        test_score = []

        train_gait = []
        test_gait = []

        for i in train_index:
            sub_name = self.data_pair[i][0]
            on_off = self.data_pair[i][1]
            score = self.score[i]
            train_score.append(score)
            data_i = self.data_pair.index((sub_name, on_off))
            train_data.append(self.data[data_i])


            # train_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == on_off)].iloc[:,
            #     4:-1].values.squeeze())


        for i in test_index:
            sub_name = self.data_pair[i][0]
            on_off = self.data_pair[i][1]
            score = self.score[i]
            test_score.append(score)

            data_i = self.data_pair.index((sub_name, on_off))
            test_data.append(self.data[data_i])

            # test_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == on_off)].iloc[:,
            #     4:-1].values.squeeze())


        train_data = np.array(train_data)
        test_data = np.array(test_data)
        test_score = np.array(test_score).squeeze()
        train_score = np.array(train_score).squeeze()
        train_gait = np.array(train_gait).astype(float)
        test_gait = np.array(test_gait).astype(float)

        return train_data, test_data, train_score, test_score, train_gait, test_gait



    def normalize_data(self):
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
        normalized_data = np.zeros_like(self.data)
        # 对每个 (38, 30) 的切片进行归一化
        for i in range(self.data.shape[1]):
            # 提取第 i 个 (38, 30) 的切片
            slice_data = self.data[:, i, :]
            flat_slice = slice_data.reshape(-1, 1)

            # 对切片进行归一化
            normalized_flat_slice = scaler.fit_transform(flat_slice)
            # 将归一化后的数组重塑回 (38, 30) 的形状
            normalized_slice = normalized_flat_slice.reshape(slice_data.shape)

            # 将归一化后的切片放回原位置
            normalized_data[:, i, :] = normalized_slice
        self.data = normalized_data

    def get_seq_data(self):
        odir = r'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\data\data1118'
        setList = mytool.get_files_recursively(odir)

        outdata = []

        data_pair = []

        seq_label = []

        for i in setList[:]:
            if i.endswith('csv'):
                f_dir = os.path.dirname(i)
                f_name = os.path.basename(i).split('_')
                # print(f_name)
                p_name = f_name[0]
                label = f_name[-1][:-4]

                data = pd.read_csv(i)

                # 提取需要归一化的列
                columns_to_normalize = ['axL', 'ayL', 'azL', 'gxL', 'gyL', 'gzL', 'axR', 'ayR', 'azR', 'gxR', 'gyR',
                                        'gzR']
                # 归一化数据
                #  for col in columns_to_normalize:
                #      data[col] = (data[col] - data[col].min()) / (data[col].max() - data[col].min())

                cycle_L, cycle_R = extract_cycles_list(data)
                Cycle_data = extract_cycles_values(data, cycle_L, cycle_R)
                mean = clear_data(Cycle_data)
                outdata.append(mean)
                data_pair.append((p_name, label))
                seq_label.append(0 if label == 'off' else 1)
        outdata = np.array(outdata)[:,[0,1,2,3,4,5,6,7,8,9,10,11],:]
        return outdata, data_pair, np.array(seq_label)




    def get_gait(self):
        f = r'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\data\自测鞋子数据_Selected\自测鞋子数据_Selected——步态参数对比结果.csv'
        df = pd.read_csv(f)
        c = list(df.columns)
        c1 = c[2:-2]
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
        df = df.iloc[2:, :]
        df[c1] = scaler.fit_transform(df[c1].values)


        self.gait_data = df
    def get_Improve_Rate(self):

        Ir = []
        temp = []
        df_re = pd.read_excel(
            r'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\data'
            r'\自测鞋子数据_Selected\Final-自测鞋子数据统计.xlsx')

        for i, j in self.data_pair:

            if i not in temp:
                temp.append(i)
                Ir.append((i,df_re[df_re['姓名'] == i].iloc[:, -1].values[0]))

        return Ir




    def get_Score(self):

        score = []

        df_re = pd.read_excel(
            r'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\data'
            r'\自测鞋子数据_Selected\Final-自测鞋子数据统计.xlsx')

        from sklearn.preprocessing import MinMaxScaler as Scaler
        scaler = Scaler()

        df_re[['Off', 'On']] = scaler.fit_transform(df_re[['Off', 'On']].values.reshape(-1,1)).reshape(-1,2)

        for i, j in self.data_pair:

            score.append(df_re[df_re['姓名'] == i].loc[:, j.title()].values[0])

        return np.array(score)

class dateSet1118_2:
    def __init__(self):
        self.gait_data = None
        # self.get_gait()
        self.data,self.data_pair,self.label = self.get_seq_data()

        self.score = self.get_Score()
        self.columns_to_normalize = ['axL', 'ayL', 'azL', 'gxL', 'gyL', 'gzL', 'axR', 'ayR', 'azR', 'gxR', 'gyR',
                                     'gzR']
        # self.data = self.data[:,[0,1,2,3,4,5,6,7,8,9,10,11],:]
        self.normalize_data()
        # self.data1 = self.data.reshape(self.data.shape[0]*2,2,-1,-1)
        self.ir= self.get_Improve_Rate()
        self.Ir = np.array(self.ir)[:,1].astype(float)
        self.flodList_r = self.splitData_r()
        self.flodList_c = self.splitData_c()

    def splitData_r(self):
        from sklearn.model_selection import KFold, StratifiedKFold
        kfold = KFold(n_splits=5, shuffle=True, random_state=42)
        flodList = []
        for flod_k, (train_indices, test_indices) in enumerate(kfold.split(self.Ir)):
            flodList.append([train_indices, test_indices])
        return flodList

    def splitData_c(self):
        from sklearn.model_selection import KFold, StratifiedKFold
        kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        flodList = []
        for flod_k, (train_indices, test_indices) in enumerate(kfold.split(self.data, self.label)):
            flodList.append([train_indices, test_indices])
        return flodList



    def write_kfold(self,k):
        train_index, test_index = self.flodList_c[k][0], self.flodList_c[k][1]

        train_data = []
        test_data = []
        train_label = []
        test_label = []

        train_score= []
        test_score = []


        for i in train_index:
            sub_name = self.data_pair[i][0]
            on_off = self.data_pair[i][1]
            label = self.label[i]
            score = self.score[i]
            train_score.append(score)
            train_label.append(label)
            data_i = self.data_pair.index((sub_name, on_off))
            train_data.append(self.data[data_i])


        for i in test_index:
            sub_name = self.data_pair[i][0]
            on_off = self.data_pair[i][1]
            label = self.label[i]
            test_label.append(label)
            score = self.score[i]
            test_score.append(score)

            data_i = self.data_pair.index((sub_name, on_off))
            test_data.append(self.data[data_i])

        train_data = np.array(train_data)
        test_data = np.array(test_data)
        test_label = np.array(test_label).squeeze()
        train_label = np.array(train_label).squeeze()
        train_score = np.array(train_score).squeeze()
        test_score = np.array(test_score).squeeze()

        train_all = np.concatenate([train_score.reshape(len(train_score),1),train_label.reshape(len(train_label),1),train_data.reshape(train_data.shape[0],-1)],axis=1)
        test_all = np.concatenate([test_score.reshape(len(test_score),1),test_label.reshape(len(test_label),1),test_data.reshape(test_data.shape[0],-1)],axis=1)

        col = ['score','label']+[nnn for nnn in range(360)]

        df_train = pd.DataFrame(train_all,columns=col)
        df_test = pd.DataFrame(test_all,columns=col)

        df_test.to_csv(rf'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\data\fake_r_data1\kflod{k+1}\true_test.csv',index=False)
        df_train.to_csv(rf'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\data\fake_r_data1\kflod{k+1}\data_enhance.csv',index=False)






    def get_data_r(self,k):
        train_index, test_index = self.flodList_r[k][0], self.flodList_r[k][1]

        train_data = []
        test_data = []
        train_ir = []
        test_ir = []

        train_gait = []
        test_gait = []

        for i in train_index:

            sub_name = self.ir[i][0]
            on_i =self.data_pair.index((sub_name,'on'))
            off_i = self.data_pair.index((sub_name, 'off'))
            train_data.append(self.data[off_i])
            train_data.append(self.data[on_i])
            train_ir.append(self.Ir[i])
            # train_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == 'off')].iloc[:,
            #     4:-1].values.squeeze())
            # train_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == 'on')].iloc[:,
            #     4:-1].values.squeeze())

        for i in test_index:

            sub_name = self.ir[i][0]
            on_i = self.data_pair.index((sub_name, 'on'))
            off_i = self.data_pair.index((sub_name, 'off'))
            test_data.append(self.data[off_i])
            test_data.append(self.data[on_i])
            test_ir.append(self.Ir[i])

            # test_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == 'off')].iloc[:, 4:-1].values.squeeze())
            # test_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == 'on')].iloc[:, 4:-1].values.squeeze())

        train_data = np.array(train_data)
        test_data = np.array(test_data)
        train_ir = np.array(train_ir)
        test_ir = np.array(test_ir)
        train_gait = np.array(train_gait).astype(float)
        test_gait = np.array(test_gait).astype(float)

        return train_data, test_data, train_ir, test_ir,train_data, test_data

    def get_data_c(self, k):
        train_index, test_index = self.flodList_c[k][0], self.flodList_c[k][1]

        train_data = []
        test_data = []
        train_label = []
        test_label = []

        train_gait = []
        test_gait = []

        for i in train_index:
            sub_name = self.data_pair[i][0]
            on_off = self.data_pair[i][1]
            label = self.label[i]
            train_label.append(label)
            data_i = self.data_pair.index((sub_name, on_off))
            train_data.append(self.data[data_i])


            # train_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == on_off)].iloc[:,
            #     4:-1].values.squeeze())


        for i in test_index:
            sub_name = self.data_pair[i][0]
            on_off = self.data_pair[i][1]
            label = self.label[i]
            test_label.append(label)

            data_i = self.data_pair.index((sub_name, on_off))
            test_data.append(self.data[data_i])

            # test_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == on_off)].iloc[:,
            #     4:-1].values.squeeze())


        train_data = np.array(train_data)
        test_data = np.array(test_data)
        test_label = np.array(test_label).squeeze()
        train_label = np.array(train_label).squeeze()
        train_gait = np.array(train_gait).astype(float)
        test_gait = np.array(test_gait).astype(float)

        return train_data, test_data, train_label, test_label, train_gait, test_gait


    def get_data_s(self, k):
        train_index, test_index = self.flodList_c[k][0], self.flodList_c[k][1]

        train_data = []
        test_data = []
        train_score= []
        test_score = []

        train_gait = []
        test_gait = []

        for i in train_index:
            sub_name = self.data_pair[i][0]
            on_off = self.data_pair[i][1]
            score = self.score[i]
            train_score.append(score)
            data_i = self.data_pair.index((sub_name, on_off))
            train_data.append(self.data[data_i])


            # train_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == on_off)].iloc[:,
            #     4:-1].values.squeeze())


        for i in test_index:
            sub_name = self.data_pair[i][0]
            on_off = self.data_pair[i][1]
            score = self.score[i]
            test_score.append(score)

            data_i = self.data_pair.index((sub_name, on_off))
            test_data.append(self.data[data_i])

            # test_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == on_off)].iloc[:,
            #     4:-1].values.squeeze())


        train_data = np.array(train_data)
        test_data = np.array(test_data)
        test_score = np.array(test_score).squeeze()
        train_score = np.array(train_score).squeeze()
        train_gait = np.array(train_gait).astype(float)
        test_gait = np.array(test_gait).astype(float)

        return train_data, test_data, train_score, test_score, train_gait, test_gait



    def normalize_data(self):
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
        normalized_data = np.zeros_like(self.data)
        # 对每个 (38, 30) 的切片进行归一化
        for i in range(self.data.shape[1]):
            # 提取第 i 个 (38, 30) 的切片
            slice_data = self.data[:, i, :]
            flat_slice = slice_data.reshape(-1, 1)

            # 对切片进行归一化
            normalized_flat_slice = scaler.fit_transform(flat_slice)
            # 将归一化后的数组重塑回 (38, 30) 的形状
            normalized_slice = normalized_flat_slice.reshape(slice_data.shape)

            # 将归一化后的切片放回原位置
            normalized_data[:, i, :] = normalized_slice
        self.data = normalized_data

    def get_seq_data(self):
        odir = r'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\data\data2_copy'
        setList = mytool.get_files_recursively(odir)

        outdata = []

        data_pair = []

        seq_label = []

        for i in setList[:]:
            if i.endswith('csv'):
                f_dir = os.path.dirname(i)
                f_name = os.path.basename(i).split('_')
                # print(f_name)
                p_name = f_name[0]
                label = f_name[-1][:-4]

                data = pd.read_csv(i)

                # 提取需要归一化的列
                columns_to_normalize = ['axL', 'ayL', 'azL', 'gxL', 'gyL', 'gzL', 'axR', 'ayR', 'azR', 'gxR', 'gyR',
                                        'gzR']
                # 归一化数据
                #  for col in columns_to_normalize:
                #      data[col] = (data[col] - data[col].min()) / (data[col].max() - data[col].min())

                cycle_L, cycle_R = extract_cycles_list(data)
                Cycle_data = extract_cycles_values(data, cycle_L, cycle_R)
                mean = clear_data(Cycle_data)
                outdata.append(mean)
                data_pair.append((p_name, label))
                seq_label.append(0 if label == 'off' else 1)
        outdata = np.array(outdata)[:,[0,1,2,3,4,5,6,7,8,9,10,11],:]
        return outdata, data_pair, np.array(seq_label)




    def get_gait(self):
        f = r'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\data\自测鞋子数据_Selected\自测鞋子数据_Selected——步态参数对比结果.csv'
        df = pd.read_csv(f)
        c = list(df.columns)
        c1 = c[2:-2]
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
        df = df.iloc[2:, :]
        df[c1] = scaler.fit_transform(df[c1].values)


        self.gait_data = df
    def get_Improve_Rate(self):

        Ir = []
        temp = []
        df_re = pd.read_excel(
            r'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\data'
            r'\自测鞋子数据_Selected\Final-自测鞋子数据统计.xlsx')

        for i, j in self.data_pair:

            if i not in temp:
                temp.append(i)
                Ir.append((i,df_re[df_re['姓名'] == i].iloc[:, -1].values[0]))

        return Ir




    def get_Score(self):

        score = []

        df_re = pd.read_excel(
            r'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\data'
            r'\自测鞋子数据_Selected\Final-自测鞋子数据统计.xlsx')

        from sklearn.preprocessing import MinMaxScaler as Scaler
        scaler = Scaler()

        df_re[['Off', 'On']] = scaler.fit_transform(df_re[['Off', 'On']].values.reshape(-1,1)).reshape(-1,2)

        for i, j in self.data_pair:

            score.append(df_re[df_re['姓名'] == i].loc[:, j.title()].values[0])

        return np.array(score)




class dateSet1118_3:
    def __init__(self):
        self.gait_data = None
        # self.get_gait()
        self.data,self.data_pair,self.label = self.get_seq_data()

        self.score = self.get_Score()
        self.columns_to_normalize = ['axL', 'ayL', 'azL', 'gxL', 'gyL', 'gzL', 'axR', 'ayR', 'azR', 'gxR', 'gyR',
                                     'gzR']
        # self.data = self.data[:,[0,1,2,3,4,5,6,7,8,9,10,11],:]
        # self.normalize_data()
        # # self.data1 = self.data.reshape(self.data.shape[0]*2,2,-1,-1)
        # self.ir= self.get_Improve_Rate()
        # self.Ir = np.array(self.ir)[:,1].astype(float)
        # self.flodList_r = self.splitData_r()
        # self.flodList_c = self.splitData_c()

    def splitData_r(self):
        from sklearn.model_selection import KFold, StratifiedKFold
        kfold = KFold(n_splits=5, shuffle=True, random_state=42)
        flodList = []
        for flod_k, (train_indices, test_indices) in enumerate(kfold.split(self.Ir)):
            flodList.append([train_indices, test_indices])
        return flodList
    def splitData_c(self):
        from sklearn.model_selection import KFold, StratifiedKFold
        kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        flodList = []
        for flod_k, (train_indices, test_indices) in enumerate(kfold.split(self.data, self.label)):
            flodList.append([train_indices, test_indices])
        return flodList
    def write_kfold(self,k):
        train_index, test_index = self.flodList_c[k][0], self.flodList_c[k][1]

        train_data = []
        test_data = []
        train_label = []
        test_label = []

        train_score= []
        test_score = []


        for i in train_index:
            sub_name = self.data_pair[i][0]
            on_off = self.data_pair[i][1]
            label = self.label[i]
            score = self.score[i]
            train_score.append(score)
            train_label.append(label)
            data_i = self.data_pair.index((sub_name, on_off))
            train_data.append(self.data[data_i])


        for i in test_index:
            sub_name = self.data_pair[i][0]
            on_off = self.data_pair[i][1]
            label = self.label[i]
            test_label.append(label)
            score = self.score[i]
            test_score.append(score)

            data_i = self.data_pair.index((sub_name, on_off))
            test_data.append(self.data[data_i])

        train_data = np.array(train_data)
        test_data = np.array(test_data)
        test_label = np.array(test_label).squeeze()
        train_label = np.array(train_label).squeeze()
        train_score = np.array(train_score).squeeze()
        test_score = np.array(test_score).squeeze()

        train_all = np.concatenate([train_score.reshape(len(train_score),1),train_label.reshape(len(train_label),1),train_data.reshape(train_data.shape[0],-1)],axis=1)
        test_all = np.concatenate([test_score.reshape(len(test_score),1),test_label.reshape(len(test_label),1),test_data.reshape(test_data.shape[0],-1)],axis=1)

        col = ['score','label']+[nnn for nnn in range(540)]

        df_train = pd.DataFrame(train_all,columns=col)
        df_test = pd.DataFrame(test_all,columns=col)

        df_test.to_csv(rf'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\data\fake_r_data3\kflod{k+1}\true_test.csv',index=False)
        df_train.to_csv(rf'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\data\fake_r_data3\kflod{k+1}\data_enhance.csv',index=False)
    def write_df(self):

        for i,p in enumerate(self.data_pair):
            name,state = p
            df_dir = rf'data1207_绘制轨迹的数据\{name}_{state}.csv'

            data = self.data[i,:,:].T

            col = ['a_x_L','a_y_L','a_z_L',
                   'e_x_L','e_y_L','e_z_L',
                   'g_x_L','g_y_L','g_z_L',
                   'a_x_R','a_y_R','a_z_R',
                   'e_x_R','e_y_R','e_z_R',
                   'g_x_R','g_y_R','g_z_R',
                   ]

            df = pd.DataFrame(data,columns=col)


            df.to_csv(df_dir,index=False)



    def get_data_r(self,k):
        train_index, test_index = self.flodList_r[k][0], self.flodList_r[k][1]

        train_data = []
        test_data = []
        train_ir = []
        test_ir = []

        train_gait = []
        test_gait = []

        for i in train_index:

            sub_name = self.ir[i][0]
            on_i =self.data_pair.index((sub_name,'on'))
            off_i = self.data_pair.index((sub_name, 'off'))
            train_data.append(self.data[off_i])
            train_data.append(self.data[on_i])
            train_ir.append(self.Ir[i])
            # train_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == 'off')].iloc[:,
            #     4:-1].values.squeeze())
            # train_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == 'on')].iloc[:,
            #     4:-1].values.squeeze())

        for i in test_index:

            sub_name = self.ir[i][0]
            on_i = self.data_pair.index((sub_name, 'on'))
            off_i = self.data_pair.index((sub_name, 'off'))
            test_data.append(self.data[off_i])
            test_data.append(self.data[on_i])
            test_ir.append(self.Ir[i])

            # test_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == 'off')].iloc[:, 4:-1].values.squeeze())
            # test_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == 'on')].iloc[:, 4:-1].values.squeeze())

        train_data = np.array(train_data)
        test_data = np.array(test_data)
        train_ir = np.array(train_ir)
        test_ir = np.array(test_ir)
        train_gait = np.array(train_gait).astype(float)
        test_gait = np.array(test_gait).astype(float)

        return train_data, test_data, train_ir, test_ir,train_data, test_data

    def get_data_c(self, k):
        train_index, test_index = self.flodList_c[k][0], self.flodList_c[k][1]

        train_data = []
        test_data = []
        train_label = []
        test_label = []

        train_gait = []
        test_gait = []

        for i in train_index:
            sub_name = self.data_pair[i][0]
            on_off = self.data_pair[i][1]
            label = self.label[i]
            train_label.append(label)
            data_i = self.data_pair.index((sub_name, on_off))
            train_data.append(self.data[data_i])


            # train_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == on_off)].iloc[:,
            #     4:-1].values.squeeze())


        for i in test_index:
            sub_name = self.data_pair[i][0]
            on_off = self.data_pair[i][1]
            label = self.label[i]
            test_label.append(label)

            data_i = self.data_pair.index((sub_name, on_off))
            test_data.append(self.data[data_i])

            # test_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == on_off)].iloc[:,
            #     4:-1].values.squeeze())


        train_data = np.array(train_data)
        test_data = np.array(test_data)
        test_label = np.array(test_label).squeeze()
        train_label = np.array(train_label).squeeze()
        train_gait = np.array(train_gait).astype(float)
        test_gait = np.array(test_gait).astype(float)

        return train_data, test_data, train_label, test_label, train_gait, test_gait


    def get_data_s(self, k):
        train_index, test_index = self.flodList_c[k][0], self.flodList_c[k][1]

        train_data = []
        test_data = []
        train_score= []
        test_score = []

        train_gait = []
        test_gait = []

        for i in train_index:
            sub_name = self.data_pair[i][0]
            on_off = self.data_pair[i][1]
            score = self.score[i]
            train_score.append(score)
            data_i = self.data_pair.index((sub_name, on_off))
            train_data.append(self.data[data_i])


            # train_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == on_off)].iloc[:,
            #     4:-1].values.squeeze())


        for i in test_index:
            sub_name = self.data_pair[i][0]
            on_off = self.data_pair[i][1]
            score = self.score[i]
            test_score.append(score)

            data_i = self.data_pair.index((sub_name, on_off))
            test_data.append(self.data[data_i])

            # test_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == on_off)].iloc[:,
            #     4:-1].values.squeeze())


        train_data = np.array(train_data)
        test_data = np.array(test_data)
        test_score = np.array(test_score).squeeze()
        train_score = np.array(train_score).squeeze()
        train_gait = np.array(train_gait).astype(float)
        test_gait = np.array(test_gait).astype(float)

        return train_data, test_data, train_score, test_score, train_gait, test_gait



    def normalize_data(self):
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
        normalized_data = np.zeros_like(self.data)
        # 对每个 (38, 30) 的切片进行归一化
        for i in range(self.data.shape[1]):
            # 提取第 i 个 (38, 30) 的切片
            slice_data = self.data[:, i, :]
            flat_slice = slice_data.reshape(-1, 1)

            # 对切片进行归一化
            normalized_flat_slice = scaler.fit_transform(flat_slice)
            # 将归一化后的数组重塑回 (38, 30) 的形状
            normalized_slice = normalized_flat_slice.reshape(slice_data.shape)

            # 将归一化后的切片放回原位置
            normalized_data[:, i, :] = normalized_slice
        self.data = normalized_data

    def get_seq_data(self):
        odir = r'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\data\data2'
        setList = mytool.get_files_recursively(odir)

        outdata = []

        data_pair = []

        seq_label = []

        for i in setList[:]:
            if i.endswith('csv'):
                f_dir = os.path.dirname(i)
                f_name = os.path.basename(i).split('_')
                # print(f_name)
                p_name = f_name[0]
                label = f_name[-1][:-4]

                data = pd.read_csv(i)

                # 提取需要归一化的列
                columns_to_normalize = ['axL', 'ayL', 'azL', 'gxL', 'gyL', 'gzL', 'axR', 'ayR', 'azR', 'gxR', 'gyR',
                                        'gzR']


                # 归一化数据
                #  for col in columns_to_normalize:
                #      data[col] = (data[col] - data[col].min()) / (data[col].max() - data[col].min())


                cycle_L, cycle_R = extract_cycles_list(data)
                Cycle_data = extract_cycles_values(data, cycle_L, cycle_R)
                mean = clear_data(Cycle_data)
                outdata.append(mean)
                data_pair.append((p_name, label))
                seq_label.append(0 if label == 'off' else 1)

        odir0 = r'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\data\data1118'
        setList0 = mytool.get_files_recursively(odir0)

        outdata0 = []

        data_pair0 = []

        seq_label0 = []

        for i in setList0[:]:
            if i.endswith('csv'):
                f_dir0 = os.path.dirname(i)
                f_name0 = os.path.basename(i).split('_')
                # print(f_name)
                p_name0 = f_name0[0]
                label0 = f_name0[-1][:-4]

                data0 = pd.read_csv(i)

                # 提取需要归一化的列
                columns_to_normalize = ['axL', 'ayL', 'azL', 'gxL', 'gyL', 'gzL', 'axR', 'ayR', 'azR', 'gxR', 'gyR',
                                        'gzR']


                # 归一化数据
                #  for col in columns_to_normalize:
                #      data[col] = (data[col] - data[col].min()) / (data[col].max() - data[col].min())


                cycle_L, cycle_R = extract_cycles_list(data0)
                Cycle_data = extract_cycles_values(data0, cycle_L, cycle_R)
                mean = clear_data(Cycle_data)
                outdata0.append(mean)
                data_pair0.append((p_name0, label0))
                seq_label0.append(0 if label0 == 'off' else 1)


        a1 = np.array(outdata)[:,[0,1,2,3,4,5,6,7,8,9,10,11],:]   #角速度
        a2 = np.array(outdata0)[:,[0,1,2,3,4,5,6,7,8,9,10,11],:]   #欧拉角
        # 提取 a2 的第 4-6 列和第 11-13 列
        a2_cols_4_6 = a2[:, 3:6, :]
        a2_cols_11_13 = a2[:, 9:12, :]

        # 插入 a2 的第 4-6 列到 a1 的第 6 和 7 列之间
        a1_part1 = a1[:, :6, :]
        a1_part2 = a1[:, 6:, :]


        a3 = np.concatenate([a1_part1, a2_cols_4_6, a1_part2, a2_cols_11_13], axis=1)

        return a3, data_pair, np.array(seq_label)




    def get_gait(self):
        f = r'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\data\自测鞋子数据_Selected\自测鞋子数据_Selected——步态参数对比结果.csv'
        df = pd.read_csv(f)
        c = list(df.columns)
        c1 = c[2:-2]
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
        df = df.iloc[2:, :]
        df[c1] = scaler.fit_transform(df[c1].values)


        self.gait_data = df
    def get_Improve_Rate(self):

        Ir = []
        temp = []
        df_re = pd.read_excel(
            r'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\data'
            r'\自测鞋子数据_Selected\Final-自测鞋子数据统计.xlsx')

        for i, j in self.data_pair:

            if i not in temp:
                temp.append(i)
                Ir.append((i,df_re[df_re['姓名'] == i].iloc[:, -1].values[0]))

        return Ir

    def get_Score(self):

        score = []

        df_re = pd.read_excel(
            r'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\data'
            r'\自测鞋子数据_Selected\Final-自测鞋子数据统计.xlsx')

        from sklearn.preprocessing import MinMaxScaler as Scaler
        scaler = Scaler()

        df_re[['Off', 'On']] = scaler.fit_transform(df_re[['Off', 'On']].values.reshape(-1,1)).reshape(-1,2)

        for i, j in self.data_pair:

            score.append(df_re[df_re['姓名'] == i].loc[:, j.title()].values[0])

        return np.array(score)

class dateSet1118_4:
    def __init__(self):
        self.gait_data = None
        # self.get_gait()
        self.data,self.data_pair,self.label = self.get_seq_data()

        # self.score = self.get_Score()
        # self.columns_to_normalize = ['axL', 'ayL', 'azL', 'gxL', 'gyL', 'gzL', 'axR', 'ayR', 'azR', 'gxR', 'gyR',
        #                              'gzR']
        # # self.data = self.data[:,[0,1,2,3,4,5,6,7,8,9,10,11],:]
        # self.normalize_data()
        # # self.data1 = self.data.reshape(self.data.shape[0]*2,2,-1,-1)
        # self.ir= self.get_Improve_Rate()
        # self.Ir = np.array(self.ir)[:,1].astype(float)
        # self.flodList_r = self.splitData_r()
        # self.flodList_c = self.splitData_c()

    def splitData_r(self):
        from sklearn.model_selection import KFold, StratifiedKFold
        kfold = KFold(n_splits=5, shuffle=True, random_state=42)
        flodList = []
        for flod_k, (train_indices, test_indices) in enumerate(kfold.split(self.Ir)):
            flodList.append([train_indices, test_indices])
        return flodList
    def splitData_c(self):
        from sklearn.model_selection import KFold, StratifiedKFold
        kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        flodList = []
        for flod_k, (train_indices, test_indices) in enumerate(kfold.split(self.data, self.label)):
            flodList.append([train_indices, test_indices])
        return flodList
    def write_kfold(self,k):
        train_index, test_index = self.flodList_c[k][0], self.flodList_c[k][1]

        train_data = []
        test_data = []
        train_label = []
        test_label = []

        train_score= []
        test_score = []


        for i in train_index:
            sub_name = self.data_pair[i][0]
            on_off = self.data_pair[i][1]
            label = self.label[i]
            score = self.score[i]
            train_score.append(score)
            train_label.append(label)
            data_i = self.data_pair.index((sub_name, on_off))
            train_data.append(self.data[data_i])


        for i in test_index:
            sub_name = self.data_pair[i][0]
            on_off = self.data_pair[i][1]
            label = self.label[i]
            test_label.append(label)
            score = self.score[i]
            test_score.append(score)

            data_i = self.data_pair.index((sub_name, on_off))
            test_data.append(self.data[data_i])

        train_data = np.array(train_data)
        test_data = np.array(test_data)
        test_label = np.array(test_label).squeeze()
        train_label = np.array(train_label).squeeze()
        train_score = np.array(train_score).squeeze()
        test_score = np.array(test_score).squeeze()

        train_all = np.concatenate([train_score.reshape(len(train_score),1),train_label.reshape(len(train_label),1),train_data.reshape(train_data.shape[0],-1)],axis=1)
        test_all = np.concatenate([test_score.reshape(len(test_score),1),test_label.reshape(len(test_label),1),test_data.reshape(test_data.shape[0],-1)],axis=1)

        col = ['score','label']+[nnn for nnn in range(540)]

        df_train = pd.DataFrame(train_all,columns=col)
        df_test = pd.DataFrame(test_all,columns=col)

        df_test.to_csv(rf'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\data\fake_r_data3\kflod{k+1}\true_test.csv',index=False)
        df_train.to_csv(rf'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\data\fake_r_data3\kflod{k+1}\data_enhance.csv',index=False)
    def write_df(self):

        for i,p in enumerate(self.data_pair):
            name,state = p
            df_dir = rf'data1207\{name}_{state}.csv'

            data = self.data[i,:,:].T

            col = ['a_x_L','a_y_L','a_z_L',
                   'e_x_L','e_y_L','e_z_L',
                   'g_x_L','g_y_L','g_z_L',
                   'a_x_R','a_y_R','a_z_R',
                   'e_x_R','e_y_R','e_z_R',
                   'g_x_R','g_y_R','g_z_R',
                   ]

            df = pd.DataFrame(data,columns=col)


            df.to_csv(df_dir,index=False)



    def get_data_r(self,k):
        train_index, test_index = self.flodList_r[k][0], self.flodList_r[k][1]

        train_data = []
        test_data = []
        train_ir = []
        test_ir = []

        train_gait = []
        test_gait = []

        for i in train_index:

            sub_name = self.ir[i][0]
            on_i =self.data_pair.index((sub_name,'on'))
            off_i = self.data_pair.index((sub_name, 'off'))
            train_data.append(self.data[off_i])
            train_data.append(self.data[on_i])
            train_ir.append(self.Ir[i])
            # train_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == 'off')].iloc[:,
            #     4:-1].values.squeeze())
            # train_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == 'on')].iloc[:,
            #     4:-1].values.squeeze())

        for i in test_index:

            sub_name = self.ir[i][0]
            on_i = self.data_pair.index((sub_name, 'on'))
            off_i = self.data_pair.index((sub_name, 'off'))
            test_data.append(self.data[off_i])
            test_data.append(self.data[on_i])
            test_ir.append(self.Ir[i])

            # test_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == 'off')].iloc[:, 4:-1].values.squeeze())
            # test_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == 'on')].iloc[:, 4:-1].values.squeeze())

        train_data = np.array(train_data)
        test_data = np.array(test_data)
        train_ir = np.array(train_ir)
        test_ir = np.array(test_ir)
        train_gait = np.array(train_gait).astype(float)
        test_gait = np.array(test_gait).astype(float)

        return train_data, test_data, train_ir, test_ir,train_data, test_data

    def get_data_c(self, k):
        train_index, test_index = self.flodList_c[k][0], self.flodList_c[k][1]

        train_data = []
        test_data = []
        train_label = []
        test_label = []

        train_gait = []
        test_gait = []

        for i in train_index:
            sub_name = self.data_pair[i][0]
            on_off = self.data_pair[i][1]
            label = self.label[i]
            train_label.append(label)
            data_i = self.data_pair.index((sub_name, on_off))
            train_data.append(self.data[data_i])


            # train_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == on_off)].iloc[:,
            #     4:-1].values.squeeze())


        for i in test_index:
            sub_name = self.data_pair[i][0]
            on_off = self.data_pair[i][1]
            label = self.label[i]
            test_label.append(label)

            data_i = self.data_pair.index((sub_name, on_off))
            test_data.append(self.data[data_i])

            # test_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == on_off)].iloc[:,
            #     4:-1].values.squeeze())


        train_data = np.array(train_data)
        test_data = np.array(test_data)
        test_label = np.array(test_label).squeeze()
        train_label = np.array(train_label).squeeze()
        train_gait = np.array(train_gait).astype(float)
        test_gait = np.array(test_gait).astype(float)

        return train_data, test_data, train_label, test_label, train_gait, test_gait


    def get_data_s(self, k):
        train_index, test_index = self.flodList_c[k][0], self.flodList_c[k][1]

        train_data = []
        test_data = []
        train_score= []
        test_score = []

        train_gait = []
        test_gait = []

        for i in train_index:
            sub_name = self.data_pair[i][0]
            on_off = self.data_pair[i][1]
            score = self.score[i]
            train_score.append(score)
            data_i = self.data_pair.index((sub_name, on_off))
            train_data.append(self.data[data_i])


            # train_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == on_off)].iloc[:,
            #     4:-1].values.squeeze())


        for i in test_index:
            sub_name = self.data_pair[i][0]
            on_off = self.data_pair[i][1]
            score = self.score[i]
            test_score.append(score)

            data_i = self.data_pair.index((sub_name, on_off))
            test_data.append(self.data[data_i])

            # test_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == on_off)].iloc[:,
            #     4:-1].values.squeeze())


        train_data = np.array(train_data)
        test_data = np.array(test_data)
        test_score = np.array(test_score).squeeze()
        train_score = np.array(train_score).squeeze()
        train_gait = np.array(train_gait).astype(float)
        test_gait = np.array(test_gait).astype(float)

        return train_data, test_data, train_score, test_score, train_gait, test_gait



    def normalize_data(self):
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
        normalized_data = np.zeros_like(self.data)
        # 对每个 (38, 30) 的切片进行归一化
        for i in range(self.data.shape[1]):
            # 提取第 i 个 (38, 30) 的切片
            slice_data = self.data[:, i, :]
            flat_slice = slice_data.reshape(-1, 1)

            # 对切片进行归一化
            normalized_flat_slice = scaler.fit_transform(flat_slice)
            # 将归一化后的数组重塑回 (38, 30) 的形状
            normalized_slice = normalized_flat_slice.reshape(slice_data.shape)

            # 将归一化后的切片放回原位置
            normalized_data[:, i, :] = normalized_slice
        self.data = normalized_data

    def get_seq_data(self):
        odir = r'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\data\data2'
        setList = mytool.get_files_recursively(odir)

        outdata = []

        data_pair = []

        seq_label = []

        for i in setList[:]:
            if i.endswith('csv'):
                f_dir = os.path.dirname(i)
                f_name = os.path.basename(i).split('_')
                # print(f_name)
                p_name = f_name[0]
                label = f_name[-1][:-4]

                data = pd.read_csv(i)

                # 提取需要归一化的列
                columns_to_normalize = ['axL', 'ayL', 'azL', 'gxL', 'gyL', 'gzL', 'axR', 'ayR', 'azR', 'gxR', 'gyR',
                                        'gzR']


                # 归一化数据
                #  for col in columns_to_normalize:
                #      data[col] = (data[col] - data[col].min()) / (data[col].max() - data[col].min())


                cycle_L, cycle_R = extract_cycles_list1(data)
                Cycle_data = extract_cycles_values(data, cycle_L, cycle_R)
                mean = clear_data1(Cycle_data)
                outdata.append(mean)
                data_pair.append((p_name, label))
                seq_label.append(0 if label == 'off' else 1)

        odir0 = r'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\data\data1118'
        setList0 = mytool.get_files_recursively(odir0)

        outdata0 = []

        data_pair0 = []

        seq_label0 = []

        for i in setList0[:]:
            if i.endswith('csv'):
                f_dir0 = os.path.dirname(i)
                f_name0 = os.path.basename(i).split('_')
                # print(f_name)
                p_name0 = f_name0[0]
                label0 = f_name0[-1][:-4]

                data0 = pd.read_csv(i)

                # 提取需要归一化的列
                columns_to_normalize = ['axL', 'ayL', 'azL', 'gxL', 'gyL', 'gzL', 'axR', 'ayR', 'azR', 'gxR', 'gyR',
                                        'gzR']


                # 归一化数据
                #  for col in columns_to_normalize:
                #      data[col] = (data[col] - data[col].min()) / (data[col].max() - data[col].min())


                cycle_L, cycle_R = extract_cycles_list1(data0)
                Cycle_data = extract_cycles_values(data0, cycle_L, cycle_R)
                mean = clear_data1(Cycle_data)
                outdata0.append(mean)
                data_pair0.append((p_name0, label0))
                seq_label0.append(0 if label0 == 'off' else 1)

        def resize_array(arr, new_shape=(12, 1000)):
            current_shape = arr.shape
            if current_shape[1] < new_shape[1]:
                # 需要填充
                result = np.zeros(new_shape)
                result[:, :current_shape[1]] = arr
            else:
                # 需要截断
                result = arr[:, :new_shape[1]]
            return result

        for i in range(len(outdata)):
            tempa = resize_array(outdata[i], new_shape=(12, 1100))
            outdata[i] = tempa
        for i in range(len(outdata0)):
            tempa = resize_array(outdata0[i], new_shape=(12, 1100))
            outdata0[i] = tempa

        a1 = np.array(outdata)[:,[0,1,2,3,4,5,6,7,8,9,10,11],:]   #角速度
        a2 = np.array(outdata0)[:,[0,1,2,3,4,5,6,7,8,9,10,11],:]   #欧拉角
        # 提取 a2 的第 4-6 列和第 11-13 列
        a2_cols_4_6 = a2[:, 3:6, :]
        a2_cols_11_13 = a2[:, 9:12, :]

        # 插入 a2 的第 4-6 列到 a1 的第 6 和 7 列之间
        a1_part1 = a1[:, :6, :]
        a1_part2 = a1[:, 6:, :]


        a3 = np.concatenate([a1_part1, a2_cols_4_6, a1_part2, a2_cols_11_13], axis=1)

        return a3, data_pair, np.array(seq_label)




    def get_gait(self):
        f = r'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\data\自测鞋子数据_Selected\自测鞋子数据_Selected——步态参数对比结果.csv'
        df = pd.read_csv(f)
        c = list(df.columns)
        c1 = c[2:-2]
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
        df = df.iloc[2:, :]
        df[c1] = scaler.fit_transform(df[c1].values)

        self.gait_data = df

    def get_Improve_Rate(self):

        Ir = []
        temp = []
        df_re = pd.read_excel(
            r'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\data'
            r'\自测鞋子数据_Selected\Final-自测鞋子数据统计.xlsx')
        for i, j in self.data_pair:
            if i not in temp:
                temp.append(i)
                Ir.append((i,df_re[df_re['姓名'] == i].iloc[:, -1].values[0]))
        return Ir

    def get_Score(self):

        score = []

        df_re = pd.read_excel(
            r'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\data'
            r'\自测鞋子数据_Selected\Final-自测鞋子数据统计.xlsx')

        from sklearn.preprocessing import MinMaxScaler as Scaler
        scaler = Scaler()

        df_re[['Off', 'On']] = scaler.fit_transform(df_re[['Off', 'On']].values.reshape(-1,1)).reshape(-1,2)

        for i, j in self.data_pair:

            score.append(df_re[df_re['姓名'] == i].loc[:, j.title()].values[0])

        return np.array(score)


#used
class fakedateSet_r_data:
    def __init__(self,k):


        self.k  = k
        self.data,self.label,self.score = self.get_seq_data()

        self.testdata,self.testlabel,self.testscore = self.get_seq_data_test()
        # self.data = self.data[:,[0,1,2,3,4,5,6,7,8,9,10,11],:]
        self.normalize_data()

        self.flodList_c = self.splitData_c()


    def splitData_c(self):
        from sklearn.model_selection import KFold, StratifiedKFold
        kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        flodList = []
        for flod_k, (train_indices, test_indices) in enumerate(kfold.split(self.data, self.label)):
            flodList.append([train_indices, test_indices])
        return flodList


    def get_data_c(self, k):
        train_index, test_index = self.flodList_c[k][0], self.flodList_c[k][1]

        train_data = []
        test_data = []
        train_label = []
        test_label = []

        train_gait = []
        test_gait = []

        for i in train_index:

            label = self.label[i]
            train_label.append(label)
            train_data.append(self.data[i])


            # train_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == on_off)].iloc[:,
            #     4:-1].values.squeeze())


        for i in test_index:
            label = self.label[i]
            test_label.append(label)
            test_data.append(self.data[i])

        train_data = np.array(train_data)
        test_data = np.array(test_data)
        test_label = np.array(test_label).squeeze()
        train_label = np.array(train_label).squeeze()
        train_gait, test_gait = train_data, test_data

        return train_data, test_data, train_label, test_label, train_gait, test_gait

    def get_data_s(self):
        return self.data, self.testdata ,self.score, self.testscore,self.data, self.testdata

    def get_data_l(self):
        return self.data, self.label, self.testdata, self.testlabel,self.data, self.label


    def normalize_data(self):
        from sklearn.preprocessing import MinMaxScaler,StandardScaler
        scaler = StandardScaler()

        flag = True

        if flag:

            all_data = np.concatenate([self.data,self.testdata],axis=0)

            normalized_data = np.zeros_like(all_data)
            for i in range(all_data.shape[1]):
                # 提取第 i 个 (38, 30) 的切片
                slice_data = all_data[:, i, :]
                flat_slice = slice_data.reshape(-1, 1)

                # 对切片进行归一化
                normalized_flat_slice = scaler.fit_transform(flat_slice)
                # 将归一化后的数组重塑回 (38, 30) 的形状
                normalized_slice = normalized_flat_slice.reshape(slice_data.shape)

                # 将归一化后的切片放回原位置
                normalized_data[:, i, :] = normalized_slice
            all_data = normalized_data

            self.data = all_data[:len(self.data)]
            self.testdata = all_data[len(self.data):]

        #MinMaxScaler
        else:
            normalized_data = np.zeros_like(self.data)
            # 对每个 (38, 30) 的切片进行归一化
            for i in range(self.data.shape[1]):
                # 提取第 i 个 (38, 30) 的切片
                slice_data = self.data[:, i, :]
                flat_slice = slice_data.reshape(-1, 1)
                # 对切片进行归一化
                normalized_flat_slice = scaler.fit_transform(flat_slice)
                # 将归一化后的数组重塑回 (38, 30) 的形状
                normalized_slice = normalized_flat_slice.reshape(slice_data.shape)

                # 将归一化后的切片放回原位置
                normalized_data[:, i, :] = normalized_slice
            self.data = normalized_data

            normalized_data1 = np.zeros_like(self.testdata)
            # 对每个 (38, 30) 的切片进行归一化
            for i in range(self.testdata.shape[1]):
                # 提取第 i 个 (38, 30) 的切片
                slice_data = self.testdata[:, i, :]
                flat_slice = slice_data.reshape(-1, 1)

                # 对切片进行归一化
                normalized_flat_slice = scaler.fit_transform(flat_slice)
                # 将归一化后的数组重塑回 (38, 30) 的形状
                normalized_slice = normalized_flat_slice.reshape(slice_data.shape)

                # 将归一化后的切片放回原位置
                normalized_data1[:, i, :] = normalized_slice
            self.testdata = normalized_data1


    def get_seq_data(self):
        odir = fr'P:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\data\fake_r_data3\kflod{self.k}\data_enhance.csv'
        print(odir)
        df = pd.read_csv(odir)

        label = df['label'].values
        score = df['score'].values
        outdata = df.iloc[:, 2:].values
        outdata = outdata.reshape(outdata.shape[0],18,-1)

        return outdata, np.array(label), np.array(score)
    def get_seq_data_test(self):
        odir = fr'P:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\data\fake_r_data3\kflod{self.k}\true_test.csv'

        df = pd.read_csv(odir)
        score = df['score'].values
        label = df['label'].values
        outdata = df.iloc[:, 2:].values
        outdata = outdata.reshape(outdata.shape[0],18,-1)

        return outdata, np.array(label), np.array(score)
    def get_Improve_Rate(self):

        Ir = []
        temp = []
        df_re = pd.read_excel(
            r'P:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\data'
            r'\自测鞋子数据_Selected\Final-自测鞋子数据统计.xlsx')

        for i, j in self.data_pair:

            if i not in temp:
                temp.append(i)
                Ir.append((i,df_re[df_re['姓名'] == i].iloc[:, -1].values[0]))

        return Ir

class fakedateSet_r_selectdata:
    def __init__(self,k):


        self.k  = k
        self.data,self.label,self.score = self.get_seq_data()

        self.testdata,self.testlabel,self.testscore = self.get_seq_data_test()
        # self.data = self.data[:,[0,1,2,3,4,5,6,7,8,9,10,11],:]
        self.normalize_data()

        self.flodList_c = self.splitData_c()


    def splitData_c(self):
        from sklearn.model_selection import KFold, StratifiedKFold
        kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        flodList = []
        for flod_k, (train_indices, test_indices) in enumerate(kfold.split(self.data, self.label)):
            flodList.append([train_indices, test_indices])
        return flodList


    def get_data_c(self, k):
        train_index, test_index = self.flodList_c[k][0], self.flodList_c[k][1]

        train_data = []
        test_data = []
        train_label = []
        test_label = []

        train_gait = []
        test_gait = []

        for i in train_index:

            label = self.label[i]
            train_label.append(label)
            train_data.append(self.data[i])


            # train_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == on_off)].iloc[:,
            #     4:-1].values.squeeze())


        for i in test_index:
            label = self.label[i]
            test_label.append(label)
            test_data.append(self.data[i])

        train_data = np.array(train_data)
        test_data = np.array(test_data)
        test_label = np.array(test_label).squeeze()
        train_label = np.array(train_label).squeeze()
        train_gait, test_gait = train_data, test_data

        return train_data, test_data, train_label, test_label, train_gait, test_gait


    def get_data_s(self):
        return self.data, self.testdata ,self.score, self.testscore,self.data, self.testdata

    def get_data_l(self):
        return self.data, self.label, self.testdata, self.testlabel,self.data, self.label


    def normalize_data(self):
        from sklearn.preprocessing import MinMaxScaler,StandardScaler
        scaler = StandardScaler()

        flag = True

        if flag:

            all_data = np.concatenate([self.data,self.testdata],axis=0)

            normalized_data = np.zeros_like(all_data)
            for i in range(all_data.shape[1]):
                # 提取第 i 个 (38, 30) 的切片
                slice_data = all_data[:, i, :]
                flat_slice = slice_data.reshape(-1, 1)

                # 对切片进行归一化
                normalized_flat_slice = scaler.fit_transform(flat_slice)
                # 将归一化后的数组重塑回 (38, 30) 的形状
                normalized_slice = normalized_flat_slice.reshape(slice_data.shape)

                # 将归一化后的切片放回原位置
                normalized_data[:, i, :] = normalized_slice
            all_data = normalized_data

            self.data = all_data[:len(self.data)]
            self.testdata = all_data[len(self.data):]

        #MinMaxScaler
        else:
            normalized_data = np.zeros_like(self.data)
            # 对每个 (38, 30) 的切片进行归一化
            for i in range(self.data.shape[1]):
                # 提取第 i 个 (38, 30) 的切片
                slice_data = self.data[:, i, :]
                flat_slice = slice_data.reshape(-1, 1)

                # 对切片进行归一化
                normalized_flat_slice = scaler.fit_transform(flat_slice)
                # 将归一化后的数组重塑回 (38, 30) 的形状
                normalized_slice = normalized_flat_slice.reshape(slice_data.shape)

                # 将归一化后的切片放回原位置
                normalized_data[:, i, :] = normalized_slice
            self.data = normalized_data

            normalized_data1 = np.zeros_like(self.testdata)
            # 对每个 (38, 30) 的切片进行归一化
            for i in range(self.testdata.shape[1]):
                # 提取第 i 个 (38, 30) 的切片
                slice_data = self.testdata[:, i, :]
                flat_slice = slice_data.reshape(-1, 1)

                # 对切片进行归一化
                normalized_flat_slice = scaler.fit_transform(flat_slice)
                # 将归一化后的数组重塑回 (38, 30) 的形状
                normalized_slice = normalized_flat_slice.reshape(slice_data.shape)

                # 将归一化后的切片放回原位置
                normalized_data1[:, i, :] = normalized_slice
            self.testdata = normalized_data1


    def get_seq_data(self):
        odir = fr'P:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\data\fake_dataSelect\kflod{self.k}\data_enhance.csv'
        print(odir)
        df = pd.read_csv(odir)

        label = df['label'].values
        score = df['score'].values
        outdata = df.iloc[:, 2:].values
        outdata = outdata.reshape(outdata.shape[0],18,-1)

        return outdata, np.array(label), np.array(score)
    def get_seq_data_test(self):
        odir = fr'P:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\data\fake_dataSelect\kflod{self.k}\true_test.csv'

        df = pd.read_csv(odir)
        score = df['score'].values
        label = df['label'].values
        outdata = df.iloc[:, 2:].values
        outdata = outdata.reshape(outdata.shape[0],18,-1)

        return outdata, np.array(label), np.array(score)
    def get_Improve_Rate(self):

        Ir = []
        temp = []
        df_re = pd.read_excel(
            r'P:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\data'
            r'\自测鞋子数据_Selected\Final-自测鞋子数据统计.xlsx')

        for i, j in self.data_pair:

            if i not in temp:
                temp.append(i)
                Ir.append((i,df_re[df_re['姓名'] == i].iloc[:, -1].values[0]))

        return Ir


class truedateSet_r_data:
    def __init__(self,k):


        self.k  = k
        self.data,self.label,self.score = self.get_seq_data()

        self.testdata,self.testlabel,self.testscore = self.get_seq_data_test()
        # self.data = self.data[:,[0,1,2,3,4,5,6,7,8,9,10,11],:]
        self.normalize_data()

        self.flodList_c = self.splitData_c()


    def splitData_c(self):
        from sklearn.model_selection import KFold, StratifiedKFold
        kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        flodList = []
        for flod_k, (train_indices, test_indices) in enumerate(kfold.split(self.data, self.label)):
            flodList.append([train_indices, test_indices])
        return flodList


    def get_data_c(self, k):
        train_index, test_index = self.flodList_c[k][0], self.flodList_c[k][1]

        train_data = []
        test_data = []
        train_label = []
        test_label = []

        train_gait = []
        test_gait = []

        for i in train_index:

            label = self.label[i]
            train_label.append(label)
            train_data.append(self.data[i])


            # train_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == on_off)].iloc[:,
            #     4:-1].values.squeeze())


        for i in test_index:
            label = self.label[i]
            test_label.append(label)
            test_data.append(self.data[i])

        train_data = np.array(train_data)
        test_data = np.array(test_data)
        test_label = np.array(test_label).squeeze()
        train_label = np.array(train_label).squeeze()
        train_gait, test_gait = train_data, test_data

        return train_data, test_data, train_label, test_label, train_gait, test_gait


    def get_data_s(self):
        return self.data, self.testdata ,self.score, self.testscore,self.data, self.testdata

    def get_data_l(self):
        return self.data, self.label, self.testdata, self.testlabel,self.data, self.label


    def normalize_data(self):
        from sklearn.preprocessing import MinMaxScaler,StandardScaler
        scaler = StandardScaler()  #  StandardScaler

        flag = True

        if flag:

            all_data = np.concatenate([self.data,self.testdata],axis=0)

            normalized_data = np.zeros_like(all_data)
            for i in range(all_data.shape[1]):
                # 提取第 i 个 (38, 30) 的切片
                slice_data = all_data[:, i, :]
                flat_slice = slice_data.reshape(-1, 1)

                # 对切片进行归一化
                normalized_flat_slice = scaler.fit_transform(flat_slice)
                # 将归一化后的数组重塑回 (38, 30) 的形状
                normalized_slice = normalized_flat_slice.reshape(slice_data.shape)

                # 将归一化后的切片放回原位置
                normalized_data[:, i, :] = normalized_slice
            all_data = normalized_data

            self.data = all_data[:len(self.data)]
            self.testdata = all_data[len(self.data):]

        #MinMaxScaler
        else:
            normalized_data = np.zeros_like(self.data)
            # 对每个 (38, 30) 的切片进行归一化
            for i in range(self.data.shape[1]):
                # 提取第 i 个 (38, 30) 的切片
                slice_data = self.data[:, i, :]
                flat_slice = slice_data.reshape(-1, 1)

                # 对切片进行归一化
                normalized_flat_slice = scaler.fit_transform(flat_slice)
                # 将归一化后的数组重塑回 (38, 30) 的形状
                normalized_slice = normalized_flat_slice.reshape(slice_data.shape)

                # 将归一化后的切片放回原位置
                normalized_data[:, i, :] = normalized_slice
            self.data = normalized_data

            normalized_data1 = np.zeros_like(self.testdata)
            # 对每个 (38, 30) 的切片进行归一化
            for i in range(self.testdata.shape[1]):
                # 提取第 i 个 (38, 30) 的切片
                slice_data = self.testdata[:, i, :]
                flat_slice = slice_data.reshape(-1, 1)

                # 对切片进行归一化
                normalized_flat_slice = scaler.fit_transform(flat_slice)
                # 将归一化后的数组重塑回 (38, 30) 的形状
                normalized_slice = normalized_flat_slice.reshape(slice_data.shape)

                # 将归一化后的切片放回原位置
                normalized_data1[:, i, :] = normalized_slice
            self.testdata = normalized_data1

    def get_seq_data(self):
        odir = fr'p:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\data\true_data\kflod{self.k}\data_enhance.csv'
        print(odir)
        df = pd.read_csv(odir)

        label = df['label'].values
        score = df['score'].values
        outdata = df.iloc[:, 2:].values
        outdata = outdata.reshape(outdata.shape[0],18,-1)

        return outdata, np.array(label), np.array(score)
    def get_seq_data_test(self):
        odir = fr'p:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\data\true_data\kflod{self.k}\true_test.csv'

        df = pd.read_csv(odir)
        score = df['score'].values
        label = df['label'].values
        outdata = df.iloc[:, 2:].values
        outdata = outdata.reshape(outdata.shape[0],18,-1)

        return outdata, np.array(label), np.array(score)
    def get_Improve_Rate(self):

        Ir = []
        temp = []
        df_re = pd.read_excel(
            r'p:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\data'
            r'\自测鞋子数据_Selected\Final-自测鞋子数据统计.xlsx')

        for i, j in self.data_pair:

            if i not in temp:
                temp.append(i)
                Ir.append((i,df_re[df_re['姓名'] == i].iloc[:, -1].values[0]))

        return Ir





class fakedateSet:
    def __init__(self,k):

        # self.gait_data = None
        # self.get_gait()
        self.k  = k
        self.data,self.label = self.get_seq_data()

        self.testdata,self.testlabel = self.get_seq_data_test()

        # self.data = self.data[:,[0,1,2,3,4,5,6,7,8,9,10,11],:]
        self.normalize_data()

        self.flodList_c = self.splitData_c()


    def splitData_c(self):
        from sklearn.model_selection import KFold, StratifiedKFold
        kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        flodList = []
        for flod_k, (train_indices, test_indices) in enumerate(kfold.split(self.data, self.label)):
            flodList.append([train_indices, test_indices])
        return flodList


    def get_data_c(self, k):
        train_index, test_index = self.flodList_c[k][0], self.flodList_c[k][1]

        train_data = []
        test_data = []
        train_label = []
        test_label = []

        train_gait = []
        test_gait = []

        for i in train_index:

            label = self.label[i]
            train_label.append(label)
            train_data.append(self.data[i])


            # train_gait.append(
            #     self.gait_data[(self.gait_data['姓名'] == sub_name) & (self.gait_data['state'] == on_off)].iloc[:,
            #     4:-1].values.squeeze())


        for i in test_index:
            label = self.label[i]
            test_label.append(label)
            test_data.append(self.data[i])

        train_data = np.array(train_data)
        test_data = np.array(test_data)
        test_label = np.array(test_label).squeeze()
        train_label = np.array(train_label).squeeze()
        train_gait, test_gait = train_data, test_data

        return train_data, test_data, train_label, test_label, train_gait, test_gait


    def get_data_new(self):
        return self.data, self.label, self.testdata, self.testlabel,self.data, self.label

    def normalize_data(self):
        from sklearn.preprocessing import MinMaxScaler,StandardScaler
        scaler = StandardScaler()

        # all_data = np.concatenate([self.data,self.testdata],axis=0)
        #
        # normalized_data = np.zeros_like(all_data)
        # for i in range(all_data.shape[1]):
        #     # 提取第 i 个 (38, 30) 的切片
        #     slice_data = all_data[:, i, :]
        #     flat_slice = slice_data.reshape(-1, 1)
        #
        #     # 对切片进行归一化
        #     normalized_flat_slice = scaler.fit_transform(flat_slice)
        #     # 将归一化后的数组重塑回 (38, 30) 的形状
        #     normalized_slice = normalized_flat_slice.reshape(slice_data.shape)
        #
        #     # 将归一化后的切片放回原位置
        #     normalized_data[:, i, :] = normalized_slice
        # all_data = normalized_data
        #
        # self.data = all_data[:len(self.data)]
        # self.testdata = all_data[len(self.data):]

        #MinMaxScaler
        normalized_data = np.zeros_like(self.data)
        # 对每个 (38, 30) 的切片进行归一化
        for i in range(self.data.shape[1]):
            # 提取第 i 个 (38, 30) 的切片
            slice_data = self.data[:, i, :]
            flat_slice = slice_data.reshape(-1, 1)

            # 对切片进行归一化
            normalized_flat_slice = scaler.fit_transform(flat_slice)
            # 将归一化后的数组重塑回 (38, 30) 的形状
            normalized_slice = normalized_flat_slice.reshape(slice_data.shape)

            # 将归一化后的切片放回原位置
            normalized_data[:, i, :] = normalized_slice
        self.data = normalized_data

        normalized_data1 = np.zeros_like(self.testdata)
        # 对每个 (38, 30) 的切片进行归一化
        for i in range(self.testdata.shape[1]):
            # 提取第 i 个 (38, 30) 的切片
            slice_data = self.testdata[:, i, :]
            flat_slice = slice_data.reshape(-1, 1)

            # 对切片进行归一化
            normalized_flat_slice = scaler.fit_transform(flat_slice)
            # 将归一化后的数组重塑回 (38, 30) 的形状
            normalized_slice = normalized_flat_slice.reshape(slice_data.shape)

            # 将归一化后的切片放回原位置
            normalized_data1[:, i, :] = normalized_slice
        self.testdata = normalized_data1

    def get_seq_data(self):
        odir = fr'p:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\data\fakedata\flod{self.k}\new.csv'
        print(odir)
        df = pd.read_csv(odir)

        label = df['label'].values
        outdata = df.iloc[:, :-1].values
        outdata = outdata.reshape(outdata.shape[0],12,-1)

        return outdata, np.array(label)
    def get_seq_data_test(self):
        odir = fr'p:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\data\fakedata\flod{self.k}\true_test.csv'

        df = pd.read_csv(odir)

        label = df['label'].values
        outdata = df.iloc[:, :-1].values
        outdata = outdata.reshape(outdata.shape[0],12,-1)

        return outdata, np.array(label)




    def get_gait(self):
        f = r'p:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\data\自测鞋子数据_Selected\自测鞋子数据_Selected——步态参数对比结果.csv'
        df = pd.read_csv(f)
        c = list(df.columns)
        c1 = c[2:-2]
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
        df = df.iloc[2:, :]
        df[c1] = scaler.fit_transform(df[c1].values)


        self.gait_data = df
    def get_Improve_Rate(self):

        Ir = []
        temp = []
        df_re = pd.read_excel(
            r'p:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\data'
            r'\自测鞋子数据_Selected\Final-自测鞋子数据统计.xlsx')

        for i, j in self.data_pair:

            if i not in temp:
                temp.append(i)
                Ir.append((i,df_re[df_re['姓名'] == i].iloc[:, -1].values[0]))

        return Ir




    def get_Score(self):

        score = []

        df_re = pd.read_excel(
            r'p:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\data'
            r'\自测鞋子数据_Selected\Final-自测鞋子数据统计.xlsx')

        from sklearn.preprocessing import MinMaxScaler as Scaler
        scaler = Scaler()

        df_re[['Off', 'On']] = scaler.fit_transform(df_re[['Off', 'On']].values.reshape(-1,1)).reshape(-1,2)

        for i, j in self.data_pair:

            score.append(df_re[df_re['姓名'] == i].loc[:, j.title()].values[0])

        return np.array(score)

if __name__ == '__main__':
    # data = dateSet()
    # data = fakedateSet()
    data = dateSet1118_3()
    data.write_df()
    # for i in range(5):
    #     data.write_kfold(i)

    # odir = r'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\data\data1'
    # setList = mytool.get_files_recursively(odir)
    #
    #
    # for i in setList:
    #     if i.endswith('csv'):
    #         f_dir = os.path.dirname(i)
    #         f_name = os.path.basename(i).split('_')
    #         p_name = f_name[0]
    #         label = f_name[-1][:-4]
    #
    #         data = pd.read_csv(i)
    #
    #         # 提取需要归一化的列
    #         columns_to_normalize = ['axL', 'ayL', 'azL', 'gxL', 'gyL', 'gzL', 'axR', 'ayR', 'azR', 'gxR', 'gyR', 'gzR']
    #        # 归一化数据
    #        #  for col in columns_to_normalize:
    #        #      data[col] = (data[col] - data[col].min()) / (data[col].max() - data[col].min())
    #
    #         cycle_L, cycle_R = extract_cycles_list(data)
    #         Cycle_data = extract_cycles_values(data, cycle_L, cycle_R)
    #         mean = clear_data(Cycle_data)
    #         p_dir = fr'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\data\plt2\{p_name}_{label}.png'
    #         plt_filter_data(mean, p_dir)

    odir = r'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\data\data1121'
    setList = mytool.get_files_recursively(odir)


    # for i in setList:
    #     if i.endswith('csv'):
    #         f_dir = os.path.dirname(i)
    #         f_name = os.path.basename(i).split('_')
    #         p_name = f_name[0]
    #         label = f_name[-1][:-4]
    #
    #         df = pd.read_csv(fr'data1121/{p_name}_{label}.csv')
    #
    #         p_dir = fr'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\data\plt4\{p_name}_{label}.png'
    #
    #         plt_filter_data(df,p_dir )
