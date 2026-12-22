import pickle

from mymodel import *
from data.data_process import *
import argparse
import torch
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error
from torch.optim.lr_scheduler import ExponentialLR
from catboost import CatBoostClassifier as CGBC,CatBoostRegressor as CGBR
from xgboost import XGBRegressor as XGBR,XGBClassifier as XGBC
from sklearn.model_selection import GridSearchCV,RandomizedSearchCV
from joblib import dump, load
import matplotlib.pyplot as plt
import pltTool
global_a = []
global_c = []


def arg_parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument('--device', type=str, default=torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    parser.set_defaults(
        opt="adam",  #
        opt_scheduler="none",
        cuda="1",
        feature_type="default",
        lr=0.001,
        batch_size=20,
        num_epochs=1000,
    )
    return parser.parse_args()


def train_r(data, args):
    for k, k_l in enumerate(data.flodList_r):

        best_r2 = float('-inf')

        no_upgrade_num = 0

        train_data, test_data, train_ir, test_ir, train_gait, test_gait = data.get_data_r(k)

        model = myModel1(
            seq_dim=12,
            gait_dim=58,
            hidden_dim=12,
            output_dim=1,
        ).cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)  #, weight_decay=0.001
        loss_fun = torch.nn.MSELoss()
        scheduler = ExponentialLR(optimizer, gamma=0.9)
        for epoch in range(args.epochs):
            model.train()
            x = torch.from_numpy(train_data).to(args.device).to(torch.float32)
            gait = torch.from_numpy(train_gait).to(args.device).to(torch.float32)
            r = torch.from_numpy(train_ir).to(args.device).to(torch.float32)

            for i in range(5):

                x_t = x[i*6:i*6+6]
                gait_t = gait[i*6:i*6+6]
                r_t = r[i*3:i*3+3]

                pre_r = model(x_t, gait_t)

                loss = loss_fun(pre_r.squeeze(), r_t)
                y_pred = pre_r.squeeze().cpu().detach().numpy()
                y_true = r_t.cpu().detach().numpy()

                # 计算 R²
                r2 = r2_score(y_pred, y_true)

                if r2 > best_r2:
                    best_r2 = r2
                    no_upgrade_num = 0
                elif r2 <= best_r2:
                    no_upgrade_num += 1

                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                if no_upgrade_num ==50:
                    # print("learning rate decay")
                    no_upgrade_num = 0
                    scheduler.step()

            if epoch % 90 == 0:
                model.eval()
                with torch.no_grad():
                    # x = torch.from_numpy(test_data).to(args.device).to(torch.float32)
                    # gait = torch.from_numpy(test_gait).to(args.device).to(torch.float32)
                    # r = torch.from_numpy(test_ir).to(args.device).to(torch.float32)
                    # pre_r = model(x, gait)
                    # y_pred = pre_r.squeeze().cpu().detach().numpy()
                    # y_true = r.cpu().detach().numpy()
                    # r2 = r2_score(y_pred, y_true)
                    # rmse = np.sqrt(mean_squared_error(y_pred, y_true))

                    # print("K-flod:", k + 1, "----test---", "r2:", r2, "rmse:", rmse, end='  |||||   ')

                    x = torch.from_numpy(train_data).to(args.device).to(torch.float32)
                    gait = torch.from_numpy(train_gait).to(args.device).to(torch.float32)
                    r = torch.from_numpy(train_ir).to(args.device).to(torch.float32)
                    pre_r = model(x, gait)
                    y_pred = pre_r.squeeze().cpu().detach().numpy()
                    y_true = r.cpu().detach().numpy()
                    r2 = r2_score(y_pred, y_true)
                    rmse = np.sqrt(mean_squared_error(y_pred, y_true))

                    print("K-flod:", k + 1, "---train---", "r2:", r2, "rmse:", rmse)
        model.eval()
        with torch.no_grad():
            x = torch.from_numpy(test_data).to(args.device).to(torch.float32)
            gait = torch.from_numpy(test_gait).to(args.device).to(torch.float32)
            r = torch.from_numpy(test_ir).to(args.device).to(torch.float32)
            pre_r = model(x, gait)
            y_pred = pre_r.squeeze().cpu().detach().numpy()
            y_true = r.cpu().detach().numpy()
            r2 = r2_score(y_pred, y_true)
            rmse = np.sqrt(mean_squared_error(y_pred, y_true))

            print("K-flod:", k + 1, "---test---", "r2:", r2, "rmse:", rmse)

            x = torch.from_numpy(train_data).to(args.device).to(torch.float32)
            gait = torch.from_numpy(train_gait).to(args.device).to(torch.float32)
            r = torch.from_numpy(train_ir).to(args.device).to(torch.float32)
            pre_r = model(x, gait)
            y_pred = pre_r.squeeze().cpu().detach().numpy()
            y_true = r.cpu().detach().numpy()
            r2 = r2_score(y_pred, y_true)
            rmse = np.sqrt(mean_squared_error(y_pred, y_true))

            print("K-flod:", k + 1, "---train---", "r2:", r2, "rmse:", rmse)

def train_s(data, k,args):
    # for k, k_l in enumerate(data.flodList_c):
    for nnn in range(1):
        best_r2 = float('-inf')
        args.lr = 0.001

        no_upgrade_num = 0

        train_data, test_data, train_s, test_s, train_gait, test_gait = data.get_data_s()
        model = myModel_fake_s(
            seq_dim=18,
            gait_dim=58,
            hidden_dim=16,
            output_dim=1,
        ).cuda()

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=0.01)  #
        loss_fun = torch.nn.MSELoss()
        scheduler = ExponentialLR(optimizer, gamma=0.9)
        for epoch in range(args.epochs):
            model.train()
            x = torch.from_numpy(train_data).to(args.device).to(torch.float32)
            gait = torch.from_numpy(train_gait).to(args.device).to(torch.float32)
            r = torch.from_numpy(train_s).to(args.device).to(torch.float32)

            if len(x)//8 == len(x)/8:
                length = len(x)//8
            else:
                length = len(x) // 8 +1

            for i in range(length):
                if i > len(x)//8:
                    x_t = x[i * 8:]
                    gait_t = gait[i * 8:]
                    r_t = r[i * 8:]
                else:
                    x_t = x[i*8:i*8+8]
                    gait_t = gait[i*8:i*8+8]
                    r_t = r[i*8:i*8+8]
                pre_r = model(x_t, gait_t)
                loss = loss_fun(pre_r.squeeze(), r_t)

                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                # if no_upgrade_num ==50:
                #     # print("learning rate decay")
                #     no_upgrade_num = 0
                #     scheduler.step()

            if epoch % 10 == 0:
                model.eval()
                with torch.no_grad():
                    x = torch.from_numpy(test_data).to(args.device).to(torch.float32)
                    gait = torch.from_numpy(test_gait).to(args.device).to(torch.float32)
                    r = torch.from_numpy(test_s).to(args.device).to(torch.float32)
                    pre_r = model(x, gait)
                    y_pred = pre_r.squeeze().cpu().detach().numpy()
                    y_true = r.cpu().detach().numpy()
                    r2 = r2_score(y_pred, y_true)
                    rmse = np.sqrt(mean_squared_error(y_pred, y_true))

                    print("K-flod:", k + 1, "----test---", "r2:", r2, "rmse:", rmse, end='  |||||   ')
                    if r2 > best_r2:
                        best_r2 = r2
                        no_upgrade_num = 0
                    elif r2 <= best_r2:
                        no_upgrade_num += 1
                    x = torch.from_numpy(train_data).to(args.device).to(torch.float32)
                    gait = torch.from_numpy(train_gait).to(args.device).to(torch.float32)
                    r = torch.from_numpy(train_s).to(args.device).to(torch.float32)
                    pre_r = model(x, gait)
                    y_pred = pre_r.squeeze().cpu().detach().numpy()
                    y_true = r.cpu().detach().numpy()
                    r2 = r2_score(y_pred, y_true)
                    rmse = np.sqrt(mean_squared_error(y_pred, y_true))

                    print("K-flod:", k + 1, "---train---", "r2:", r2, "rmse:", rmse)
        model.eval()
        with torch.no_grad():
            x = torch.from_numpy(test_data).to(args.device).to(torch.float32)
            gait = torch.from_numpy(test_gait).to(args.device).to(torch.float32)
            r = torch.from_numpy(test_s).to(args.device).to(torch.float32)
            pre_r = model(x, gait)
            y_pred = pre_r.squeeze().cpu().detach().numpy()
            y_true = r.cpu().detach().numpy()
            r2 = r2_score(y_pred, y_true)
            rmse = np.sqrt(mean_squared_error(y_pred, y_true))

            print("K-flod:", k + 1, "---test---", "r2:", r2, "rmse:", rmse)

            x = torch.from_numpy(train_data).to(args.device).to(torch.float32)
            gait = torch.from_numpy(train_gait).to(args.device).to(torch.float32)
            r = torch.from_numpy(train_s).to(args.device).to(torch.float32)
            pre_r = model(x, gait)
            y_pred = pre_r.squeeze().cpu().detach().numpy()
            y_true = r.cpu().detach().numpy()
            r2 = r2_score(y_pred, y_true)
            rmse = np.sqrt(mean_squared_error(y_pred, y_true))

            print("K-flod:", k + 1, "---train---", "r2:", r2, "rmse:", rmse)
def machine_train_r(data, args):

    for k, k_l in enumerate(data.flodList_r):

        train_data, test_data, train_ir, test_ir, train_gait, test_gait = data.get_data_r(k)

        x = train_data.reshape(int(train_data.shape[0]/2), -1)
        x1 = train_gait.reshape(int(train_gait.shape[0]/2), -1)
        x = np.concatenate((x, x1), axis=1)
        y = train_ir
        # import cycle_feature.machine_model as macm
        # model = macm.


        # from sklearn import linear_model
        # model = linear_model.RidgeCV(alphas=1, store_cv_values=True)

        from sklearn.svm import SVR

        model = SVR(kernel='rbf',degree=7,C=1000000,gamma = "scale")


        model.fit(x, y)


        y_pred = model.predict(x)

        mse = mean_squared_error(y, y_pred)
        r2 = r2_score(y, y_pred)

        print("K-flod:", k + 1, "---train---", "r2:", r2, "rmse:", mse)
        x = test_data.reshape(int(test_data.shape[0]/2), -1)
        x1 = test_gait.reshape(int(test_gait.shape[0]/2), -1)
        x = np.concatenate((x, x1), axis=1)
        y = test_ir
        y_pred = model.predict(x)
        mse = mean_squared_error(y, y_pred)
        r2 = r2_score(y, y_pred)
        print("K-flod:", k + 1, "---test---", "r2:", r2, "rmse:", mse)

def machine_train_s_getbest(data,k, args):

    # for k, k_l in enumerate(data.flodList_c):

    cla_model = load(fr'model/train_fake/cla/p3_beforereg/svm_model{k}.joblib')


    for nnn in range(1):
        train_data, test_data, train_s, test_s, train_gait, test_gait = data.get_data_s()

        x = train_data.reshape(int(train_data.shape[0]), -1)
        # x1 = train_gait.reshape(int(train_gait.shape[0]), -1)
        # x = np.concatenate((x, x1), axis=1)
        y = train_s
        # import cycle_feature.machine_model as macm
        # model = macm.


        # from sklearn import linear_model
        # model = linear_model.RidgeCV(alphas=1, store_cv_values=True)

        from sklearn.svm import SVR
        param_grid = {'C': [0.1,0.3, 1,5, 10, 50,100],
                      'degree':[1,2,3,4,5,6],
                      # 'max_iter': [50,100,200],
                      'gamma': [1,0.3, 0.5,0.1,0.05,0.005, 0.01, 0.001,"scale"],
                      'kernel': ['rbf', 'linear','poly']}
        model = SVR(kernel='poly',degree=2,C=0.3,gamma = "scale")


        label_probs = cla_model.predict_proba(x)

        x = np.concatenate((x, label_probs), axis=1)

        grid = GridSearchCV(model, param_grid, refit=True, verbose=1, cv=5)    #GridSearchCV   RandomizedSearchCV
        grid.fit(x, y)
        # model.fit(x, y)


        y_pred = grid.predict(x)

        mse = mean_squared_error(y, y_pred)
        r2 = r2_score(y, y_pred)

        print("K-flod:", k + 1, "---train---", "r2:", r2, "rmse:", mse)
        x = test_data.reshape(int(test_data.shape[0]), -1)
        # x1 = test_gait.reshape(int(test_gait.shape[0]), -1)
        # x = np.concatenate((x, x1), axis=1)
        y = test_s

        label_probs = cla_model.predict_proba(x)

        x = np.concatenate((x, label_probs), axis=1)
        y_pred = grid.predict(x)
        mse = mean_squared_error(y, y_pred)
        r2 = r2_score(y, y_pred)
        print(f'Best Parameters: {grid.best_params_}')
        global global_a
        global_a.append(r2)
        # dump(model, fr'model\train_fake\cla\svr\svm_model{k}.joblib')


        print("K-flod:", k + 1, "---test---", "r2:", r2, "rmse:", mse)


def plot_regression_predictions( y, y_pred, title):
    plt.scatter(y, y_pred, label='test data',color='blue')
    plt.title(title)
    plt.legend()
    plt.show()

def machine_train_selectdata(data,k, args):

    # for k, k_l in enumerate(data.flodList_c):

    cla_model = load(fr'model/train_fake/cla/svm/svm_model{k}.joblib')

    for nnn in range(1):
        train_data, test_data, train_s, test_s, train_gait, test_gait = data.get_data_s()

        x = train_data.reshape(int(train_data.shape[0]), -1)
        # x1 = train_gait.reshape(int(train_gait.shape[0]), -1)
        # x = np.concatenate((x, x1), axis=1)
        y = train_s
        # import cycle_feature.machine_model as macm
        # model = macm.


        # from sklearn import linear_model
        # model = linear_model.RidgeCV(alphas=1, store_cv_values=True)



        from sklearn.svm import SVR

        model = SVR(kernel='poly',degree=2,C=0.3,gamma = "scale")
        # model = SVR(kernel='rbf',degree=2,C=1,gamma = 5)
        from sklearn.linear_model import RANSACRegressor

        # 训练RANSAC模型
        ransac = RANSACRegressor(SVR(kernel='poly',degree=2,C=0.3,gamma = "scale"),loss='squared_error', max_trials=1000, min_samples=100, residual_threshold=0.1, random_state=42)
        ransac.fit(x, y)

        # 获取内点和离群点
        inlier_mask = ransac.inlier_mask_
        print("inlier_mask",inlier_mask)
        outlier_mask = np.logical_not(inlier_mask)

        x = x[inlier_mask]
        y = y[inlier_mask]


        label_probs = cla_model.predict_proba(x)

        x = np.concatenate((x, label_probs), axis=1)

        model.fit(x, y)
        y_pred = model.predict(x)


        mse = mean_squared_error(y, y_pred)
        r2 = r2_score(y, y_pred)
        # plot_regression_predictions( y, y_pred, title=f'K-flod:{k+1}---test---')

        print("K-flod:", k + 1, "---train---", "r2:", r2, "rmse:", mse)



        x = test_data.reshape(int(test_data.shape[0]), -1)
        # x1 = test_gait.reshape(int(test_gait.shape[0]), -1)
        # x = np.concatenate((x, x1), axis=1)
        y = test_s

        label_probs = cla_model.predict_proba(x)
        x = np.concatenate((x, label_probs), axis=1)

        y_pred = model.predict(x)
        print(y_pred)
        mse = mean_squared_error(y, y_pred)
        r2 = r2_score(y, y_pred)
        # plot_regression_predictions( y, y_pred, title=f'K-flod:{k+1}---test---')

        global global_a
        global_a.append(r2)
        print("K-flod:", k + 1, "---test--", "r2:", r2, "rmse:", mse)


def machine_train_s(data,k, args):

    # for k, k_l in enumerate(data.flodList_c):

    cla_model = load(fr'model/train_fake/cla/svm/svm_model{k}.joblib')

    for nnn in range(1):
        train_data, test_data, train_s, test_s, train_gait, test_gait = data.get_data_s()

        x = train_data.reshape(int(train_data.shape[0]), -1)
        # x1 = train_gait.reshape(int(train_gait.shape[0]), -1)
        # x = np.concatenate((x, x1), axis=1)
        y = train_s
        # import cycle_feature.machine_model as macm
        # model = macm.


        # from sklearn import linear_model
        # model = linear_model.RidgeCV(alphas=1, store_cv_values=True)
        plt_dict = {
            'train_targets': None,
            'train_predsR':None,
            'test_targets': None,
            'test_predsR': None,
            'train_r2': None,
            'test_r2': None,
            'fold': k+1,
            'name_flag':'fakeData',
            "pic_flag":"(data enhance)",
            'outdir':r'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\plt\refScatter'
        }
        from sklearn.svm import SVR

        model = SVR(kernel='poly',degree=2,C=1,gamma = "scale")
        # model = SVR(kernel='rbf',degree=2,C=1,gamma = 5)

        # model = CGBR(
        #     random_seed=42,
        #     learning_rate=0.01,
        #     max_depth=4,iterations=2000,
        #     verbose=False
        # )

        # model = XGBR(
        #     # random_seed=42,
        #     learning_rate=0.25,
        #     max_depth=2,
        #     gamma=0.01,
        #     reg_alpha = 0.5
        #     # iterations=20,
        # )


        label_probs = cla_model.predict_proba(x)

        x = np.concatenate((x, label_probs), axis=1)
        # model = load(fr'model/train_fake/score/svr/svm_model{k}.joblib')

        model.fit(x, y)


        y_pred = model.predict(x)

        mse = mean_squared_error(y, y_pred)
        r2 = r2_score(y, y_pred)
        # plot_regression_predictions( y, y_pred, title=f'K-flod:{k+1}---test---')
        plt_dict['train_targets'] = y.reshape(-1)
        plt_dict['train_r2'] = r2
        plt_dict['train_predsR'] = y_pred.reshape(-1)

        print("K-flod:", k + 1, "---train---", "r2:", r2, "rmse:", mse)
        x = test_data.reshape(int(test_data.shape[0]), -1)
        # x1 = test_gait.reshape(int(test_gait.shape[0]), -1)
        # x = np.concatenate((x, x1), axis=1)
        y = test_s

        label_probs = cla_model.predict_proba(x)

        x = np.concatenate((x, label_probs), axis=1)
        y_pred = model.predict(x)

        error = np.abs(y - y_pred)
        print("error:",error)
        print("y",y)
        print("y_pred",y_pred)

        mse = mean_squared_error(y, y_pred)
        r2 = r2_score(y, y_pred)
        # plt.figure(figsize=(10, 10))
        # plot_regression_predictions( y, y_pred, title=f'K-flod:{k+1}---test---')
        plt_dict['test_targets'] = y.reshape(-1)
        plt_dict['test_r2'] = r2
        plt_dict['test_predsR'] = y_pred.reshape(-1)
        # pltTool.plot_regression_analysis(**plt_dict)
        global global_a
        global_a.append(r2)
        # dump(model, fr'model\train_fake\score\svr\svm_model{k}.joblib')


        print("K-flod:", k + 1, "---test---", "r2:", r2, "rmse:", mse)

def machine_test_s(data,k, args):

    # for k, k_l in enumerate(data.flodList_c):

    cla_model = load(fr'model/train_fake/cla/p3_beforereg/svm_model{k}.joblib')


    for nnn in range(1):
        train_data, test_data, train_s, test_s, train_gait, test_gait = data.get_data_s()

        x = train_data.reshape(int(train_data.shape[0]), -1)
        # x1 = train_gait.reshape(int(train_gait.shape[0]), -1)
        # x = np.concatenate((x, x1), axis=1)
        y = train_s
        # import cycle_feature.machine_model as macm
        # model = macm.
        plt_dict = {
            'train_targets': None,
            'train_predsR':None,
            'test_targets': None,
            'test_predsR': None,
            'train_r2': None,
            'test_r2': None,
            'fold': k+1,
            'pic_flag': '(Data augmentation)',
            'name_flag':'fakeData',
            'outdir':r'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\plt\refScatter'
        }


        model = load(fr'model\train_fake\score\svr\svm_model{k}.joblib')

        label_probs = cla_model.predict_proba(x)

        x = np.concatenate((x, label_probs), axis=1)

        # model.fit(x, y)


        y_pred = model.predict(x)

        mse = mean_squared_error(y, y_pred)
        r2 = r2_score(y, y_pred)
        plt_dict['train_targets'] = y.reshape(-1)
        plt_dict['train_r2'] = r2
        plt_dict['train_predsR'] = y_pred.reshape(-1)



        print("K-flod:", k + 1, "---train---", "r2:", r2, "rmse:", mse)
        x = test_data.reshape(int(test_data.shape[0]), -1)
        # x1 = test_gait.reshape(int(test_gait.shape[0]), -1)
        # x = np.concatenate((x, x1), axis=1)
        y = test_s

        label_probs = cla_model.predict_proba(x)

        x = np.concatenate((x, label_probs), axis=1)
        y_pred = model.predict(x)
        mse = mean_squared_error(y, y_pred)
        r2 = r2_score(y, y_pred)
        plt_dict['test_targets'] = y.reshape(-1)
        plt_dict['test_r2'] = r2
        plt_dict['test_predsR'] = y_pred.reshape(-1)
        global global_a
        global_a.append(r2)
        # dump(model, fr'model\train_fake\score\svr\svm_model{k}.joblib')

        error = np.abs(y - y_pred)
        print("error:",error)
        print("y",y)
        print("y_pred",y_pred)
        pltTool.plot_regression_analysis(**plt_dict)

        print("K-flod:", k + 1, "---test---", "r2:", r2, "rmse:", mse)



def machine_test_s_all(data,k, args):

    # for k, k_l in enumerate(data.flodList_c):

    cla_model = load(fr'model/train_fake/cla/p3_beforereg/svm_model{k}.joblib')



    for nnn in range(1):
        train_data, test_data, train_s, test_s, train_gait, test_gait = data.get_data_s()

        x = train_data.reshape(int(train_data.shape[0]), -1)
        # x1 = train_gait.reshape(int(train_gait.shape[0]), -1)
        # x = np.concatenate((x, x1), axis=1)
        y = train_s
        # import cycle_feature.machine_model as macm
        # model = macm.



        model = load(fr'model\train_fake\score\svr\svm_model{k}.joblib')

        label_probs = cla_model.predict_proba(x)

        x = np.concatenate((x, label_probs), axis=1)

        # model.fit(x, y)


        y_pred = model.predict(x)



        mse = mean_squared_error(y, y_pred)
        r2 = r2_score(y, y_pred)

        print("K-flod:", k + 1, "---train---", "r2:", r2, "rmse:", mse)
        x = test_data.reshape(int(test_data.shape[0]), -1)
        # x1 = test_gait.reshape(int(test_gait.shape[0]), -1)
        # x = np.concatenate((x, x1), axis=1)
        y1 = test_s

        label_probs = cla_model.predict_proba(x)

        x = np.concatenate((x, label_probs), axis=1)
        y_pred1 = model.predict(x)

        return y,y_pred,y1, y_pred1





def plot_all_regression(train_t, train_p, test_t, test_p):

    train_t = np.concatenate(train_t, axis=0)
    train_p = np.concatenate(train_p, axis=0)
    test_t = np.concatenate(test_t, axis=0)
    test_p = np.concatenate(test_p, axis=0)

    test_r2 = r2_score(test_t, test_p)
    train_r2 = r2_score(train_t, train_p)


    plt_dict = {
        'train_targets': None,
        'train_predsR': None,
        'test_targets': None,
        'test_predsR': None,
        'train_r2': None,
        'test_r2': None,
        'fold': "000",
        'pic_flag': '(Data augmentation)',
        'name_flag': 'fakeData',
        'outdir': r'p:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\plt\refScatter'
    }

    plt_dict['train_targets'] = train_t.reshape(-1)
    plt_dict['train_r2'] = train_r2
    plt_dict['train_predsR'] = train_p.reshape(-1)
    plt_dict['test_targets'] = test_t.reshape(-1)
    plt_dict['test_r2'] = test_r2
    plt_dict['test_predsR'] = test_p.reshape(-1)

    pltTool.plot_regression_analysis(**plt_dict)




def machine_train_c_getbest(data, k,args):

    # for k, k_l in enumerate(data.flodList_c):
    for nnn in range(1):

        train_data, train_ir,test_data,  test_ir, train_gait, test_gait = data.get_data_l()
        # train_data, train_ir, test_data, test_ir, train_gait, test_gait = data.get_data_new()

        x = train_data.reshape(int(train_data.shape[0]), -1)
        # x = train_gait.reshape(int(train_gait.shape[0]), -1)
        # x = np.concatenate((x, x1), axis=1)
        y = train_ir
        # import cycle_feature.machine_model as macm
        # model = macm.

        from sklearn.metrics import classification_report

        from sklearn.svm import SVC
        param_grid = {'C': [0.1, 1,5, 10, 50,100],
                      'degree':[1,2,3,4,5,6],
                      # 'max_iter': [50,100,200],
                      'gamma': [1, 0.5,0.1,0.05,0.005, 0.01, 0.001],
                      'kernel': ['rbf', 'linear','poly']}
        model = SVC()
        # model = SVC(kernel='poly',degree=2,C=0.5,gamma = 5, random_state=42)  #0.875 0.875

#         param_grid = {
#
#             'max_depth': [2, 3, 4, 5, 6, 7, 8],
#             'n_estimators': [30, 50, 100, 300, 500, 1000,2000],
#             'learning_rate': [0.1, 0.2, 0.3, 0.4, 0.01, 0.02, 0.03, 0.05, 0.5],
#             # "gamma":[0.0, 0.1, 0.2, 0.3, 0.4],
#             # "reg_alpha":[0.0001,0.001, 0.01, 0.1, 1, 100],
#             "reg_lambda":[0.0001,0.001, 0.01, 0.1, 1, 100],
#             # "min_child_weight": [2,3,4,5,6,7,8],
#             # "colsample_bytree": [0.6, 0.7, 0.8, 0.9],
#             # "subsample":[0.6, 0.7, 0.8, 0.9]
#
# }
        # model = XGBC(
        #     # learning_rate=0.25,
        #     # max_depth=2,
        #     # gamma=0.01,
        #     # reg_alpha = 0.5
        # )


        # model = CGBC(
        #     # learning_rate=0.25,
        #     # max_depth=2,
        #     # gamma=0.01,
        #     # reg_alpha = 0.5
        # )

        # model = SVC(kernel='linear', degree=3, C=1, gamma=10, random_state=42)
        grid = RandomizedSearchCV(model, param_grid, refit=True, verbose=1, cv=5)    #GridSearchCV
        grid.fit(x, y)

        x = test_data.reshape(int(test_data.shape[0]), -1)
        # x1 = test_gait.reshape(int(test_gait.shape[0]), -1)
        # x = np.concatenate((x, x1), axis=1)
        y = test_ir

        # 打印最佳参数和分类报告
        print(f'Best Parameters: {grid.best_params_}')
        print(classification_report(y, grid.predict(x)))


def machine_train_c(data, k,args):

    # for k, k_l in enumerate(data.flodList_c):
    for nnn in range(1):

        train_data, train_ir,test_data,  test_ir, train_gait, test_gait = data.get_data_l()
        # train_data, train_ir, test_data, test_ir, train_gait, test_gait = data.get_data_new()

        x = train_data.reshape(int(train_data.shape[0]), -1)
        x1 = train_gait.reshape(int(train_gait.shape[0]), -1)
        # x = np.concatenate((x, x1), axis=1)
        y = train_ir
        # import cycle_feature.machine_model as macm
        # model = macm.

        from sklearn.svm import SVC

        param = {'kernel': 'poly',
                 'gamma': 0.01,
                 'degree': 2,
                 'C':0.01,
                 "tol":1e-5,
                 "probability":True}

        model = SVC(**param).predict_proba(x) #0.875 0.875

        # model = SVC(kernel='rbf', degree=2, C=0.1, gamma=0.001, random_state=42)
        # model = XGBC(
        #     learning_rate=0.25,
        #     max_depth=2,
        #     gamma=0.01,
        #     reg_alpha = 0.5
        # )

        # model = load(fr'model\train_fake\cla\svm\svm_model{k}.joblib')
        model.fit(x, y)



        y_pred = model.predict(x)

        acc = (y_pred == y).sum() / len(y)

        print("K-flod:", k + 1, "---train---", "acc",acc)
        x = test_data.reshape(int(test_data.shape[0]), -1)
        x1 = test_gait.reshape(int(test_gait.shape[0]), -1)
        # x = np.concatenate((x, x1), axis=1)
        y = test_ir
        y_pred = model.predict(x)
        acc = (y_pred == y).sum() / len(y)
        print(y,y_pred)
        # dump(model, fr'model\train_fake\cla\svm\svm_model{k}.joblib')

        global global_c
        global_c.append(acc)


        print("K-flod:", k + 1, "---test---", "acc",acc)

        # recall = []
        # FPR = []
        # probrange = np.linspace(model.predict_proba(x)[:, 1].min(), model.predict_proba(x)[:, 1].max(), num=50,
        #                         endpoint=False)
        # from sklearn.metrics import confusion_matrix as CM, recall_score as R
        # import matplotlib.pyplot as plt
        #
        # for i in probrange:
        #     y_predict = []
        #     for j in range(x.shape[0]):
        #         if model.predict_proba(x)[j, 1] > i:
        #             y_predict.append(1)
        #         else:
        #             y_predict.append(0)
        #     cm = CM(y, y_predict, labels=[1, 0])
        #     recall.append(cm[0, 0] / cm[0, :].sum())
        #     FPR.append(cm[1, 0] / cm[1, :].sum())
        # recall.sort()
        # FPR.sort()
        # SVC.predict_proba(x)


        # return y, model.decision_function(x),FPR, recall
def train_c(data,k, args):

    args.lr = 0.0001


    best_correct = float('-inf')

    no_upgrade_num = 0

    train_data, train_l, test_data, test_l, train_gait, test_gait = data.get_data_l()

    model = myModel_xgboost(
        seq_dim=18,
        gait_dim=58,
        hidden_dim=32,
        output_dim=2,
    ).cuda()

    # model = myModelCla_nolstm(
    #     seq_dim=18,
    #     gait_dim=58,
    #     hidden_dim=128,
    #     output_dim=2,
    # ).cuda()


    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,weight_decay=0.001)  #
    loss_fun = torch.nn.CrossEntropyLoss()
    scheduler = ExponentialLR(optimizer, gamma=0.9)
    for epoch in range(args.epochs):
        model.train()
        x = torch.from_numpy(train_data).to(args.device).to(torch.float32)
        gait = torch.from_numpy(train_gait).to(args.device).to(torch.float32)
        l = torch.from_numpy(train_l).to(args.device).to(torch.long)
        if len(x)//8 == len(x)/8:
            length = len(x)//8
        else:
            length = len(x) // 8 +1

        for i in range(length):
            if i > len(x)//8:
                x_t = x[i * 8:]
                gait_t = gait[i * 8:]
                l_t = l[i * 8:]
            else:
                x_t = x[i*8:i*8+8]
                gait_t = gait[i*8:i*8+8]
                l_t = l[i*8:i*8+8]
            pre_r = model(x_t, gait_t)
            loss = loss_fun(pre_r, l_t)
            pre_r = torch.nn.functional.softmax(pre_r)
            _, predicted = torch.max(pre_r, 1)

            correct = (predicted == l_t).sum().item()/len(l_t)

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            # if epoch%50 == 0 and epoch != 0:
            #
            #     scheduler.step()

        if epoch % 10 == 0:
            model.eval()
            with torch.no_grad():

                x = torch.from_numpy(train_data).to(args.device).to(torch.float32)
                gait = torch.from_numpy(train_gait).to(args.device).to(torch.float32)
                r = torch.from_numpy(train_l).to(args.device).to(torch.float32)
                pre_r = model(x, gait)
                _, predicted = torch.max(pre_r, 1)

                correct = (predicted == r).sum().item()/len(r)
                print("K-flod:", k + 1, "---train---", "correct:", correct)


                x = torch.from_numpy(test_data).to(args.device).to(torch.float32)
                gait = torch.from_numpy(test_gait).to(args.device).to(torch.float32)
                r = torch.from_numpy(test_l).to(args.device).to(torch.long)
                pre_r = model(x, gait)
                _, predicted = torch.max(pre_r, 1)

                correct = (predicted == r).sum().item() / len(r)

                if correct > best_correct:
                    best_correct = correct
                    no_upgrade_num = 0
                    torch.save(model.state_dict(), fr'model/train_fake/cla/{k}model_best.pth')
                    print("K-flod:", k + 1,"epoch",epoch, "---test---", "correct:", correct)

                    with open(r'model/train_fake/cla/log.txt', 'a') as file:
                        file.write(f"K-flod:{k+1} epoch:{epoch}  ---test---  correct:{correct}\n")
                elif correct <= best_correct:
                    no_upgrade_num += 1
                    print("K-flod:", k + 1,"epoch",epoch, "---test---", "correct:", correct)
    global global_a
    global_a.append(best_correct)


def machine_train_lstm_xgboost(data, k ,args,modeldir):


        model_cls = myModel_xgboost(
            seq_dim=18,
            gait_dim=58,
            hidden_dim=32,
            output_dim=2,
        ).cuda()

        model_cls.load_state_dict(torch.load(modeldir + fr'/{k}model_best.pth'))

        train_data, train_ir, test_data, test_ir, train_gait, test_gait = data.get_data_l()
        _, _, train_s, test_s, _, _ = data.get_data_s()

        # x = train_data.reshape(int(train_data.shape[0]), -1)
        train_data = torch.from_numpy(train_data).to(args.device).to(torch.float32)
        test_data = torch.from_numpy(test_data).to(args.device).to(torch.float32)

        x = model_cls.extract_feature(train_data)
        x = x.detach().cpu().numpy()


        y1 = train_ir
        y2 = train_s

        xgb_params={'max_depth':[3,4,5,6,7],
           'learning_rate':np.linspace(0.1,0.001,20),
           'n_estimators':[100,200],
                    "reg_alpha":[0.05,0.1,0.2],
                    "reg_lambda":[0.05,0.1,0.2],
                    }

        model_c = XGBC( max_depth=4, learning_rate=0.09478, n_estimators=200, #Logloss CrossEntropy
                    reg_alpha=0.05,
                        reg_lambda=0.1
        , eval_metric='auc')


        grid_search = GridSearchCV(estimator=model_c, param_grid=xgb_params, cv=5)
        grid_search.fit(x, y1)
        print("class:  ",grid_search.best_params_)

        model_c = XGBC(iterations=100, max_depth=4, learning_rate=0.0001, loss_function='CrossEntropy',  #Logloss CrossEntropy
                              random_seed=42,eval_metric='auc')
        #
        model_r = XGBR(max_depth=3, learning_rate=0.01142, n_estimators=200, #Logloss CrossEntropy
                    reg_alpha=0.2,
                        reg_lambda=0.2)



        model_c.fit(x, y1)
        model_r.fit(x, y2)

        y_c = model_c.predict(x)
        y_r = model_r.predict(x)

        acc = (y_c == y1).sum() / len(y1)
        mse = mean_squared_error(y2, y_r)
        r2 = r2_score(y2, y_r)

        print("K-flod:", k + 1, "---train---", "acc",acc,"rmse:", mse, "r2:", r2)
        # x = test_data.reshape(int(test_data.shape[0]), -1)

        x = model_cls.extract_feature(test_data)
        x = x.detach().cpu().numpy()

        y1 = test_ir
        y2 = test_s
        y_c = model_c.predict(x)
        y_r = model_r.predict(x)

        acc = (y_c == y1).sum() / len(y1)
        mse = mean_squared_error(y2, y_r)
        r2 = r2_score(y2, y_r)
        print("K-flod:", k + 1, "---test---", "acc",acc,"rmse:", mse, "r2:", r2)
        global global_a
        global_a.append(acc)


def machine_test_c(data, k,test = True):

    # for k, k_l in enumerate(data.flodList_c):
    for nnn in range(1):

        train_data, train_ir,test_data,  test_ir, train_gait, test_gait = data.get_data_l()
        if not test:
            x = train_data.reshape(int(train_data.shape[0]), -1)
            y = train_ir
        else:

            x = test_data.reshape(int(test_data.shape[0]), -1)
            y = test_ir

        model = load(fr'model\train_fake\cla\svm\svm_model{k}.joblib')



        y_pred = model.predict(x)
        acc = (y_pred == y).sum() / len(y)
        print("K-flod:", k + 1, "---train---", "correct:", acc)

        global global_c
        global_c.append(acc)

        return y,model.predict_proba(x)[:,1]



if __name__ == '__main__':
    args = arg_parse()

    kk = [
        0,
        1,
        2,
        3,
        4,
    ]
    # 0 if label == 'off' else 1

    # with open(r'model/train_fake/cla/log.txt', 'w') as file:
    #         pass
    cls_y = []
    cls_pre = []
    FPRL, recallL =[],[]

    test_t = []
    test_p = []
    train_t = []
    train_p = []

    s = False  #True
    for k in kk:
        # data = truedateSet_r_data(k+1)
        data = fakedateSet_r_data(k+1)

        # train_c(data,k, args)
        # train_s(data, k,args)
        # machine_train_s(data,  k,args)  #_getbest

        # machine_train_c(data, k, args)
        a, b = machine_test_c(data, k, s)  #False  True
        cls_y.append(a)
        cls_pre.append(b)
        # FPRL.append(FPR)
        # recallL.append(recall)

        c, d = machine_test_c(data, k, True)  # False  True
        cls_y.append(c)
        cls_pre.append(d)

        # machine_train_s(data,  k,args)  #_getbest
        # machine_test_s(data, k, args)  # _getbest
        # machine_train_selectdata(data,  k,args)


        y,y_pred,y1, y_pred1 = machine_test_s_all(data, k, args)
        train_t.append(y)
        train_p.append(y_pred)
        test_t.append(y1)
        test_p.append(y_pred1)

        # reg_file = rf'P:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\0703\fake_fold_{k + 1}.pkl'
        # with open(reg_file, 'wb') as f:
        #     pickle.dump((y, y_pred, y1, y_pred1, a, b, c, d), f)

        # machine_train_c_getbest(data,  k,args)

        # modeldir = r'F:\yanProject\Bioinformatics_Group\xuanwu_hengxiang\gnn-model-explainer-master\cycle_feature\model\train_fake\cla'
        # machine_train_lstm_xgboost(data, k,args,modeldir)

    plot_all_regression(train_t, train_p, test_t, test_p)
    # if s:
    #     picname = f'auc_fake_test'
    # else:
    #     picname = f'auc_fake_train'
    #
    #
    # pltTool.plot_auc000(cls_y, cls_pre,picname)

    # pltTool.plot_auc000(FPRL, recallL)

    # a = np.array(global_a)
    # print("s",np.mean(a))
    #
    # c = np.array(global_c)
    # print("c",np.mean(c))





        # machine_train_c(data, k,args)
        # train_s(data, args)
        # machine_train_s(data, args)
        # machine_train_c(data, args)
        # machine_train_r(data, args)
