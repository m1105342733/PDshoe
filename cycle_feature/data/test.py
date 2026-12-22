import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc, roc_auc_score
import matplotlib.pyplot as plt
from scipy import interp

# 加载数据集（这里使用scikit-learn的内置数据集作为示例）
iris = datasets.load_iris()
X = iris.data
y = iris.target

# 为了演示，我们只取两类，并二值化标签
X, y = X[y != 2], y[y != 2]
y = label_binarize(y, classes=[0, 1])
n_classes = y.shape[1]

# 分割数据集为训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=0)

# 为了演示，我们假设有一个分类器已经拟合了数据
# 这里我们使用一个简单的逻辑回归模型
from sklearn.linear_model import LogisticRegression
classifier = LogisticRegression()
classifier.fit(X_train, y_train)

# 计算每个类的ROC曲线和AUC
fpr = dict()
tpr = dict()
roc_auc = dict()
for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(y_test[:, i], classifier.predict_proba(X_test)[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# 计算所有类的平均ROC曲线和AUC
# 首先，计算所有类的所有FPR和TPR
all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
mean_tpr = np.zeros_like(all_fpr)
for i in range(n_classes):
    mean_tpr += interp(all_fpr, fpr[i], tpr[i])

# 平均TPR和FPR
mean_tpr /= n_classes

# 计算平均AUC
roc_auc["macro"] = auc(all_fpr, mean_tpr)

# 绘制ROC曲线
plt.figure()
plt.plot(fpr[0], tpr[0], label='ROC curve (area = %0.2f)' % roc_auc[0])
plt.plot([0, 1], [0, 1], 'k--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic example')
plt.legend(loc="lower right")
plt.show()

# 绘制平均ROC曲线
plt.figure()
plt.plot(all_fpr, mean_tpr, color='b', label='Mean ROC (area = %0.2f)' % roc_auc["macro"])
plt.plot([0, 1], [0, 1], 'k--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Average Receiver Operating Characteristic')
plt.legend(loc="lower right")
plt.show()
