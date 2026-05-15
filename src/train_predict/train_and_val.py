import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import os
import warnings
import logging
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, classification_report

# 全局字体设置
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 关闭警告
warnings.filterwarnings("ignore")
logging.getLogger("lightgbm").setLevel(logging.ERROR)
logging.getLogger("skopt").setLevel(logging.ERROR)
logging.getLogger("xgboost").setLevel(logging.ERROR)

# ====================== 工具导入 ======================
from src.utils.logsUtil import iLogger
from src.utils.data_handel import DataHandler

# ====================== 机器学习库 ======================
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# ====================== 贝叶斯优化 ======================
from skopt import BayesSearchCV
from skopt.space import Real, Categorical, Integer

# ====================== 全局变量 ======================
log = iLogger
processor = DataHandler()

model_names = []
auc_scores = []
f1_scores = []
precision_scores = []
recall_scores = []


# 1. 训练函数
def train_model(model, search_space, name, x_train, x_test, y_train, y_test):
    log.info(f" 开始训练：{name}")

    x_train_proc = x_train.copy()
    x_test_proc = x_test.copy()

    # 逻辑回归：标准化
    if name == "逻辑回归":
        model.set_params(class_weight='balanced', max_iter=5000)
        scaler = StandardScaler()
        x_train_proc = scaler.fit_transform(x_train_proc)
        x_test_proc = scaler.transform(x_test_proc)

    # 贝叶斯搜索
    opt = BayesSearchCV(
        model, search_space,
        n_iter=12, cv=5, n_jobs=-1, random_state=42, scoring='roc_auc'
    )
    opt.fit(x_train_proc, y_train)
    best = opt.best_estimator_
    y_prob = best.predict_proba(x_test_proc)[:, 1]

    # 最终最优平衡阈值
    # threshold = 0.5
    # threshold = 0.45
    threshold = 0.4
    y_pred = (y_prob >= threshold).astype(int)

    # 指标
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    report = classification_report(y_test, y_pred, output_dict=True)
    macro_f1 = report['macro avg']['f1-score']
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    model_names.append(name)
    auc_scores.append(auc)
    f1_scores.append(macro_f1)
    precision_scores.append(precision)
    recall_scores.append(recall)

    log.info(f" {name} 训练完成")
    log.info(f"最优参数: {opt.best_params_}")
    log.info(f"AUC:{auc:.4f} | F1:{macro_f1:.4f} | Precision:{precision:.4f} | Recall:{recall:.4f}")

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["预测不离职", "预测离职"],
                yticklabels=["真实不离职", "真实离职"])
    plt.title(f"{name} 混淆矩阵")
    plt.tight_layout()
    plt.savefig(f"../../image/{name}_cm.png", dpi=150)
    plt.close()

    return best


# 2. 批量训练
def train_all_models(x_train, x_test, y_train, y_test):
    # 逻辑回归
    train_model(
        LogisticRegression(),
        {"C": Real(0.01, 300, "log-uniform"), "solver": Categorical(["saga", "lbfgs"])},
        "逻辑回归", x_train, x_test, y_train, y_test
    )

    # 随机森林
    train_model(
        RandomForestClassifier(random_state=42),
        {
            "n_estimators": Integer(100, 250),
            "max_depth": Integer(4, 10),
            "min_samples_split": Integer(2, 8)
        },
        "随机森林", x_train, x_test, y_train, y_test
    )

    # XGBoost
    train_model(
        # XGBClassifier(eval_metric="logloss", verbosity=0, random_state=42, scale_pos_weight=7),
        # XGBClassifier(eval_metric="logloss", verbosity=0, random_state=42, scale_pos_weight=6),
        XGBClassifier(eval_metric="logloss", verbosity=0, random_state=42, scale_pos_weight=5),
        {
            "learning_rate": Real(0.02, 0.1, "log-uniform"),
            "max_depth": Integer(3, 7),
            "n_estimators": Integer(100, 220),
            "subsample": Real(0.7, 0.9),
            "colsample_bytree": Real(0.7, 0.9),
            "reg_alpha": Real(0.01, 0.5),
            "reg_lambda": Real(0.5, 5)
        },
        "XGBoost", x_train, x_test, y_train, y_test
    )

    # LightGBM
    train_model(
        LGBMClassifier(random_state=42,verbose=-1, silent=True, force_col_wise=True),
        {
            "learning_rate": Real(0.02, 0.12, "log-uniform"),
            "max_depth": Integer(3, 6),
            "n_estimators": Integer(100, 250),
            "subsample": Real(0.7, 0.9),
            "colsample_bytree": Real(0.7, 0.9),
            "reg_alpha": Real(0.01, 0.5),
            "reg_lambda": Real(0.5, 5)
        },
        "LightGBM", x_train, x_test, y_train, y_test
    )


# 3. 绘图
def plot_metrics():
    log.info("绘制模型对比图")
    # 把【模型名, auc, 精确率, 召回率, f1】打包成元组，保证一一对应
    model_data = list(zip(model_names, auc_scores, precision_scores, recall_scores, f1_scores))

    # 按 AUC 降序排序
    model_data_sorted = sorted(model_data, key=lambda x: x[1], reverse=True)

    # 解包：名字、auc、精确率、召回率、f1 仍然严格对应
    names_sorted = [item[0] for item in model_data_sorted]
    auc_sorted = [item[1] for item in model_data_sorted]
    prec_sorted = [item[2] for item in model_data_sorted]
    rec_sorted = [item[3] for item in model_data_sorted]
    f1_sorted = [item[4] for item in model_data_sorted]

    x = np.arange(len(names_sorted))
    width = 0.2

    colors = {"AUC": "#1f77b4", "精确率": "#ff7f0e", "召回率": "#2ca02c", "Macro F1": "#d62728"}
    plt.figure(figsize=(16, 8))

    bar1 = plt.bar(x - 1.5 * width, auc_sorted, width, label="AUC", color=colors["AUC"])
    bar2 = plt.bar(x - 0.5 * width, prec_sorted, width, label="精确率", color=colors["精确率"])
    bar3 = plt.bar(x + 0.5 * width, rec_sorted, width, label="召回率", color=colors["召回率"])
    bar4 = plt.bar(x + 1.5 * width, f1_sorted, width, label="Macro F1", color=colors["Macro F1"])

    def add_labels(bars):
        for b in bars:
            h = b.get_height()
            plt.text(b.get_x() + b.get_width() / 2, h + 0.005, f"{h:.2f}", ha="center", fontsize=10)

    add_labels(bar1)
    add_labels(bar2)
    add_labels(bar3)
    add_labels(bar4)

    plt.xlabel("模型")
    plt.ylabel("分数")
    plt.title("模型性能对比（按AUC降序）")
    plt.xticks(x, names_sorted)
    plt.grid(axis='y', linestyle='--', alpha=0.3)
    plt.legend(fontsize=12)
    plt.ylim(0, 1.0)
    plt.tight_layout()
    plt.savefig("../../image/最终版模型全指标对比图.png", dpi=300)
    plt.close()


if __name__ == '__main__':
    if not os.path.exists("../../image"):
        os.makedirs("../../image")

    log.info("=" * 60)
    log.info("项目启动 —— 最终完美版")
    log.info("=" * 60)

    # 1. 读取数据
    x_train, x_test, y_train, y_test = processor.get_data()

    # 2. 训练
    train_all_models(x_train, x_test, y_train, y_test)

    # 3. 画图
    plot_metrics()
    log.info("全部执行完成！")