# 人才流失预测项目

## 项目概述

本项目是一个基于机器学习的**人才流失预测系统**，旨在通过分析员工数据，预测员工是否可能离职（Attrition）。该项目采用多种经典机器学习模型进行对比实验，使用贝叶斯优化进行超参数调优，并生成可视化评估结果。

**项目架构：**
```
python_daima/
├── data/                    # 数据集目录
├── image/                   # 输出图像目录
├── src/                     # 源代码目录
│   ├── train_predict/       # 训练预测模块
│   └── utils/               # 工具模块
└── README.md                # 项目说明文档
```

---

## 1. 环境配置

### 1.1 依赖库清单

| 库名称 | 版本号 | 用途 |
| :--- | :--- | :--- |
| Python | 3.8+ | 编程语言 |
| pandas | 1.3.0+ | 数据处理 |
| numpy | 1.21.0+ | 数值计算 |
| scikit-learn | 1.0+ | 机器学习框架 |
| xgboost | 1.5.0+ | XGBoost 模型 |
| lightgbm | 3.3.0+ | LightGBM 模型 |
| scikit-optimize | 0.9.0+ | 贝叶斯优化 |
| matplotlib | 3.4.0+ | 可视化绘图 |
| seaborn | 0.11.0+ | 统计图表 |
| loguru | 0.6.0+ | 日志管理 |

### 1.2 安装方式

#### 方式一：使用 pip 安装

```bash
# 安装核心依赖
pip install pandas==1.3.5 numpy==1.21.6 scikit-learn==1.0.2

# 安装梯度提升模型
pip install xgboost==1.6.1 lightgbm==3.3.2

# 安装贝叶斯优化和可视化库
pip install scikit-optimize==0.9.0 matplotlib==3.4.3 seaborn==0.11.2

# 安装日志库
pip install loguru==0.6.0
```

#### 方式二：使用 conda 安装

```bash
# 创建环境
conda create -n talent_attrition python=3.8

# 激活环境
conda activate talent_attrition

# 安装依赖
conda install pandas=1.3.5 numpy=1.21.6 scikit-learn=1.0.2
conda install -c conda-forge xgboost=1.6.1 lightgbm=3.3.2
conda install matplotlib=3.4.3 seaborn=0.11.2
pip install scikit-optimize==0.9.0 loguru==0.6.0
```

---

## 2. 数据说明

### 2.1 数据来源

本项目使用的数据集来自 IBM 员工流失模拟数据，包含员工的个人信息、工作情况、薪资待遇等多维度特征。

### 2.2 数据集文件

| 文件 | 路径 | 说明 |
| :--- | :--- | :--- |
| 训练集 | `data/train.csv` | 用于模型训练，包含 1470 条记录 |
| 测试集 | `data/test2.csv` | 用于模型评估，包含 368 条记录 |

### 2.3 字段详细说明

数据集共包含 31 个字段，其中 1 个标签字段（Attrition）和 30 个特征字段。

#### 2.3.1 标签字段

| 字段名 | 数据类型 | 取值范围 | 含义 |
| :--- | :--- | :--- | :--- |
| **Attrition** | 整数 | 0, 1 | 员工是否离职：0=未离职，1=已离职 |

#### 2.3.2 数值型特征

| 字段名 | 数据类型 | 取值范围 | 含义 |
| :--- | :--- | :--- | :--- |
| Age | 整数 | 18-60 | 员工年龄 |
| DistanceFromHome | 整数 | 1-29 | 家到公司的距离（英里） |
| Education | 整数 | 1-4 | 教育程度：1=高中，2=大专，3=本科，4=硕士 |
| EmployeeNumber | 整数 | 1-2068 | 员工编号（唯一标识） |
| EnvironmentSatisfaction | 整数 | 1-4 | 工作环境满意度：1=低，2=中，3=高，4=很高 |
| JobInvolvement | 整数 | 1-4 | 工作投入度：1=低，2=中，3=高，4=很高 |
| JobLevel | 整数 | 1-5 | 职位等级 |
| JobSatisfaction | 整数 | 1-4 | 工作满意度：1=低，2=中，3=高，4=很高 |
| MonthlyIncome | 整数 | 1009-19999 | 月收入（美元） |
| NumCompaniesWorked | 整数 | 0-9 | 曾工作过的公司数量 |
| PercentSalaryHike | 整数 | 11-25 | 薪资涨幅百分比 |
| PerformanceRating | 整数 | 3-4 | 绩效评级：3=达标，4=优秀 |
| RelationshipSatisfaction | 整数 | 1-4 | 同事关系满意度：1=低，2=中，3=高，4=很高 |
| StandardHours | 整数 | 80 | 标准工作时长（固定值） |
| StockOptionLevel | 整数 | 0-3 | 股票期权等级 |
| TotalWorkingYears | 整数 | 0-40 | 总工作年限 |
| TrainingTimesLastYear | 整数 | 0-6 | 去年培训次数 |
| WorkLifeBalance | 整数 | 1-4 | 工作生活平衡：1=差，2=一般，3=好，4=很好 |
| YearsAtCompany | 整数 | 0-40 | 在当前公司工作年限 |
| YearsInCurrentRole | 整数 | 0-18 | 当前职位任职年限 |
| YearsSinceLastPromotion | 整数 | 0-15 | 距上次晋升年限 |
| YearsWithCurrManager | 整数 | 0-17 | 与现任经理共事年限 |

#### 2.3.3 分类型特征

| 字段名 | 数据类型 | 取值 | 含义 |
| :--- | :--- | :--- | :--- |
| BusinessTravel | 字符串 | Travel_Rarely, Travel_Frequently, Non-Travel | 出差频率 |
| Department | 字符串 | Sales, Research & Development, Human Resources | 部门 |
| EducationField | 字符串 | Life Sciences, Medical, Marketing, Technical Degree, Other, Human Resources | 教育领域 |
| Gender | 字符串 | Male, Female | 性别 |
| JobRole | 字符串 | Sales Executive, Research Scientist, Laboratory Technician, Manufacturing Director, Healthcare Representative, Manager, Sales Representative, Research Director, Human Resources | 职位角色 |
| MaritalStatus | 字符串 | Single, Married, Divorced | 婚姻状况 |
| Over18 | 字符串 | Y | 是否年满 18 岁（固定值） |
| OverTime | 字符串 | Yes, No | 是否加班 |

### 2.4 数据预处理流程

```
原始数据 → 缺失值处理 → 重复行删除 → 异常值处理 → 分类特征编码 → 标准化 → 训练数据
```

**预处理策略：**

1. **缺失值处理**：数值特征用中位数填充，分类特征用众数填充
2. **异常值处理**：采用 3σ原则，使用边界值替换异常值
3. **分类编码**：使用 LabelEncoder 将分类特征转换为数值型
4. **标准化**：使用 StandardScaler 对特征进行标准化处理

---

## 3. 训练流程

### 3.1 训练步骤

```
1. 数据准备 → 2. 数据预处理 → 3. 特征选择 → 4. 模型训练 → 5. 模型评估 → 6. 结果可视化
```

### 3.2 执行命令

#### 方式一：直接运行训练脚本

```bash
# 进入训练脚本目录
cd src/train_predict

# 运行训练脚本
python train_and_val.py
```

#### 方式二：分步执行（适合调试）

```bash
# 进入项目根目录
cd d:\ying-wen-wenjiang\python_daima

# 启动 Python 交互环境
python

# 导入模块
from src.utils.data_handel import DataHandler
from src.train_predict.train_and_val import train_all_models, plot_metrics
from sklearn.preprocessing import StandardScaler

# 1. 加载数据
processor = DataHandler()
x_train, x_test, y_train, y_test = processor.get_data()

# 2. 特征选择（移除冗余特征）
x_train.drop(['Over18', 'StandardHours', 'EmployeeNumber'], axis=1, inplace=True)
x_test.drop(['Over18', 'StandardHours', 'EmployeeNumber'], axis=1, inplace=True)

# 3. 标准化
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# 4. 训练所有模型
train_all_models(x_train, x_test, y_train, y_test)

# 5. 绘制对比图
plot_metrics()
```

### 3.3 参数配置

#### 贝叶斯优化参数

| 参数 | 说明 | 搜索范围 |
| :--- | :--- | :--- |
| n_iter | 迭代次数 | 12 |
| cv | 交叉验证折数 | 5 |
| n_jobs | CPU 核心数 | -1（全部） |
| random_state | 随机种子 | 42 |

#### 模型参数搜索空间

**逻辑回归：**
- C（正则化参数）：0.001 ~ 100（对数均匀分布）
- solver（优化器）：saga, lbfgs

**决策树：**
- max_depth（最大深度）：2 ~ 15
- min_samples_split（最小分裂样本数）：2 ~ 15

**随机森林：**
- n_estimators（树数量）：50 ~ 300
- max_depth（最大深度）：3 ~ 16
- min_samples_split（最小分裂样本数）：2 ~ 10

**XGBoost / LightGBM：**
- learning_rate（学习率）：0.01 ~ 0.3
- max_depth（最大深度）：2 ~ 10
- n_estimators（树数量）：50 ~ 300

---

## 4. 评估指标

### 4.1 指标说明

本项目采用以下 5 个核心评估指标：

| 指标 | 计算公式 | 取值范围 | 说明 |
| :--- | :--- | :--- | :--- |
| **准确率** | (TP + TN) / (TP + TN + FP + FN) | [0, 1] | 整体预测正确率 |
| **精确率** | TP / (TP + FP) | [0, 1] | 预测为离职的样本中实际离职的比例 |
| **召回率** | TP / (TP + FN) | [0, 1] | 实际离职的样本中被正确预测的比例 |
| **F1 分数** | 2 * Precision * Recall / (Precision + Recall) | [0, 1] | 精确率和召回率的调和平均 |
| **AUC** | ROC 曲线下面积 | [0.5, 1] | 模型区分能力的综合度量 |

**混淆矩阵术语：**
- TP（真阳性）：实际离职，预测离职
- TN（真阴性）：实际未离职，预测未离职
- FP（假阳性）：实际未离职，预测离职（误报）
- FN（假阴性）：实际离职，预测未离职（漏报）

### 4.2 评估结果解读

#### 模型性能对比图

![模型性能对比图](image/模型全指标对比图.png)

*图 1：各模型在测试集上的性能指标对比（按 AUC 降序排列）*

#### 各模型混淆矩阵

![逻辑回归混淆矩阵](image/逻辑回归_混淆矩阵.png)

*图 2：逻辑回归模型混淆矩阵*

![决策树混淆矩阵](image/决策树_混淆矩阵.png)

*图 3：决策树模型混淆矩阵*

![随机森林混淆矩阵](image/随机森林_混淆矩阵.png)

*图 4：随机森林模型混淆矩阵*

![XGBoost 混淆矩阵](image/XGBoost_混淆矩阵.png)

*图 5：XGBoost 模型混淆矩阵*

![LightGBM 混淆矩阵](image/LightGBM_混淆矩阵.png)

*图 6：LightGBM 模型混淆矩阵*

### 4.3 结果分析

**模型性能特点：**

1. **集成模型表现最优**：XGBoost 和 LightGBM 在所有指标上均表现最佳，说明梯度提升算法对该数据集具有较好的拟合能力。

2. **模型复杂度与性能正相关**：随机森林 > 决策树，XGBoost/LightGBM > 逻辑回归，体现了模型复杂度对性能的影响。

3. **类别不平衡问题**：从混淆矩阵可以看出，离职样本（正类）的数量较少，模型在正类上的召回率相对较低，这是典型的类别不平衡问题。

4. **模型选择建议**：
   - 追求最高精度：选择 XGBoost 或 LightGBM
   - 追求可解释性：选择逻辑回归或决策树
   - 追求平衡性能：选择随机森林

---

## 附录

### A. 项目文件结构

```
python_daima/
├── data/
│   ├── train.csv           # 训练数据集
│   └── test2.csv           # 测试数据集
├── image/
│   ├── 逻辑回归_混淆矩阵.png   # 逻辑回归混淆矩阵
│   ├── 决策树_混淆矩阵.png     # 决策树混淆矩阵
│   ├── 随机森林_混淆矩阵.png   # 随机森林混淆矩阵
│   ├── XGBoost_混淆矩阵.png    # XGBoost 混淆矩阵
│   ├── LightGBM_混淆矩阵.png   # LightGBM 混淆矩阵
│   └── 模型全指标对比图.png     # 模型对比图
├── src/
│   ├── train_predict/
│   │   ├── logs/           # 日志目录
│   │   ├── __init__.py
│   │   └── train_and_val.py  # 训练主脚本
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── data_handel.py    # 数据处理工具
│   │   └── logsUtil.py       # 日志工具
│   ├── data_handel.py       # 数据处理（根目录版本）
│   └── functino_one.py      # 特征函数示例
├── hello.py                # 测试文件
├── README.md               # 项目说明文档
├── README.en.md            # 英文说明文档
└── 人才流失预测模型项目报告.ipynb  # 项目报告
```

### B. 日志说明

日志文件存储在 `src/train_predict/logs/` 目录下，按日期分层存储：
- `info.log`：记录训练过程的 INFO 级别日志
- `error.log`：记录 WARNING 及以上级别的日志

### C. 注意事项

1. 运行训练脚本前，请确保 `data/` 目录下存在 `train.csv` 和 `test2.csv` 文件
2. 首次运行会自动创建 `image/` 目录
3. 训练过程可能需要较长时间（取决于 CPU 性能），建议在后台运行
4. 建议使用 Python 3.8 及以上版本以避免兼容性问题

---

**项目版本**：1.0  
**最后更新**：2026 年 5 月  
**作者**：广州 7 期机器学习实战学生作业组
