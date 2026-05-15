import os
import joblib
import pandas as pd
import numpy as np
from sklearn.feature_selection import RFECV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score, roc_auc_score
from src.utils.logsUtil import iLogger as iLogger



class BaseServiceConfig:
    BASE_MODEL_SAVE_DIR = "models"
    """
    模型保存目录
    """
    TRAIN_DATA_PATH = "data/train.csv"
    TEST_DATA_PATH = "data/test2.csv"
    BASE_MODEL_SAVE_NAME = "model.pkl"
    """
    模型保存名称
    """
    BASE_ENCODER_SAVE_NAME = "encoder.pkl"
    """
    编码器保存名称
    """
    BASE_SCALER_FILE_NAME = "scaler.pkl"
    """
    标准化器保存名称
    """
    BASE_FEATURE_SELECTOR_FILE_NAME = "feature_selector.pkl"
    """
    特征选择器保存名称
    """
    BASE_SMOTE_SAVE_NAME = "smote.pkl"
    """
    SMOTE采样器保存名称
    """
    BASE_SKWNESS_COLUMNS_FILE_NAME = 'skewness_columns.txt'
    """
    对数变换后的特征列保存名称
    """
    BASE_BEST_FEATURES_COLUMN_FILE_NAME = 'best_features_column.txt'
    """
    最佳特征列保存名称
    """
    USELESS_COLUMNS = ['Over18','StandardHours','EmployeeNumber']
    """
    Over18 变量的值都是Y，可以删除
    StandardHours 变量的值都是80，可以删除
    EmployeeNumber 是员工编号，通常是唯一标识每个员工的ID。可以删除
    """
    NOMINAL_COLUMNS = ['BusinessTravel','Department','EducationField','Gender','JobRole','MaritalStatus','OverTime']
    """
    名词的特征列:出差、部门、教育领域、性别、职务、婚姻状态、是否加班
    """
    Randown_state = 42
    CV_Folds = 5

    Feature_Selection_Step = 1 
    """
    特征选择步长
    """
    n_jobs = -1


class BaseTrainService:
    """
    基础训练服务类
    """
    def __init__(self, config: BaseServiceConfig,model):
        self.config = config
        self.source_data = None # 原始训练数据        
        self.nominal_features_encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False) # 对名词的特征列进行独热编码处理器
        self.scaler = StandardScaler() # 对数值型特征列进行标准化处理器
        self.smote = SMOTE(random_state=config.Randown_state) # 对类别不平衡问题进行处理处理器
        self.x_train, self.y_train = None, None # 原始训练数据的特征和目标变量
        self.model = model # 模型实例
        self._get_source_data()

    def save_object(self, obj, file_name):

        dir = os.path.join(self.config.BASE_MODEL_SAVE_DIR, self.config.MODEL_NAME)
        path = os.path.join(dir, file_name)
        if not os.path.exists(dir):
            os.makedirs(dir)
            
        if os.path.exists(path):
            os.remove(path)
        joblib.dump(obj, path)


    def _get_source_data(self):          
        self.source_data =  pd.read_csv(self.config.TRAIN_DATA_PATH)
        # 数据预处理
        self._data_processing() 
        # 特征工程处理
        self._feature_engineering() 


    def _data_processing(self):        
       """
       数据预处理
       """
       # 删除无用列
       self.source_data = self.source_data.drop(self.config.USELESS_COLUMNS, axis=1)

       self.x_train = self.source_data.drop(columns=['Attrition'])
       self.y_train = self.source_data['Attrition']

       

    def _feature_engineering(self):
        """
        特征工程处理
        """
        # 对名词的特征列进行独热编码处理
        self._encoder_categorical()     

        # # 对数值型特征列进行对数变换处理
        skewness_columns = self._handle_skewness() 
        self._save_skewness_columns(skewness_columns)

        # 对数值型特征列进行标准化处理
        self._handle_standardize()

        # 对类别不平衡问题进行处理
        self.x_train, self.y_train = self.smote.fit_resample(self.x_train, self.y_train) 

        # 最佳特征选择处理
        best_features_selected = self._best_features_selection()

        # 保存最佳特征列，给测试集使用
        self._save_best_features_selected(best_features_selected) 

        
    def _encoder_categorical(self):
        """
        对名词的特征列进行独热编码处理
        """
        nominal_features = self.config.NOMINAL_COLUMNS        

        encoded = self.nominal_features_encoder.fit_transform(self.x_train[nominal_features])
        encoded_df = pd.DataFrame(encoded, columns=self.nominal_features_encoder.get_feature_names_out(nominal_features), index=self.x_train.index)

        self.x_train = self.x_train.drop(nominal_features, axis=1)
        self.x_train = pd.concat([self.x_train, encoded_df], axis=1)

    def _handle_skewness(self):
        """
        对数值型特征列进行对数变换处理
        """
        skewness_columns = []
        numeric_cols = self.x_train.select_dtypes(include=['float64', 'int64']).columns
        for col in numeric_cols:
            skewness = self.x_train[col].skew()
            if abs(skewness) > 0.5:  # 设定偏态阈值
                self.x_train[col] = np.log1p(self.x_train[col])
                skewness_columns.append(col)
        return skewness_columns

    def _save_skewness_columns(self, skewness_columns):
        """
        保存对数变换后的特征列
        """
        dir = os.path.join(self.config.BASE_MODEL_SAVE_DIR, self.config.MODEL_NAME)
        os.makedirs(dir, exist_ok=True)
        filename = os.path.join(dir, self.config.BASE_SKWNESS_COLUMNS_FILE_NAME)
        with open(filename, 'w') as f:
            f.write('\n'.join(skewness_columns))

    def _handle_standardize(self):
        """
        对数值型特征列进行标准化处理
        """
        numeric_cols = self.x_train.select_dtypes(include=['float64', 'int64']).columns            
        self.x_train[numeric_cols] = self.scaler.fit_transform(self.x_train[numeric_cols])


    def _best_features_selection(self):
        """
        最佳特征选择处理
        """
        estimator = self.model
        rfecv = RFECV(
            estimator=estimator,
            step=self.config.Feature_Selection_Step,
            cv=StratifiedKFold(self.config.CV_Folds),
            scoring='accuracy',
            n_jobs=self.config.n_jobs
        )


        refecv_result = rfecv.fit_transform(self.x_train, self.y_train)
        self.selected_features = self.x_train.columns[rfecv.support_]

        # iLogger.info(f'最佳特征选择后的特征列: {list(self.selected_features)}')

        self.x_train = pd.DataFrame(refecv_result, columns=self.selected_features)

        return self.selected_features

    def _save_best_features_selected(self, best_features_selected):
        """
        保存最佳特征列
        """
        
        columns_index = list(best_features_selected)
        dir = os.path.join(self.config.BASE_MODEL_SAVE_DIR, self.config.MODEL_NAME)
        os.makedirs(dir, exist_ok=True)
        filename = os.path.join(dir, self.config.BASE_BEST_FEATURES_COLUMN_FILE_NAME)
        with open(filename, 'w') as f:
            f.write('\n'.join(columns_index))
    
class BaseTestService:
    """
    基础测试服务类
    """

    def __init__(self, config: BaseServiceConfig):
        self.config = config
        self.source_data = None # 原始测试数据        
        self.x_test, self.y_test = None, None
        self.x_test_selected = None
        self.selected_features = []
        self.model = self._load_object(config.BASE_MODEL_SAVE_NAME) # 保存模型
        self.scaler = self._load_object(config.BASE_SCALER_FILE_NAME) # 保存标准化器
        self.nominal_features_encoder = self._load_object(config.BASE_ENCODER_SAVE_NAME) # 保存分类特征编码器

        self._get_source_data()
        
    def _get_source_data(self):
        self.source_data =  pd.read_csv(self.config.TEST_DATA_PATH)
        # self._get_best_features_selected()

        self._data_processing()

        self._feature_engineering()


    def _load_object(self, file_name):
        dir = os.path.join(self.config.BASE_MODEL_SAVE_DIR, self.config.MODEL_NAME)
        path = os.path.join(dir, file_name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"文件不存在: {path}")
        return joblib.load(path)

    def _get_best_features_selected(self):
        """
        获取最佳特征列
        """

        filename = os.path.join(self.config.BASE_MODEL_SAVE_DIR, self.config.MODEL_NAME, self.config.BASE_BEST_FEATURES_COLUMN_FILE_NAME)
        with open(filename, 'r') as f:
            columns_index = f.readlines()
            selected_features = [col.strip() for col in columns_index]
        return selected_features
        
    def _data_processing(self):        
        self.x_test = self.source_data.drop(columns=self.config.USELESS_COLUMNS).drop(columns=['Attrition'])
        self.y_test = self.source_data['Attrition']

    def _feature_engineering(self):
        """
        特征工程处理
        """

        # 对名词的特征列进行独热编码处理
        self._encoder_categorical()     

        skewness_columns = self._get_skewness_columns()
        # 对数值型特征列进行对数变换处理
        self._handle_skewness(skewness_columns)

        # 对数值型特征列进行标准化处理
        self._handle_standardize()        

        # 最佳特征选择处理
        selected_features = self._get_best_features_selected()
        self.x_test = self.x_test[selected_features]

    def _encoder_categorical(self):
        """
        对名词的特征列进行独热编码处理
        """

        nominal_features = self.config.NOMINAL_COLUMNS        

        encoded = self.nominal_features_encoder.transform(self.x_test[nominal_features])
        encoded_df = pd.DataFrame(encoded, columns=self.nominal_features_encoder.get_feature_names_out(nominal_features), index=self.x_test.index)

        self.x_test = self.x_test.drop(nominal_features, axis=1)
        self.x_test = pd.concat([self.x_test, encoded_df], axis=1)

    def _get_skewness_columns(self):
        """
        获取数值型特征列的偏态度
        """
        filename = os.path.join(self.config.BASE_MODEL_SAVE_DIR, self.config.MODEL_NAME, self.config.BASE_SKWNESS_COLUMNS_FILE_NAME)
        with open(filename, 'r') as f:
            columns_index = f.readlines()
            skewness_columns = [col.strip() for col in columns_index]
        return skewness_columns

    def _handle_skewness(self, skewness_columns: list):
        """
        对数值型特征列进行对数变换处理
        """        
        for col in skewness_columns:
            self.x_test[col] = np.log1p(self.x_test[col])

    def _handle_standardize(self):
        """
        对数值型特征列进行标准化处理
        """
        scaler = self.scaler
        numeric_cols = self.x_test.select_dtypes(include=['float64', 'int64']).columns       
        self.x_test[numeric_cols] = scaler.transform(self.x_test[numeric_cols])

    def evaluate(self):
        pred = self.model.predict(self.x_test)
        true = self.y_test

        print(classification_report(true, pred))

        y_score = self.model.predict_proba(self.x_test)[:, 1]

        acc = accuracy_score(true, pred) # 准确率

        precision = precision_score(true, pred) # 精确率

        recall = recall_score(true, pred) # 召回率

        f1 = f1_score(true, pred) # F1值

        auc = roc_auc_score(true, y_score) # AUC值

        result = {
            "model_name": self.config.MODEL_NAME,
            "accuracy": round(acc,4),
            "precision": round(precision,4),
            "recall": round(recall,4),
            "f1": round(f1,4),
            "auc": round(auc,4),
        }

        iLogger.info(f'{self.config.MODEL_NAME}模型在验证集上的评估结果: {result}')

        return result