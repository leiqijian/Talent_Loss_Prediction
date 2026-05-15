from typing import overload

from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from xgboost import XGBClassifier

from src.services import BaseServiceConfig,BaseTrainService,BaseTestService
from src.utils.logsUtil import iLogger



class XGBoostConfig(BaseServiceConfig):
    MODEL_NAME = "XGBoost"
    grid_search_params = {
        'n_estimators': [100, 150, 200],
        'max_depth': [3, 4, 5, 6],
        'learning_rate': [0.01, 0.05, 0.1],
        'gamma': [0, 0.1, 0.3, 0.5],
    }
    


class XGBoostTrainService(BaseTrainService):
    """
    逻辑回归XGBoost训练服务类
    """
    def __init__(self, config: XGBoostConfig):
            model = XGBClassifier(random_state=config.Randown_state
                                  ,objective='binary:logistic')
            
            super().__init__(config,model)

            params = {
                 **self.__get_best_params(model)
                 # 因为样本类别不平衡，所以给少数类（离职）样本施加 “权重”，让模型更重视它。
                 # 权重 = 不离职人数 / 离职人数
                 ,'scale_pos_weight': (self.y_train == 0).sum() / (self.y_train == 1).sum()
                 ,'objective': 'binary:logistic',
            }
            self.model.set_params(**params)

    def _feature_engineering(self):
        """
        特征工程处理
        """
        print("执行了XGBoost的特征工程处理")
                # 对名词的特征列进行独热编码处理
        self._encoder_categorical()     

        # # 对数值型特征列进行对数变换处理
        skewness_columns = self._handle_skewness() 
        self._save_skewness_columns(skewness_columns)

        # 对数值型特征列进行标准化处理
        self._handle_standardize()

        # 对类别不平衡问题进行处理
        # self.x_train, self.y_train = self.smote.fit_resample(self.x_train, self.y_train) 

        # 最佳特征选择处理
        best_features_selected = self._best_features_selection()

        # 保存最佳特征列，给测试集使用
        self._save_best_features_selected(best_features_selected) 

        
    def __get_best_params(self,model):
        x_train = self.x_train
        y_train = self.y_train        

        search = RandomizedSearchCV(
            estimator=model,
            param_distributions=self.config.grid_search_params,
            cv=self.config.CV_Folds,
            n_jobs=self.config.n_jobs,
            scoring='roc_auc',
            n_iter=50,
        )

        search.fit(x_train, y_train)
        print("最佳参数组合是:", search.best_params_)
        return search.best_params_
    
    def train(self):
        self.model.fit(self.x_train, self.y_train)


class XGBoostTestService(BaseTestService):
    """
    逻辑回归测试服务类
    """
    def __init__(self, config: XGBoostConfig):
            super().__init__(config)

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

            