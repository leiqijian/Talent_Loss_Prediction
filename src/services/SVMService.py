import pandas as pd
from sklearn.feature_selection import SelectFromModel
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV

from src.services import BaseServiceConfig, BaseTrainService, BaseTestService
from src.utils.logsUtil import iLogger


# ===================== SVM 配置类 =====================
class SVMServiceConfig(BaseServiceConfig):
    MODEL_NAME = "SVM"  # 模型文件夹名称
    # SVM 常用调参组合
    grid_search_params = {
        "C": [0.1, 1, 10, 100],
        "kernel": ["linear"],  # 关键：只保留线性核
        "probability": [True]
    }


# ===================== SVM 训练服务 =====================
class SVMTrainService(BaseTrainService):
    def __init__(self, config: SVMServiceConfig):   
        # 初始化SVM模型
        # 先创建 线性SVM → 确保一上来就有 coef_，不会报错
        model = SVC(random_state=config.Randown_state, kernel="linear")
        super().__init__(config, model)
        # 网格搜索最优参数
        self.model.set_params(**self.__get_best_params(model))

    def __get_best_params(self, model):
        search = GridSearchCV(
            estimator=model,
            param_grid=self.config.grid_search_params,
            cv=self.config.CV_Folds,
            n_jobs=self.config.n_jobs,
            scoring="accuracy"
        )
        search.fit(self.x_train, self.y_train)
        print("SVM 最佳参数：", search.best_params_)
        return search.best_params_
    
    def _best_features_selection(self):
        """重写：SVM用SelectFromModel替代RFECV，支持RBF核"""
        print("SVM 特征选择...")
        selector = SelectFromModel(estimator=self.model)
        X_selected = selector.fit_transform(self.x_train, self.y_train)
        self.selected_features = self.x_train.columns[selector.get_support()]
        self.x_train = pd.DataFrame(X_selected, columns=self.selected_features)
        return self.selected_features

    def train(self):
        # 训练模型
        self.model.fit(self.x_train, self.y_train)
        # 保存所有需要的组件
        self.save_object(self.model, self.config.BASE_MODEL_SAVE_NAME)
        self.save_object(self.scaler, self.config.BASE_SCALER_FILE_NAME)
        self.save_object(self.nominal_features_encoder, self.config.BASE_ENCODER_SAVE_NAME)


# ===================== SVM 测试服务 =====================
class SVMTestService(BaseTestService):
    def __init__(self, config: SVMServiceConfig):
        super().__init__(config)