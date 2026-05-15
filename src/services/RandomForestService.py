import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import GridSearchCV

from src.services import BaseServiceConfig,BaseTrainService,BaseTestService
from src.utils.logsUtil import iLogger



class RandomForestConfig(BaseServiceConfig):
    MODEL_NAME = "RandomForest"
    grid_search_params = {
        'n_estimators': [100,150,200],
        'max_depth': [3,4,5,6],
        'class_weight': ['balanced', 'balanced_subsample']
    }


class RandomForestTrainService(BaseTrainService):
    """
    逻辑回归训练服务类
    """
    def __init__(self, config: RandomForestConfig):
            model = RandomForestClassifier(random_state=config.Randown_state)
            
            super().__init__(config,model)
            self.model.set_params(**self.__get_best_params(model))

        
    def __get_best_params(self,model):   

        search = GridSearchCV(
            estimator=model,
            param_grid=self.config.grid_search_params,
            cv=self.config.CV_Folds,
            n_jobs=self.config.n_jobs
        )

        search.fit(self.x_train, self.y_train)
        print("最佳参数组合是:", search.best_params_)
        return search.best_params_
        
    
    def train(self):
        self.model.fit(self.x_train, self.y_train)


class RandomForestTestService(BaseTestService):
    """
    逻辑回归测试服务类
    """
    def __init__(self, config: RandomForestConfig):
            super().__init__(config)
            