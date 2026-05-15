import pandas as pd

from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier

from src.services import BaseServiceConfig,BaseTrainService,BaseTestService
from src.utils.logsUtil import iLogger



class DecisionTreeConfig(BaseServiceConfig):
    MODEL_NAME = "DecisionTree"
    grid_search_params = {
        'max_depth': [3, 5, 7, 10, 15,],
        'min_samples_split': [2, 5, 10],
    }



class DecisionTreeTrainService(BaseTrainService):
    """
    决策树训练服务类
    """
    def __init__(self, config: DecisionTreeConfig):
            model = DecisionTreeClassifier(random_state=config.Randown_state)
            
            super().__init__(config,model)
            params = {
                 **self.__get_best_params(model),
                 'class_weight': 'balanced'
            }
            self.model.set_params(**params)
        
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


class DecisionTreeTestService(BaseTestService):
    """
    逻辑回归测试服务类
    """
    def __init__(self, config: DecisionTreeConfig):
            super().__init__(config)
            