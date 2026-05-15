import pandas as pd
from sklearn.linear_model import LogisticRegression

from sklearn.model_selection import GridSearchCV

from src.services import BaseServiceConfig,BaseTrainService,BaseTestService
from src.utils.logsUtil import iLogger



class LogisticRegressionConfig(BaseServiceConfig):
    MODEL_NAME = "LogisticRegression"
    grid_search_params = {
        "max_iter": [800, 1000, 1500, 2000]
    }



class LogisticRegressionTrainService(BaseTrainService):
    """
    逻辑回归训练服务类
    """
    def __init__(self, config: LogisticRegressionConfig):
            model = LogisticRegression(random_state=config.Randown_state)
            
            super().__init__(config,model)
            self.model.set_params(**self.__get_best_params(model))
        
    def __get_best_params(self,model):
        x_train = self.x_train
        y_train = self.y_train        

        search = GridSearchCV(
            estimator=model,
            param_grid=self.config.grid_search_params,
            cv=self.config.CV_Folds,
            n_jobs=self.config.n_jobs
        )

        search.fit(x_train, y_train)
        print("最佳参数组合是:", search.best_params_)

        result = search.best_params_ 
        # result = {
        #       "max_iter": 1000
        # }
        
        return result
    
    def train(self):
        self.model.fit(self.x_train, self.y_train)


class LogisticRegressionTestService(BaseTestService):
    """
    逻辑回归测试服务类
    """
    def __init__(self, config: LogisticRegressionConfig):
            super().__init__(config)
            