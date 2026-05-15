
from src.services.LogisticRegressionService import LogisticRegressionConfig, LogisticRegressionTestService


def test():
    config = LogisticRegressionConfig()
    test_service = LogisticRegressionTestService(config)
    test_service.evaluate()