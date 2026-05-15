
from src.services.XGBoostService import XGBoostConfig, XGBoostTestService


def test():
    config = XGBoostConfig()
    test_service = XGBoostTestService(config)
    test_service.evaluate()
