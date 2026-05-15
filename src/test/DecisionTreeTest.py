
from src.services.DecisionTreeService import DecisionTreeConfig, DecisionTreeTestService


def test():
    config = DecisionTreeConfig()
    test_service = DecisionTreeTestService(config)
    test_service.evaluate()
