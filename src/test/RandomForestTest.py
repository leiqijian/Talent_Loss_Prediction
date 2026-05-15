
from src.services.RandomForestService import RandomForestConfig, RandomForestTestService


def test():
    config = RandomForestConfig()
    test_service = RandomForestTestService(config)
    test_service.evaluate() 
