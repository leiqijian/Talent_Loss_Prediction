from src.services.SVMService import SVMServiceConfig, SVMTestService


def test():
    config = SVMServiceConfig()
    test_service = SVMTestService(config)
    test_service.evaluate()
