
from src.services.LogisticRegressionService import LogisticRegressionConfig, LogisticRegressionTrainService


def train():
    config = LogisticRegressionConfig()
    train_service = LogisticRegressionTrainService(config)
    train_service.train()
    train_service.save_object(train_service.model,config.BASE_MODEL_SAVE_NAME) # 保存模型
    train_service.save_object(train_service.scaler,config.BASE_SCALER_FILE_NAME) # 保存标准化器
    train_service.save_object(train_service.nominal_features_encoder,config.BASE_ENCODER_SAVE_NAME) # 保存分类特征编码器
    train_service.save_object(train_service.smote,config.BASE_SMOTE_SAVE_NAME) # 保存SMOTE采样器