from src.utils.common import get_sys_args


if __name__ == "__main__":
    args = get_sys_args()
    if args.model == "LGR":
        print('执行逻辑回归模型训练')
        from src.train.LogisticRegressionTrain import train as train
        train()
    elif args.model == "RF":
        print('执行随机森林模型训练')
        from src.train.RandomForesetTrain import train as train
        train()
    elif args.model == "DT":
        print('执行决策树模型训练')
        from src.train.DecisionTreeTrain import train as train
        train()
    elif args.model == "XGB":
        print('执行XGBBoost模型训练')
        from src.train.XGBoostTrain import train as train
        train()
    elif args.model == "SVM":
        print('执行SVM模型训练')
        from src.train.SVMTrain import train as train
        train()
    else:
        raise ValueError(f"不支持的模型: {args.model}")
    

    