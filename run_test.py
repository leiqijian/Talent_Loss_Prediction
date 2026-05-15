from src.utils.common import get_sys_args


if __name__ == "__main__":
    args = get_sys_args()

    if args.model == "LGR":
        from src.test.LogisticRegressionTest import test as test
        test()
    elif args.model == "RF":
        from src.test.RandomForestTest import test as test
        test()
    elif args.model == "DT":
        from src.test.DecisionTreeTest import test as test
        test()
    elif args.model == "XGB":
        from src.test.XGBoostTest import test as test
        test()
    elif args.model == "SVM":
        print('执行SVM模型测试')
        from src.test.SVMTest import test as test
        test()
    elif args.model == "ALL":
        from src.test.LogisticRegressionTest import test as test
        test()
        from src.test.RandomForestTest import test as test
        test()
        from src.test.DecisionTreeTest import test as test
        test()
        from src.test.XGBoostTest import test as test
        test()
        from src.test.SVMTest import test as test
        test()
    else:
        raise ValueError(f"不支持的模型: {args.model}")
