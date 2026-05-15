import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder


class DataHandler(object):
    def __init__(self):
        self.train = None
        self.test = None
        self.label_encoders = {}  # 编码器,方便后续使用

    def get_data(self):
        """
        读取数据 + 完整预处理
        返回：清洗后的 train, test
        """
        self.train = pd.read_csv("../../data/train.csv")
        self.test = pd.read_csv("../../data/test2.csv")
        # print("columns", self.train.dtypes)

        # 统一预处理（训练集 + 测试集）
        self._handle_missing_values()
        self._handle_duplicates()
        self._handle_outliers()
        # self._encode_categorical_features()

        # 删无用列
        drop_cols = ['EmployeeNumber', 'Over18', 'StandardHours']
        self.train = self.train.drop(columns=drop_cols, errors='ignore')
        self.test = self.test.drop(columns=drop_cols, errors='ignore')

        # OneHot 编码（完全和简单版一致）
        cat_cols = self.train.select_dtypes(include=['object']).columns.tolist()
        self.encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

        train_enc = self.encoder.fit_transform(self.train[cat_cols])
        test_enc = self.encoder.transform(self.test[cat_cols])

        # 转DataFrame
        train_enc_df = pd.DataFrame(train_enc, columns=self.encoder.get_feature_names_out(cat_cols),
                                    index=self.train.index)
        test_enc_df = pd.DataFrame(test_enc, columns=self.encoder.get_feature_names_out(cat_cols),
                                   index=self.test.index)

        # 合并
        self.train = pd.concat([self.train.drop(columns=cat_cols), train_enc_df], axis=1)
        self.test = pd.concat([self.test.drop(columns=cat_cols), test_enc_df], axis=1)

        x_train = self.train.drop('Attrition', axis=1)
        y_train = self.train['Attrition']

        x_test = self.test.drop('Attrition', axis=1)
        y_test = self.test['Attrition']
        return x_train, x_test, y_train, y_test

    def _handle_missing_values(self):
        """
        企业标准空值处理：
        - 数值特征：用中位数填充
        - 分类特征：用众数填充
        """
        # 训练集
        # print(" self.train.columns:", self.train.columns)

        for col in self.train.columns:
            if self.train[col].isnull().sum() == 0:
                continue

            # 防止数据泄露,测试集的数据填充均使用训练集的中位数或众数
            if self.train[col].dtype in [np.int64, np.float64]:
                # 数值特征 → 中位数
                fill_val = self.train[col].median()
                self.train[col].fillna(fill_val, inplace=True)
                if col in self.test.columns:
                    self.test[col].fillna(fill_val, inplace=True)
            else:
                # 分类特征 → 众数
                fill_val = self.train[col].mode()[0]
                self.train[col].fillna(fill_val, inplace=True)
                if col in self.test.columns:
                    self.test[col].fillna(fill_val, inplace=True)

    def _handle_duplicates(self):
        """删除重复行"""
        self.train.drop_duplicates(inplace=True)
        self.test.drop_duplicates(inplace=True)

    def _handle_outliers(self, n_sigma=3):
        """
        3σ原则异常值处理
        只处理数值型特征，用边界值替换异常值
        """
        numeric_cols = self.train.select_dtypes(include=[np.number]).columns
        # print("numeric_cols:", numeric_cols)

        for col in numeric_cols:
            if col == "Attrition":  # 标签列不处理
                continue

            # 训练集计算上下界
            mean = self.train[col].mean()
            std = self.train[col].std()

            #  上限和下限
            up_limit = mean + n_sigma * std
            down_limit = mean - n_sigma * std

            # 异常值替换  clip(数据,下限,上限) 比下限小的拉回下限,比上限大的拉回上限 中间的不动
            self.train[col] = np.clip(self.train[col], down_limit, up_limit)
            if col in self.test.columns:
                self.test[col] = np.clip(self.test[col], down_limit, up_limit)


if __name__ == '__main__':
    handler = DataHandler()
    x_train, x_test, y_train, y_test = handler.get_data()
    train_clean = handler.train
    test_clean = handler.test

    print(list(train_clean.columns))
    print("总特征数量:", len(train_clean.columns))

    print("=" * 100)
    print(train_clean.head())

    print(handler.label_encoders)
    for col, le in handler.label_encoders.items():
        print(f"========== {col} ==========")
        print("类别：", le.classes_)
        print("类别数量：", len(le.classes_))
        print()

    print(x_train.head())
