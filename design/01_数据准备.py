"""
时序模型数据准备与预处理完整示例

包含：
1. 数据加载与验证
2. 缺失值与异常值处理
3. 特征工程
4. 归一化/标准化
5. 序列化处理
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt
from typing import Tuple, List
import warnings
warnings.filterwarnings('ignore')


class TimeSeriesDataPreparer:
    """时序数据准备器"""

    def __init__(self, data: pd.DataFrame, target_col: str,
                 date_col: str = None, freq: str = 'D'):
        """
        初始化数据准备器

        Args:
            data: DataFrame格式的原始数据
            target_col: 目标列名
            date_col: 日期列名 (可选)
            freq: 时间频率 ('D': 日, 'H': 小时, 'T': 分钟等)
        """
        self.data = data.copy()
        self.target_col = target_col
        self.date_col = date_col
        self.freq = freq
        self.scaler = None
        self.inverse_scaler = None

    def validate_data(self) -> dict:
        """数据质量验证"""
        report = {
            '数据形状': self.data.shape,
            '缺失率': f"{(self.data.isnull().sum().sum() / self.data.size * 100):.2f}%",
            '重复行数': self.data.duplicated().sum(),
            '数值范围': f"[{self.data[self.target_col].min():.4f}, {self.data[self.target_col].max():.4f}]",
        }
        return report

    def handle_missing_values(self, method: str = 'linear') -> None:
        """
        处理缺失值

        Args:
            method: 'linear' (线性插值), 'forward' (前向填充), 'bfill' (后向填充),
                   'mean' (均值填充), 'median' (中位数填充)
        """
        print(f"[处理缺失值] 使用方法: {method}")

        if method == 'linear':
            self.data = self.data.interpolate(method='linear', limit_direction='both')
        elif method == 'forward':
            self.data = self.data.fillna(method='ffill').fillna(method='bfill')
        elif method == 'bfill':
            self.data = self.data.fillna(method='bfill').fillna(method='ffill')
        elif method == 'mean':
            self.data = self.data.fillna(self.data.mean())
        elif method == 'median':
            self.data = self.data.fillna(self.data.median())

        print(f"✓ 缺失值处理完成，剩余缺失: {self.data.isnull().sum().sum()}")

    def detect_outliers(self, column: str = None, method: str = 'iqr',
                       threshold: float = 1.5) -> pd.DataFrame:
        """
        异常值检测

        Args:
            column: 检测的列（默认为target_col）
            method: 'iqr' (四分位数), '3sigma' (3西格玛), 'isolation' (隔离森林)
            threshold: 异常值阈值

        Returns:
            异常值标记的DataFrame
        """
        if column is None:
            column = self.target_col

        print(f"[检测异常值] 方法: {method}, 列: {column}")

        if method == 'iqr':
            Q1 = self.data[column].quantile(0.25)
            Q3 = self.data[column].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - threshold * IQR
            upper = Q3 + threshold * IQR
            outliers = (self.data[column] < lower) | (self.data[column] > upper)

        elif method == '3sigma':
            mean = self.data[column].mean()
            std = self.data[column].std()
            outliers = np.abs(self.data[column] - mean) > threshold * std

        elif method == 'isolation':
            iso_forest = IsolationForest(contamination=0.05, random_state=42)
            outliers = iso_forest.fit_predict(self.data[[column]]) == -1

        outlier_df = self.data[outliers].copy()
        print(f"✓ 检测到{outliers.sum()}个异常值 ({outliers.sum() / len(self.data) * 100:.2f}%)")

        return outlier_df

    def handle_outliers(self, column: str = None, method: str = 'clip',
                       threshold: float = 3.0) -> None:
        """
        异常值处理

        Args:
            method: 'clip' (裁剪), 'median' (中位数替换), 'drop' (删除)
        """
        if column is None:
            column = self.target_col

        print(f"[处理异常值] 方法: {method}")

        if method == 'clip':
            mean = self.data[column].mean()
            std = self.data[column].std()
            lower = mean - threshold * std
            upper = mean + threshold * std
            self.data[column] = self.data[column].clip(lower, upper)

        elif method == 'median':
            # 使用IQR检测，用中位数替换
            Q1 = self.data[column].quantile(0.25)
            Q3 = self.data[column].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            median = self.data[column].median()
            outliers_mask = (self.data[column] < lower) | (self.data[column] > upper)
            self.data.loc[outliers_mask, column] = median

        elif method == 'drop':
            Q1 = self.data[column].quantile(0.25)
            Q3 = self.data[column].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            self.data = self.data[(self.data[column] >= lower) &
                                  (self.data[column] <= upper)]

        print(f"✓ 异常值处理完成，数据形状: {self.data.shape}")

    def add_time_features(self, date_col: str = None) -> None:
        """添加时间特征"""
        if date_col is None:
            date_col = self.date_col

        if date_col is None:
            print("⚠ 未指定日期列，跳过时间特征")
            return

        print("[添加时间特征]")

        self.data[date_col] = pd.to_datetime(self.data[date_col])

        # 基础时间特征
        self.data['year'] = self.data[date_col].dt.year
        self.data['month'] = self.data[date_col].dt.month
        self.data['dayofweek'] = self.data[date_col].dt.dayofweek
        self.data['dayofyear'] = self.data[date_col].dt.dayofyear
        self.data['quarter'] = self.data[date_col].dt.quarter
        self.data['is_weekend'] = self.data['dayofweek'].isin([5, 6]).astype(int)

        # 如果是小时数据，添加小时
        if self.data[date_col].dtype == 'datetime64[ns]' and \
           self.data[date_col].dt.hour.max() > 0:
            self.data['hour'] = self.data[date_col].dt.hour

        # 周期编码（使用sin/cos避免循环间断）
        self.data['month_sin'] = np.sin(2 * np.pi * self.data['month'] / 12)
        self.data['month_cos'] = np.cos(2 * np.pi * self.data['month'] / 12)
        self.data['dayofweek_sin'] = np.sin(2 * np.pi * self.data['dayofweek'] / 7)
        self.data['dayofweek_cos'] = np.cos(2 * np.pi * self.data['dayofweek'] / 7)

        print(f"✓ 添加了{len([col for col in self.data.columns if col.endswith('_sin') or col.endswith('_cos') or col in ['year', 'month', 'dayofweek', 'dayofyear', 'quarter', 'is_weekend', 'hour']))}个时间特征")

    def add_statistical_features(self, window_sizes: List[int] = [7, 14, 30]) -> None:
        """添加统计特征"""
        print(f"[添加统计特征] 窗口大小: {window_sizes}")

        for w in window_sizes:
            self.data[f'rolling_mean_{w}'] = self.data[self.target_col].rolling(window=w, min_periods=1).mean()
            self.data[f'rolling_std_{w}'] = self.data[self.target_col].rolling(window=w, min_periods=1).std()
            self.data[f'rolling_min_{w}'] = self.data[self.target_col].rolling(window=w, min_periods=1).min()
            self.data[f'rolling_max_{w}'] = self.data[self.target_col].rolling(window=w, min_periods=1).max()

        print(f"✓ 添加了{len(window_sizes) * 4}个统计特征")

    def normalize(self, columns: List[str] = None, method: str = 'minmax') -> dict:
        """
        归一化/标准化

        Args:
            columns: 要归一化的列
            method: 'minmax', 'zscore', 'robust', 'log'

        Returns:
            归一化参数 (用于反归一化)
        """
        if columns is None:
            columns = [self.target_col]

        print(f"[归一化] 方法: {method}, 列数: {len(columns)}")

        if method == 'minmax':
            self.scaler = MinMaxScaler()
        elif method == 'zscore':
            self.scaler = StandardScaler()
        elif method == 'robust':
            self.scaler = RobustScaler()
        else:
            raise ValueError(f"未知的方法: {method}")

        # 保存原始值用于反归一化
        self.inverse_scaler = self.scaler.fit(self.data[columns])
        self.data[columns] = self.scaler.transform(self.data[columns])

        print(f"✓ 归一化完成")

        return {
            'method': method,
            'columns': columns,
            'scaler': self.scaler
        }

    def create_sequences(self, lookback: int = 96,
                        lookforward: int = 24,
                        feature_cols: List[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        创建时序序列

        Args:
            lookback: 输入序列长度
            lookforward: 输出序列长度
            feature_cols: 使用的特征列

        Returns:
            (X, y) - 输入和输出序列
        """
        if feature_cols is None:
            feature_cols = [self.target_col]

        print(f"[创建序列] lookback={lookback}, lookforward={lookforward}")

        data = self.data[feature_cols].values
        X, y = [], []

        for i in range(len(data) - lookback - lookforward + 1):
            X.append(data[i:i+lookback])
            y.append(data[i+lookback:i+lookback+lookforward, 0])  # 仅预测target

        X = np.array(X)
        y = np.array(y)

        print(f"✓ 创建完成 | X: {X.shape}, y: {y.shape}")

        return X, y

    def train_test_split(self, X: np.ndarray, y: np.ndarray,
                        train_ratio: float = 0.7,
                        val_ratio: float = 0.15) -> dict:
        """
        时间序列划分

        Args:
            X, y: 输入输出数据
            train_ratio: 训练集比例
            val_ratio: 验证集比例

        Returns:
            划分结果字典
        """
        n = len(X)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))

        X_train = X[:train_end]
        y_train = y[:train_end]

        X_val = X[train_end:val_end]
        y_val = y[train_end:val_end]

        X_test = X[val_end:]
        y_test = y[val_end:]

        print(f"[数据划分]")
        print(f"  训练集: {X_train.shape[0]} ({train_ratio*100:.0f}%)")
        print(f"  验证集: {X_val.shape[0]} ({val_ratio*100:.0f}%)")
        print(f"  测试集: {X_test.shape[0]} ({(1-train_ratio-val_ratio)*100:.0f}%)")

        return {
            'X_train': X_train, 'y_train': y_train,
            'X_val': X_val, 'y_val': y_val,
            'X_test': X_test, 'y_test': y_test
        }


# ============= 使用示例 =============
if __name__ == "__main__":
    # 1. 生成示例数据
    print("=" * 60)
    print("示例：生成模拟时序数据")
    print("=" * 60)

    dates = pd.date_range('2023-01-01', periods=1000, freq='D')
    # 生成包含趋势和季节性的时序数据
    trend = np.linspace(100, 150, 1000)
    seasonal = 20 * np.sin(np.arange(1000) * 2 * np.pi / 365)
    noise = np.random.normal(0, 5, 1000)
    values = trend + seasonal + noise

    # 添加缺失值和异常值
    values_with_missing = values.copy()
    missing_idx = np.random.choice(1000, 30, replace=False)
    values_with_missing[missing_idx] = np.nan

    outlier_idx = np.random.choice(1000, 5, replace=False)
    values_with_missing[outlier_idx] = values_with_missing[outlier_idx] + np.random.uniform(50, 100, 5)

    df = pd.DataFrame({
        'date': dates,
        'value': values_with_missing,
        'temperature': np.random.uniform(15, 35, 1000)
    })

    print(f"\n原始数据形状: {df.shape}")
    print(df.head())

    # 2. 初始化数据准备器
    print("\n" + "=" * 60)
    print("步骤1：数据验证")
    print("=" * 60)

    preparer = TimeSeriesDataPreparer(df, target_col='value', date_col='date')
    validation_report = preparer.validate_data()
    for k, v in validation_report.items():
        print(f"  {k}: {v}")

    # 3. 处理缺失值
    print("\n" + "=" * 60)
    print("步骤2：处理缺失值")
    print("=" * 60)
    preparer.handle_missing_values(method='linear')

    # 4. 检测和处理异常值
    print("\n" + "=" * 60)
    print("步骤3：处理异常值")
    print("=" * 60)
    outlier_df = preparer.detect_outliers(method='iqr')
    print(f"异常值样本:\n{outlier_df.head()}")
    preparer.handle_outliers(method='clip')

    # 5. 添加特征
    print("\n" + "=" * 60)
    print("步骤4：特征工程")
    print("=" * 60)
    preparer.add_time_features()
    preparer.add_statistical_features(window_sizes=[7, 14, 30])

    print(f"\n特征数量: {preparer.data.shape[1]}")
    print(f"特征列表:\n{list(preparer.data.columns)}")

    # 6. 归一化
    print("\n" + "=" * 60)
    print("步骤5：归一化")
    print("=" * 60)
    norm_params = preparer.normalize(
        columns=['value', 'temperature'],
        method='minmax'
    )

    # 7. 创建序列
    print("\n" + "=" * 60)
    print("步骤6：创建时序序列")
    print("=" * 60)
    feature_cols = ['value', 'temperature', 'month_sin', 'month_cos',
                   'dayofweek_sin', 'dayofweek_cos', 'rolling_mean_7']
    X, y = preparer.create_sequences(
        lookback=96,
        lookforward=24,
        feature_cols=feature_cols
    )

    # 8. 划分数据集
    print("\n" + "=" * 60)
    print("步骤7：训练集/验证集/测试集划分")
    print("=" * 60)
    data_split = preparer.train_test_split(X, y, train_ratio=0.7, val_ratio=0.15)

    # 9. 显示准备完成的数据
    print("\n" + "=" * 60)
    print("数据准备完成!")
    print("=" * 60)
    print(f"训练集: X={data_split['X_train'].shape}, y={data_split['y_train'].shape}")
    print(f"验证集: X={data_split['X_val'].shape}, y={data_split['y_val'].shape}")
    print(f"测试集: X={data_split['X_test'].shape}, y={data_split['y_test'].shape}")
