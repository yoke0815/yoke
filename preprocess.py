import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from typing import Tuple, List, Dict, Optional
import logging

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class StockDataPreprocessor:
    """股票数据预处理类 - 改进版"""

    def __init__(self, target_col: str = 'close', seq_len: int = 30):
        """
        初始化
        Args:
            target_col: 预测目标列
            seq_len: 时间序列长度
        """
        self.target_col = target_col
        self.seq_len = seq_len
        self.scaler = StandardScaler()
        self.feature_cols: Optional[List[str]] = None
        self.target_idx: Optional[int] = None

        # 特征工程配置
        self.ma_windows = [5, 10, 20]
        self.vol_col = 'vol'  # 成交量列名

    def load_and_prepare_data(self, csv_path: str,
                              features: List[str] = ['open', 'high', 'low', 'close', 'vol'],
                              train_ratio: float = 0.7,
                              val_ratio: float = 0.15,
                              verbose: bool = True) -> Dict:
        """
        加载和准备数据 - 改进版
        Args:
            csv_path: CSV文件路径
            features: 使用的特征列
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            verbose: 是否打印详细信息
        Returns:
            包含所有数据的字典
        """
        if verbose:
            logger.info("=" * 50)
            logger.info("开始数据预处理")

        # 1. 加载数据
        df = self._load_csv_data(csv_path, features, verbose)

        # 2. 特征工程
        df = self._create_features(df, verbose)

        # 3. 处理异常值
        df = self._handle_outliers(df, verbose)

        # 4. 数据标准化
        scaled_data = self._scale_data(df, verbose)

        # 5. 创建序列
        X, y = self._create_sequences(scaled_data, verbose)

        # 6. 划分数据集
        data_splits = self._train_val_test_split(X, y, train_ratio, val_ratio, verbose)

        if verbose:
            logger.info("数据预处理完成")
            logger.info("=" * 50)

        return data_splits

    def _load_csv_data(self, csv_path: str, features: List[str],
                       verbose: bool) -> pd.DataFrame:
        """加载CSV数据"""
        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            raise ValueError(f"无法读取CSV文件 {csv_path}: {e}")

        # 标准化列名（转为小写）
        df.columns = [col.lower() for col in df.columns]
        features = [f.lower() for f in features]

        # 检查并选择可用特征
        available_features = [f for f in features if f in df.columns]

        if not available_features:
            raise ValueError(f"没有可用的特征列。可用列: {df.columns.tolist()}")

        # 记录缺失特征
        missing_features = set(features) - set(available_features)
        if missing_features and verbose:
            logger.warning(f"缺失特征: {missing_features}")

        df = df[available_features]
        self.feature_cols = available_features.copy()

        # 处理缺失值
        initial_len = len(df)
        df = df.dropna()
        if len(df) < initial_len and verbose:
            logger.info(f"删除 {initial_len - len(df)} 个缺失值")

        # 识别成交量列
        if 'volume' in df.columns:
            self.vol_col = 'volume'
        elif 'vol' in df.columns:
            self.vol_col = 'vol'

        if verbose:
            logger.info(f"数据形状: {df.shape}")
            logger.info(f"使用特征: {self.feature_cols}")
            logger.info(f"数据范围: {df.index[0]} -> {df.index[-1]}")

        return df

    def _create_features(self, df: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
        """创建技术指标特征 - 优化版"""
        df_featured = df.copy()

        # 1. 只保留最重要的特征，避免过拟合
        if all(col in df.columns for col in ['open', 'high', 'low', 'close']):
            # 收益率（最重要）
            df_featured['returns_1'] = df['close'].pct_change(1)
            df_featured['returns_5'] = df['close'].pct_change(5)

            # 价格范围
            df_featured['range'] = (df['high'] - df['low']) / df['close']

            # 移动平均（只保留短期）
            ma5 = df['close'].rolling(window=5).mean()
            df_featured['ma_5'] = ma5
            df_featured['close_ma_5'] = df['close'] / (ma5 + 1e-8)

        # 成交量特征
        if self.vol_col in df.columns:
            df_featured['log_vol'] = np.log1p(df[self.vol_col])
            vol_ma5 = df[self.vol_col].rolling(5).mean()
            df_featured['vol_ratio'] = df[self.vol_col] / (vol_ma5 + 1e-8)

        # 删除NaN行
        df_featured = df_featured.dropna()

        # 更新特征列
        self.feature_cols = df_featured.columns.tolist()
        self.target_idx = self.feature_cols.index(self.target_col)

        return df_featured

    def _add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """添加技术指标"""
        df_tech = df.copy()

        if all(col in df.columns for col in ['high', 'low', 'close']):
            # RSI
            delta = df['close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / (loss + 1e-8)
            df_tech['rsi_14'] = 100 - (100 / (1 + rs))

            # MACD
            exp1 = df['close'].ewm(span=12, adjust=False).mean()
            exp2 = df['close'].ewm(span=26, adjust=False).mean()
            df_tech['macd'] = exp1 - exp2
            df_tech['macd_signal'] = df_tech['macd'].ewm(span=9, adjust=False).mean()

            # Bollinger Bands
            ma20 = df['close'].rolling(window=20).mean()
            std20 = df['close'].rolling(window=20).std()
            df_tech['bb_upper'] = (ma20 + 2 * std20) / (ma20 + 1e-8)
            df_tech['bb_lower'] = (ma20 - 2 * std20) / (ma20 + 1e-8)

        return df_tech

    def _handle_outliers(self, df: pd.DataFrame, verbose: bool) -> pd.DataFrame:
        """处理异常值 - 使用分位数截断"""
        df_clean = df.copy()

        # 对数值型列进行异常值处理
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            Q1 = df_clean[col].quantile(0.01)
            Q3 = df_clean[col].quantile(0.99)
            IQR = Q3 - Q1

            # 定义边界（使用更宽松的阈值）
            lower_bound = Q1 - 3 * IQR
            upper_bound = Q3 + 3 * IQR

            # 截断异常值
            df_clean[col] = df_clean[col].clip(lower_bound, upper_bound)

        if verbose:
            logger.info("异常值处理完成")

        return df_clean

    def _scale_data(self, df: pd.DataFrame, verbose: bool) -> np.ndarray:
        """数据标准化"""
        scaled_data = self.scaler.fit_transform(df)

        if verbose:
            logger.info(f"数据标准化完成，均值: {self.scaler.mean_[:3]}...")

        return scaled_data

    def _create_sequences(self, data: np.ndarray, verbose: bool) -> Tuple[np.ndarray, np.ndarray]:
        """创建时间序列数据 - 改进版"""
        X, y = [], []

        for i in range(self.seq_len, len(data)):
            X.append(data[i - self.seq_len:i])
            y.append(data[i, self.target_idx])

        X = np.array(X)
        y = np.array(y)

        if verbose:
            logger.info(f"序列创建完成: X.shape={X.shape}, y.shape={y.shape}")

        return X, y

    def _train_val_test_split(self, X: np.ndarray, y: np.ndarray,
                              train_ratio: float, val_ratio: float,
                              verbose: bool) -> Dict:
        """划分训练、验证、测试集 - 使用滚动窗口"""
        n_samples = len(X)

        train_size = int(n_samples * train_ratio)
        val_size = int(n_samples * val_ratio)

        # 时间顺序划分（保持时间连续性）
        train_idx = np.arange(0, train_size)
        val_idx = np.arange(train_size, train_size + val_size)
        test_idx = np.arange(train_size + val_size, n_samples)

        data_dict = {
            'X_train': X[train_idx], 'y_train': y[train_idx],
            'X_val': X[val_idx], 'y_val': y[val_idx],
            'X_test': X[test_idx], 'y_test': y[test_idx],
            'train_idx': train_idx, 'val_idx': val_idx, 'test_idx': test_idx
        }

        if verbose:
            logger.info(f"数据集划分:")
            logger.info(f"  训练集: {len(train_idx)} 样本 ({len(train_idx) / n_samples * 100:.1f}%)")
            logger.info(f"  验证集: {len(val_idx)} 样本 ({len(val_idx) / n_samples * 100:.1f}%)")
            logger.info(f"  测试集: {len(test_idx)} 样本 ({len(test_idx) / n_samples * 100:.1f}%)")

        return data_dict

    def inverse_transform_target(self, y_scaled: np.ndarray) -> np.ndarray:
        """将目标值反标准化"""
        if self.feature_cols is None or self.target_idx is None:
            raise ValueError("请先调用 load_and_prepare_data 进行拟合")

        dummy = np.zeros((len(y_scaled), len(self.feature_cols)))
        dummy[:, self.target_idx] = y_scaled
        y_original = self.scaler.inverse_transform(dummy)[:, self.target_idx]

        return y_original

    def get_feature_importance(self, X_test: np.ndarray, y_test: np.ndarray,
                               model) -> pd.Series:
        """
        计算特征重要性（基于模型预测）
        注意：这是近似方法
        """
        if self.feature_cols is None:
            raise ValueError("请先调用 load_and_prepare_data")

        import torch
        baseline_pred, _ = model.predict_with_uncertainty(
            torch.FloatTensor(X_test), n_samples=20
        )
        baseline_error = np.mean((baseline_pred.numpy().flatten() - y_test) ** 2)

        importance = []
        for i, col in enumerate(self.feature_cols):
            X_permuted = X_test.copy()
            # 打乱第i个特征
            np.random.shuffle(X_permuted[:, :, i])

            permuted_pred, _ = model.predict_with_uncertainty(
                torch.FloatTensor(X_permuted), n_samples=20
            )
            permuted_error = np.mean((permuted_pred.numpy().flatten() - y_test) ** 2)

            importance.append(permuted_error - baseline_error)

        return pd.Series(importance, index=self.feature_cols).sort_values(ascending=False)