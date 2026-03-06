import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Tuple ,Dict
from preprocess import StockDataPreprocessor


class ModelEvaluator:
    """模型评估器"""

    def __init__(self, model: nn.Module, preprocessor: StockDataPreprocessor):
        self.model = model
        self.preprocessor = preprocessor
        self.model.eval()

    def predict(self, X: np.ndarray, n_samples: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """
        预测
        Returns:
            pred_mean: 预测均值
            pred_std: 预测标准差
        """
        device = next(self.model.parameters()).device
        X_tensor = torch.FloatTensor(X).to(device)

        predictions = []
        with torch.no_grad():
            for _ in range(n_samples):
                pred = self.model(X_tensor, sample=True).cpu().numpy()
                predictions.append(pred)

        predictions = np.array(predictions)  # [n_samples, n_data, 1]
        pred_mean = np.mean(predictions, axis=0)
        pred_std = np.std(predictions, axis=0)

        return pred_mean.squeeze(), pred_std.squeeze()

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray,
                n_samples: int = 100) -> Dict:
        """评估模型性能"""
        # 预测
        y_pred, y_std = self.predict(X_test, n_samples)

        # 反标准化
        y_test_original = self.preprocessor.inverse_transform_target(y_test)
        y_pred_original = self.preprocessor.inverse_transform_target(y_pred)

        # 计算指标
        metrics = {
            'RMSE': np.sqrt(mean_squared_error(y_test_original, y_pred_original)),
            'MAE': mean_absolute_error(y_test_original, y_pred_original),
            'R2': r2_score(y_test_original, y_pred_original),
            'MAPE': np.mean(np.abs((y_test_original - y_pred_original) / (y_test_original + 1e-8))) * 100
        }

        # 计算不确定性指标
        if len(y_std.shape) > 0:  # 确保y_std是数组
            coverage_95 = np.mean(
                (y_test_original >= y_pred_original - 1.96 * y_std) &
                (y_test_original <= y_pred_original + 1.96 * y_std)
            )
        else:
            coverage_95 = 0.0

        metrics['Coverage_95%'] = coverage_95 * 100

        return metrics, y_test_original, y_pred_original, y_std

    def plot_results(self, y_true: np.ndarray, y_pred: np.ndarray,
                    y_std: np.ndarray, history: Dict = None):
        """绘制结果"""
        fig = plt.figure(figsize=(20, 12))

        # 1. 预测结果
        ax1 = plt.subplot(2, 3, 1)
        ax1.plot(y_true, 'b-', label='true value', alpha=0.7, linewidth=1.5)
        ax1.plot(y_pred, 'r-', label='predict value', alpha=0.9, linewidth=1.5)
        ax1.fill_between(
            range(len(y_pred)),
            y_pred - 1.96 * y_std,
            y_pred + 1.96 * y_std,
            color='red', alpha=0.2, label='95% believe '
        )
        ax1.set_xlabel('time step')
        ax1.set_ylabel('stock price')
        ax1.set_title('stock price predict result')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. 残差图
        ax2 = plt.subplot(2, 3, 2)
        residuals = (y_true - y_pred)*(y_true - y_pred)
        ax2.scatter(y_pred, residuals, alpha=0.5, s=10)
        ax2.axhline(y=0, color='r', linestyle='--', alpha=0.5)
        ax2.set_xlabel('predict value')
        ax2.set_ylabel('MSE')
        ax2.set_title('MSE')
        ax2.grid(True, alpha=0.3)

        # 3. 不确定性分布
        ax3 = plt.subplot(2, 3, 3)
        if len(y_std.shape) > 0:  # 确保y_std是数组
            ax3.hist(y_std, bins=30, edgecolor='black', alpha=0.7)
        ax3.set_xlabel('predict standard ')
        ax3.set_ylabel('frequency')
        ax3.set_title('unsure distribution')
        ax3.grid(True, alpha=0.3)

        if history is not None:
            # 4. 训练损失
            ax4 = plt.subplot(2, 3, 4)
            ax4.plot(history['train_loss'], 'b-', label='train loss')
            ax4.plot(history['val_loss'], 'r-', label='valid loss')
            ax4.set_xlabel('Epoch')
            ax4.set_ylabel('loss')
            ax4.set_title('train process')
            ax4.legend()
            ax4.grid(True, alpha=0.3)

            # 5. 损失分量
            ax5 = plt.subplot(2, 3, 5)
            epochs = range(len(history['train_nll']))
            ax5.plot(epochs, history['train_nll'], 'b-', label='-loglike')
            ax5.plot(epochs, history['train_kl'], 'r-', label='KL')
            ax5.set_xlabel('Epoch')
            ax5.set_ylabel('loss')
            ax5.set_title('loss')
            ax5.legend()
            ax5.grid(True, alpha=0.3)


        plt.tight_layout()
        plt.show()
