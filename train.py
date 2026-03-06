import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from typing import Tuple, Dict, Optional, Callable, Any
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class BayesianTrainer:
    """贝叶斯模型训练器 - 改进版"""

    def __init__(self, model: nn.Module, device: str = 'auto',
                 model_save_path: str = 'best_model.pth'):
        """
        初始化训练器
        Args:
            model: 要训练的模型
            device: 计算设备 ('auto', 'cuda', 'cpu')
            model_save_path: 模型保存路径
        """
        self.model = model
        self.device = self._get_device(device)
        self.model.to(self.device)
        self.model_save_path = Path(model_save_path)

        # 训练状态
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.best_epoch = 0
        self.patience_counter = 0

    def _get_device(self, device: str) -> torch.device:
        """获取计算设备"""
        if device == 'auto':
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        return torch.device(device)

    def _create_dataloaders(self, X_train: np.ndarray, y_train: np.ndarray,
                            X_val: np.ndarray, y_val: np.ndarray,
                            batch_size: int) -> Tuple[DataLoader, DataLoader]:
        """创建数据加载器"""
        # 转换为张量
        X_train_tensor = torch.FloatTensor(X_train).to(self.device)
        y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1).to(self.device)
        X_val_tensor = torch.FloatTensor(X_val).to(self.device)
        y_val_tensor = torch.FloatTensor(y_val).unsqueeze(1).to(self.device)

        # 创建数据集
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        val_dataset = TensorDataset(X_val_tensor, y_val_tensor)

        # 创建数据加载器
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
            pin_memory=False  # 数据已经在GPU上
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False
        )

        return train_loader, val_loader

    def _get_kl_weight(self, epoch: int, total_epochs: int,
                       annealing_epochs: int, method: str = 'linear') -> float:
        """
        计算KL退火权重
        Args:
            epoch: 当前epoch
            total_epochs: 总epoch数
            annealing_epochs: 退火epoch数
            method: 退火方法 ('linear', 'cyclical', 'monotonic')
        """
        if epoch >= annealing_epochs:
            return 1.0

        progress = epoch / max(1, annealing_epochs)

        if method == 'linear':
            return progress
        elif method == 'cyclical':
            # 循环退火
            cycle = np.sin(np.pi * progress)
            return cycle
        elif method == 'monotonic':
            # 单调递增（sigmoid）
            return 1 / (1 + np.exp(-10 * (progress - 0.5)))
        else:
            return min(1.0, progress)

    def train(self,
              train_data: Tuple[np.ndarray, np.ndarray],
              val_data: Tuple[np.ndarray, np.ndarray],
              epochs: int = 50,
              batch_size: int = 32,
              lr: float = 0.001,
              n_samples: int = 5,
              kl_annealing_epochs: int = 10,
              kl_annealing_method: str = 'linear',
              early_stopping_patience: int = 15,
              gradient_clip: float = 5.0,
              use_lr_scheduler: bool = True,
              lr_scheduler_patience: int = 5,
              lr_scheduler_factor: float = 0.5,
              verbose: bool = True) -> Dict:
        """
        训练模型 - 改进版

        Args:
            train_data: (X_train, y_train)
            val_data: (X_val, y_val)
            epochs: 训练轮数
            batch_size: 批量大小
            lr: 学习率
            n_samples: 每次前向的采样次数
            kl_annealing_epochs: KL退火轮数
            kl_annealing_method: 退火方法
            early_stopping_patience: 早停耐心值
            gradient_clip: 梯度裁剪阈值
            use_lr_scheduler: 是否使用学习率调度器
            lr_scheduler_patience: 学习率调度器耐心值
            lr_scheduler_factor: 学习率衰减因子
            verbose: 是否打印详细信息

        Returns:
            训练历史记录
        """
        X_train, y_train = train_data
        X_val, y_val = val_data

        # 创建数据加载器
        train_loader, val_loader = self._create_dataloaders(
            X_train, y_train, X_val, y_val, batch_size
        )

        # 优化器
        optimizer = optim.Adam(self.model.parameters(), lr=lr)

        # 学习率调度器（移除verbose参数）
        scheduler = None
        if use_lr_scheduler:
            try:
                # 尝试创建ReduceLROnPlateau（不带verbose参数）
                scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, mode='min', factor=lr_scheduler_factor,
                    patience=lr_scheduler_patience, min_lr=1e-6
                )
            except:
                # 如果失败，使用StepLR作为备选
                scheduler = optim.lr_scheduler.StepLR(
                    optimizer, step_size=30, gamma=0.5
                )
                if verbose:
                    logger.info("使用StepLR作为学习率调度器")

        # 训练历史
        history = {
            'train_loss': [], 'val_loss': [],
            'train_nll': [], 'val_nll': [],
            'train_kl': [], 'val_kl': [],
            'kl_weight': [], 'lr': [],
            'epoch': []
        }

        if verbose:
            logger.info(f"开始训练，使用设备: {self.device}")
            logger.info(f"训练样本: {len(X_train)}，验证样本: {len(X_val)}")
            logger.info(f"批量大小: {batch_size}，初始学习率: {lr}")
            logger.info("=" * 50)

        for epoch in range(epochs):
            self.current_epoch = epoch

            # 计算KL权重
            kl_weight = self._get_kl_weight(
                epoch, epochs, kl_annealing_epochs, kl_annealing_method
            )

            # 训练阶段
            train_metrics = self._train_epoch(
                train_loader, optimizer, kl_weight, n_samples, gradient_clip
            )

            # 验证阶段
            val_metrics = self._validate_epoch(val_loader, kl_weight, n_samples)

            # 更新学习率
            current_lr = optimizer.param_groups[0]['lr']
            if scheduler is not None:
                if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(val_metrics['loss'])
                else:
                    scheduler.step()
                current_lr = optimizer.param_groups[0]['lr']

            # 记录历史
            history['epoch'].append(epoch)
            history['train_loss'].append(train_metrics['loss'])
            history['train_nll'].append(train_metrics['nll'])
            history['train_kl'].append(train_metrics['kl'])
            history['val_loss'].append(val_metrics['loss'])
            history['val_nll'].append(val_metrics['nll'])
            history['val_kl'].append(val_metrics['kl'])
            history['kl_weight'].append(kl_weight)
            history['lr'].append(current_lr)

            # 早停检查
            should_stop = self._early_stopping_check(
                val_metrics['loss'], epoch, early_stopping_patience, verbose
            )

            # 打印进度
            if verbose and (epoch % 10 == 0 or epoch == epochs - 1 or should_stop):
                logger.info(
                    f"Epoch {epoch + 1:3d}/{epochs} | "
                    f"KL: {kl_weight:.3f} | "
                    f"Train Loss: {train_metrics['loss']:.4f} | "
                    f"Val Loss: {val_metrics['loss']:.4f} | "
                    f"LR: {current_lr:.2e}"
                )

            if should_stop:
                if verbose:
                    logger.info(
                        f"早停于 epoch {epoch + 1}，最佳验证损失: {self.best_val_loss:.4f} (epoch {self.best_epoch + 1})")
                break

        # 加载最佳模型
        self._load_best_model()

        if verbose:
            logger.info("=" * 50)
            logger.info(f"训练完成，最佳验证损失: {self.best_val_loss:.4f}")

        return history

    def _train_epoch(self, train_loader: DataLoader, optimizer: optim.Optimizer,
                     kl_weight: float, n_samples: int, gradient_clip: float) -> Dict:
        """训练一个epoch"""
        self.model.train()

        epoch_loss = 0.0
        epoch_nll = 0.0
        epoch_kl = 0.0
        n_batches = 0

        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()

            # 前向传播并计算损失
            loss, loss_dict = self.model.elbo_loss(
                batch_x, batch_y, n_samples=n_samples, kl_weight=kl_weight
            )

            # 反向传播
            loss.backward()

            # 梯度裁剪
            if gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), gradient_clip)

            optimizer.step()

            # 累计统计
            epoch_loss += loss.item()
            epoch_nll += loss_dict['nll']
            epoch_kl += loss_dict['kl_loss']
            n_batches += 1

        return {
            'loss': epoch_loss / n_batches,
            'nll': epoch_nll / n_batches,
            'kl': epoch_kl / n_batches
        }

    @torch.no_grad()
    def _validate_epoch(self, val_loader: DataLoader, kl_weight: float,
                        n_samples: int) -> Dict:
        """验证一个epoch"""
        self.model.eval()

        total_loss = 0.0
        total_nll = 0.0
        total_kl = 0.0
        n_batches = 0

        for batch_x, batch_y in val_loader:
            loss, loss_dict = self.model.elbo_loss(
                batch_x, batch_y, n_samples=n_samples, kl_weight=kl_weight
            )

            total_loss += loss.item()
            total_nll += loss_dict['nll']
            total_kl += loss_dict['kl_loss']
            n_batches += 1

        return {
            'loss': total_loss / n_batches,
            'nll': total_nll / n_batches,
            'kl': total_kl / n_batches
        }

    def _early_stopping_check(self, val_loss: float, epoch: int,
                              patience: int, verbose: bool) -> bool:
        """早停检查"""
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            self.best_epoch = epoch
            self.patience_counter = 0
            self._save_checkpoint(epoch, val_loss, verbose)
            return False
        else:
            self.patience_counter += 1
            return self.patience_counter >= patience

    def _save_checkpoint(self, epoch: int, val_loss: float, verbose: bool):
        """保存检查点 - 修复版本"""
        # 安全地获取模型配置
        model_config = {}

        # 尝试获取模型的各种属性
        if hasattr(self.model, 'input_size'):
            model_config['input_size'] = self.model.input_size
        if hasattr(self.model, 'hidden_size'):
            model_config['hidden_size'] = self.model.hidden_size
        if hasattr(self.model, 'num_layers'):
            model_config['num_layers'] = self.model.num_layers
        if hasattr(self.model, 'n_bayesian_layers'):
            model_config['n_bayesian_layers'] = self.model.n_bayesian_layers
        elif hasattr(self.model, 'bayesian_layers'):
            # 如果没有n_bayesian_layers属性，从bayesian_layers长度推断
            model_config['n_bayesian_layers'] = len(self.model.bayesian_layers)

        # 添加模型类名
        model_config['model_class'] = self.model.__class__.__name__

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'best_val_loss': val_loss,
            'model_config': model_config
        }

        torch.save(checkpoint, self.model_save_path)
        if verbose:
            logger.info(f"  模型已保存 (epoch {epoch + 1}, val_loss: {val_loss:.4f})")

    def _load_best_model(self):
        """加载最佳模型"""
        if self.model_save_path.exists():
            checkpoint = torch.load(self.model_save_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            epoch = checkpoint.get('epoch', 0)
            logger.info(f"已加载最佳模型 (epoch {epoch + 1})")

    @torch.no_grad()
    def test(self, X_test: np.ndarray, y_test: np.ndarray,
             n_samples: int = 50) -> Dict:
        """
        测试模型
        Returns:
            测试指标字典
        """
        self.model.eval()

        X_test_tensor = torch.FloatTensor(X_test).to(self.device)
        y_test_tensor = torch.FloatTensor(y_test).unsqueeze(1).to(self.device)

        # 计算损失
        _, loss_dict = self.model.elbo_loss(
            X_test_tensor, y_test_tensor, n_samples=n_samples, kl_weight=1.0
        )

        # 预测不确定性
        if hasattr(self.model, 'predict_with_uncertainty'):
            pred_mean, pred_std = self.model.predict_with_uncertainty(
                X_test_tensor, n_samples=n_samples
            )
        else:
            # 如果没有这个方法，手动实现
            predictions = []
            for _ in range(n_samples):
                pred = self.model(X_test_tensor, sample=True)
                predictions.append(pred)
            predictions = torch.stack(predictions)
            pred_mean = predictions.mean(dim=0)
            pred_std = predictions.std(dim=0)

        # 计算预测指标
        pred_mean_np = pred_mean.cpu().numpy().flatten()
        pred_std_np = pred_std.cpu().numpy().flatten()
        y_test_np = y_test.flatten()

        # 计算RMSE
        rmse = np.sqrt(np.mean((pred_mean_np - y_test_np) ** 2))

        # 计算MAE
        mae = np.mean(np.abs(pred_mean_np - y_test_np))

        # 计算R²
        ss_res = np.sum((y_test_np - pred_mean_np) ** 2)
        ss_tot = np.sum((y_test_np - np.mean(y_test_np)) ** 2)
        r2 = 1 - (ss_res / (ss_tot + 1e-8))

        # 计算95%置信区间覆盖率
        lower = pred_mean_np - 1.96 * pred_std_np
        upper = pred_mean_np + 1.96 * pred_std_np
        coverage = np.mean((y_test_np >= lower) & (y_test_np <= upper))

        # 计算MAPE
        mape = np.mean(np.abs((y_test_np - pred_mean_np) / (np.abs(y_test_np) + 1e-8))) * 100

        metrics = {
            'test_loss': loss_dict['total_loss'],
            'test_nll': loss_dict['nll'],
            'test_kl': loss_dict['kl_loss'],
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'mape': mape,
            'coverage_95': coverage,
            'avg_uncertainty': np.mean(pred_std_np)
        }

        return metrics