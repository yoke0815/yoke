import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from typing import Tuple, Dict, Optional
import math


class BayesianLinear(nn.Module):
    """贝叶斯线性层 - 使用重参数化技巧"""

    def __init__(self, in_features: int, out_features: int,
                 prior_sigma1: float = 0.5, prior_sigma2: float = 2.0,
                 prior_pi: float = 0.7):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features

        # 权重参数 - 使用更好的初始化
        self.weight_mu = nn.Parameter(torch.Tensor(out_features, in_features))
        self.weight_rho = nn.Parameter(torch.Tensor(out_features, in_features))

        # 偏置参数
        self.bias_mu = nn.Parameter(torch.Tensor(out_features))
        self.bias_rho = nn.Parameter(torch.Tensor(out_features))

        # 初始化参数
        self._reset_parameters()

        # 先验参数（高斯混合先验）
        self.register_buffer('prior_sigma1', torch.tensor(prior_sigma1))
        self.register_buffer('prior_sigma2', torch.tensor(prior_sigma2))
        self.register_buffer('prior_pi', torch.tensor(prior_pi))

        # 缓存变量
        self._cached_weight = None
        self._cached_bias = None
        self._cached_weight_sigma = None
        self._cached_bias_sigma = None

    def _reset_parameters(self):
        """更好的参数初始化"""
        # 使用Xavier初始化权重均值
        nn.init.xavier_uniform_(self.weight_mu, gain=0.5)
        nn.init.uniform_(self.weight_rho, -5, -4)  # 初始标准差约0.01

        nn.init.zeros_(self.bias_mu)
        nn.init.uniform_(self.bias_rho, -5, -4)

    def _softplus(self, x: torch.Tensor) -> torch.Tensor:
        """数值稳定的softplus"""
        return F.softplus(x, beta=1, threshold=20)

    def forward(self, x: torch.Tensor, sample: bool = True) -> torch.Tensor:
        """
        前向传播
        Args:
            x: 输入张量
            sample: 是否采样（训练时True，预测时False）
        """
        device = x.device

        if self.training or sample:
            # 采样权重
            weight_sigma = self._softplus(self.weight_rho)
            weight_epsilon = torch.randn_like(self.weight_mu)
            weight = self.weight_mu + weight_sigma * weight_epsilon

            # 采样偏置
            bias_sigma = self._softplus(self.bias_rho)
            bias_epsilon = torch.randn_like(self.bias_mu)
            bias = self.bias_mu + bias_sigma * bias_epsilon

            # 缓存用于KL计算
            self._cached_weight = weight
            self._cached_bias = bias
            self._cached_weight_sigma = weight_sigma
            self._cached_bias_sigma = bias_sigma
        else:
            # 预测时使用均值
            weight = self.weight_mu
            bias = self.bias_mu

        return F.linear(x, weight, bias)

    def kl_divergence(self) -> torch.Tensor:
        """
        计算KL散度 D_KL(q(w) || p(w))
        使用蒙特卡洛估计
        """
        if not self.training or self._cached_weight is None:
            return torch.tensor(0.0, device=self.weight_mu.device)

        # 获取缓存的采样值
        weight = self._cached_weight
        bias = self._cached_bias
        weight_sigma = self._cached_weight_sigma
        bias_sigma = self._cached_bias_sigma

        # 变分后验对数概率 log q(w)
        log_q = self._log_gaussian(weight, self.weight_mu, weight_sigma).sum()
        log_q += self._log_gaussian(bias, self.bias_mu, bias_sigma).sum()

        # 先验对数概率 log p(w) - 使用高斯混合
        log_p = self._log_mixture_prior(weight).sum()
        log_p += self._log_mixture_prior(bias).sum()

        return log_q - log_p

    def _log_gaussian(self, x: torch.Tensor, mu: torch.Tensor,
                      sigma: torch.Tensor) -> torch.Tensor:
        """计算高斯分布的对数概率 - 数值稳定版本"""
        # 避免除以0或负值
        sigma = torch.clamp(sigma, min=1e-8)

        # 使用对数形式避免数值问题
        log_scale = torch.log(sigma)
        return -0.5 * torch.log(torch.tensor(2 * math.pi, device=x.device)) \
            - log_scale - 0.5 * ((x - mu) / sigma) ** 2

    def _log_mixture_prior(self, x: torch.Tensor) -> torch.Tensor:
        """高斯混合先验的对数概率"""
        # 计算两个高斯分量的对数概率
        log_p1 = -0.5 * torch.log(2 * math.pi * self.prior_sigma1 ** 2) \
                 - 0.5 * (x / self.prior_sigma1) ** 2
        log_p2 = -0.5 * torch.log(2 * math.pi * self.prior_sigma2 ** 2) \
                 - 0.5 * (x / self.prior_sigma2) ** 2

        # 使用logsumexp进行数值稳定的混合
        log_weights = torch.stack([
            torch.log(self.prior_pi) + log_p1,
            torch.log(1 - self.prior_pi) + log_p2
        ], dim=0)

        return torch.logsumexp(log_weights, dim=0)


class BayesianLSTM(nn.Module):
    """贝叶斯LSTM模型 - 改进版"""

    def __init__(self, input_size: int, hidden_size: int = 32,  # 减小hidden_size
                 num_layers: int = 1, dropout: float = 0.3,  # 增加dropout
                 n_bayesian_layers: int = 1, noise_tol: float = 0.15):  # 增加噪声容忍度
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.noise_tol = noise_tol
        self.num_layers = num_layers

        # 添加BatchNorm
        self.batch_norm = nn.BatchNorm1d(input_size)

        # LSTM层
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False
        )

        # Dropout层
        self.dropout = nn.Dropout(dropout)

        # 贝叶斯层 - 简化
        self.bayesian_layer = BayesianLinear(hidden_size, 1)

        # 初始化
        self._init_weights()

    def _init_weights(self):
        """更好的权重初始化"""
        for name, param in self.lstm.named_parameters():
            if 'weight' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)

    def _init_lstm(self):
        """初始化LSTM参数"""
        for name, param in self.lstm.named_parameters():
            if 'weight' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
                # 设置遗忘门偏置为1（LSTM的常见做法）
                n = param.size(0)
                param.data[n // 4:n // 2].fill_(1.0)

    def _build_bayesian_layers(self, hidden_size: int, n_layers: int):
        """构建贝叶斯层"""
        self.bayesian_layers = nn.ModuleList()
        in_features = hidden_size

        for i in range(n_layers):
            out_features = max(hidden_size // (2 ** (i + 1)), 1)
            if i == n_layers - 1:
                out_features = 1  # 输出层

            self.bayesian_layers.append(
                BayesianLinear(in_features, out_features)
            )
            in_features = out_features

    # 在 BayesianLSTM 类中添加这个方法
    @torch.no_grad()
    def predict_with_uncertainty(self, x: torch.Tensor,
                                 n_samples: int = 100) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        预测并估计不确定性

        Args:
            x: 输入数据
            n_samples: 采样次数

        Returns:
            pred_mean: 预测均值
            pred_std: 预测标准差
        """
        self.eval()

        predictions = []
        for _ in range(n_samples):
            pred = self(x, sample=True)
            predictions.append(pred)

        predictions = torch.stack(predictions)  # [n_samples, batch_size, 1]
        pred_mean = predictions.mean(dim=0)
        pred_std = predictions.std(dim=0)

        return pred_mean, pred_std

    def forward(self, x: torch.Tensor, sample: bool = True) -> torch.Tensor:
        """前向传播"""
        # BatchNorm
        # x shape: [batch, seq_len, features] -> reshape for BatchNorm
        batch_size, seq_len, n_features = x.shape
        x = x.reshape(-1, n_features)
        x = self.batch_norm(x)
        x = x.reshape(batch_size, seq_len, n_features)

        # LSTM
        lstm_out, _ = self.lstm(x)
        x = lstm_out[:, -1, :]  # 取最后一个时间步

        # Dropout
        x = self.dropout(x)

        # 贝叶斯层
        x = self.bayesian_layer(x, sample=sample)

        return x

    def kl_divergence(self) -> torch.Tensor:
        """计算KL散度"""
        return self.bayesian_layer.kl_divergence()

    def elbo_loss(self, x: torch.Tensor, y: torch.Tensor,
                  n_samples: int = 5, kl_weight: float = 1.0,
                  reduce: bool = True) -> Tuple[torch.Tensor, Dict]:
        """
        计算ELBO损失 - 改进版

        ELBO = E_q[log p(y|w,x)] - β * KL(q(w)||p(w))

        Args:
            x: 输入数据
            y: 目标数据
            n_samples: 采样次数
            kl_weight: KL散度权重（β）
            reduce: 是否返回均值
        Returns:
            loss: 总损失
            loss_dict: 损失分量字典
        """
        batch_size = x.size(0)

        # 初始化累计值
        total_ll = 0.0
        total_kl = 0.0

        for _ in range(n_samples):
            # 前向传播（采样）
            pred = self(x, sample=True)

            # 计算对数似然 - 使用正态分布
            # 添加小常数避免数值问题
            noise_scale = torch.tensor(self.noise_tol, device=x.device)
            log_likelihood = Normal(pred, noise_scale).log_prob(y).sum()
            total_ll += log_likelihood

            # 计算KL散度
            kl = self.kl_divergence()
            total_kl += kl

        # 计算平均值
        avg_ll = total_ll / n_samples
        avg_kl = total_kl / n_samples

        # 归一化（按batch大小）
        if reduce:
            avg_ll = avg_ll / batch_size
            avg_kl = avg_kl / batch_size

        # ELBO损失 = -平均对数似然 + β * 平均KL散度
        nll = -avg_ll
        kl_term = kl_weight * avg_kl
        total_loss = nll + kl_term

        loss_dict = {
            'total_loss': total_loss.item() if reduce else total_loss,
            'nll': nll.item() if reduce else nll,
            'kl_loss': kl_term.item() if reduce else kl_term,
            'log_likelihood': avg_ll.item() if reduce else avg_ll,
            'kl_divergence': avg_kl.item() if reduce else avg_kl,
            'kl_weight': kl_weight
        }

        return total_loss, loss_dict

    @torch.no_grad()
    def predict_with_uncertainty(self, x: torch.Tensor,
                                 n_samples: int = 100) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        预测并估计不确定性

        Args:
            x: 输入数据
            n_samples: 采样次数

        Returns:
            pred_mean: 预测均值
            pred_std: 预测标准差
        """
        self.eval()

        predictions = []
        for _ in range(n_samples):
            pred = self(x, sample=True)
            predictions.append(pred)

        predictions = torch.stack(predictions)  # [n_samples, batch_size, 1]
        pred_mean = predictions.mean(dim=0)
        pred_std = predictions.std(dim=0)

        return pred_mean, pred_std