"""
抗滞后损失函数实现
Anti-Lag Loss for Time Series Forecasting
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Optional


class AntiLagLoss(nn.Module):
    """
    抗滞后损失函数

    组合多个损失项来解决预测滞后问题：
    1. MSE损失：基础准确性
    2. 趋势损失：方向和变化幅度一致性
    3. 时间对齐损失：惩罚时间偏移
    4. 平滑惩罚：防止过度平滑
    """

    def __init__(
        self,
        mse_weight: float = 1.0,
        trend_weight: float = 2.0,
        timing_weight: float = 1.5,
        smooth_penalty: float = 0.3,
        max_shift: int = 3,
    ):
        """
        参数:
            mse_weight: MSE损失权重
            trend_weight: 趋势一致性损失权重（建议>1，这是核心）
            timing_weight: 时间对齐损失权重
            smooth_penalty: 过度平滑惩罚权重
            max_shift: 允许的最大时间偏移（用于DTW）
        """
        super().__init__()
        self.mse_weight = mse_weight
        self.trend_weight = trend_weight
        self.timing_weight = timing_weight
        self.smooth_penalty = smooth_penalty
        self.max_shift = max_shift

    def forward(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor
    ) -> tuple[torch.Tensor, Dict[str, float]]:
        """
        前向传播

        参数:
            y_pred: 预测值 (batch_size, horizon) 或 (batch_size, n_channels, horizon)
            y_true: 真实值，形状同y_pred

        返回:
            total_loss: 总损失
            loss_dict: 各项损失的详细信息
        """
        # 处理多通道情况，只对目标通道计算损失
        if y_pred.dim() == 3:
            # (batch, n_channels, horizon) -> (batch, horizon)
            # 假设目标在第0个通道
            y_pred = y_pred[:, 0, :]
            y_true = y_true[:, 0, :]

        # 1. 标准MSE损失
        mse_loss = F.mse_loss(y_pred, y_true)

        # 2. 趋势一致性损失（核心创新）
        trend_loss, magnitude_loss = self._compute_trend_loss(y_pred, y_true)
        trend_total = trend_loss + 0.5 * magnitude_loss

        # 3. 时间对齐损失（Soft-DTW近似）
        timing_loss = self._compute_timing_loss(y_pred, y_true)

        # 4. 过度平滑惩罚
        smooth_loss = self._compute_smooth_penalty(y_pred, y_true)

        # 总损失
        total_loss = (
            self.mse_weight * mse_loss +
            self.trend_weight * trend_total +
            self.timing_weight * timing_loss +
            self.smooth_penalty * smooth_loss
        )

        # 记录各项损失（用于监控和调试）
        loss_dict = {
            'total': total_loss.item(),
            'mse': mse_loss.item(),
            'trend': trend_total.item(),
            'trend_direction': trend_loss.item(),
            'trend_magnitude': magnitude_loss.item(),
            'timing': timing_loss.item(),
            'smooth': smooth_loss.item(),
        }

        return total_loss, loss_dict

    def _compute_trend_loss(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        计算趋势一致性损失

        包含两部分：
        1. 方向一致性：预测和真实的变化方向应该一致
        2. 变化幅度：变化的大小也应该接近
        """
        # 计算一阶差分（变化量）
        pred_diff = y_pred[:, 1:] - y_pred[:, :-1]
        true_diff = y_true[:, 1:] - y_true[:, :-1]

        # 1. 方向一致性损失
        # sign(pred) * sign(true) = 1 (同号), -1 (异号), 0 (有零)
        direction_agreement = torch.sign(pred_diff) * torch.sign(true_diff)

        # 将方向不一致的情况惩罚（-1和0都应该被惩罚）
        # relu(-x) 会将负值转为正值，正值转为0
        direction_loss = torch.mean(F.relu(1.0 - direction_agreement))

        # 2. 变化幅度损失
        magnitude_loss = F.mse_loss(pred_diff, true_diff)

        return direction_loss, magnitude_loss

    def _compute_timing_loss(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor
    ) -> torch.Tensor:
        """
        计算时间对齐损失（Soft-DTW的简化版本）

        思想：如果预测曲线相对真实曲线有时间偏移，
        通过滑动窗口找到最小MSE，并惩罚这种偏移
        """
        batch_size, horizon = y_pred.shape
        shift_range = min(self.max_shift, horizon // 4)

        if shift_range == 0:
            return torch.tensor(0.0, device=y_pred.device)

        # 基准：无偏移的MSE
        base_mse = F.mse_loss(y_pred, y_true, reduction='none').mean(dim=1)

        # 计算各种偏移下的MSE
        min_mse = base_mse.clone()

        for shift in range(1, shift_range + 1):
            # 向前偏移（预测滞后）
            if shift < horizon:
                pred_segment = y_pred[:, :-shift]
                true_segment = y_true[:, shift:]
                shifted_mse = F.mse_loss(pred_segment, true_segment, reduction='none').mean(dim=1)
                min_mse = torch.minimum(min_mse, shifted_mse)

            # 向后偏移（预测提前）
            if shift < horizon:
                pred_segment = y_pred[:, shift:]
                true_segment = y_true[:, :-shift]
                shifted_mse = F.mse_loss(pred_segment, true_segment, reduction='none').mean(dim=1)
                min_mse = torch.minimum(min_mse, shifted_mse)

        # 时间对齐损失 = 原始MSE - 最优对齐MSE
        # 如果存在时间偏移，min_mse会比base_mse小，差值就是惩罚
        timing_loss = torch.mean(base_mse - min_mse.detach() + min_mse)

        return timing_loss

    def _compute_smooth_penalty(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor
    ) -> torch.Tensor:
        """
        计算过度平滑惩罚

        如果预测值的波动性远小于真实值，说明模型在"打安全牌"
        通过移动平均来预测，这会导致滞后
        """
        # 计算方差（波动性的度量）
        pred_variance = torch.var(y_pred, dim=1).mean()
        true_variance = torch.var(y_true, dim=1).mean()

        # 惩罚预测方差小于真实方差的情况
        smooth_penalty = F.relu(true_variance - pred_variance)

        # 额外：惩罚预测值的一阶差分过小（变化不够剧烈）
        pred_diff_var = torch.var(y_pred[:, 1:] - y_pred[:, :-1], dim=1).mean()
        true_diff_var = torch.var(y_true[:, 1:] - y_true[:, :-1], dim=1).mean()
        diff_penalty = F.relu(true_diff_var - pred_diff_var)

        return smooth_penalty + 0.5 * diff_penalty


class TrendAwareLoss(nn.Module):
    """
    趋势感知损失函数（简化版本）

    只关注趋势一致性，适合快速实验
    """

    def __init__(
        self,
        base_weight: float = 1.0,
        trend_weight: float = 2.0,
    ):
        super().__init__()
        self.base_weight = base_weight
        self.trend_weight = trend_weight

    def forward(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor
    ) -> tuple[torch.Tensor, Dict[str, float]]:
        """
        前向传播
        """
        if y_pred.dim() == 3:
            y_pred = y_pred[:, 0, :]
            y_true = y_true[:, 0, :]

        # MSE损失
        mse_loss = F.mse_loss(y_pred, y_true)

        # 趋势损失
        pred_diff = y_pred[:, 1:] - y_pred[:, :-1]
        true_diff = y_true[:, 1:] - y_true[:, :-1]

        # 方向一致性
        direction_agreement = torch.sign(pred_diff) * torch.sign(true_diff)
        trend_loss = torch.mean(F.relu(1.0 - direction_agreement))

        # 幅度损失
        magnitude_loss = F.mse_loss(pred_diff, true_diff)

        total_trend = trend_loss + magnitude_loss

        # 总损失
        total_loss = self.base_weight * mse_loss + self.trend_weight * total_trend

        loss_dict = {
            'total': total_loss.item(),
            'mse': mse_loss.item(),
            'trend': total_trend.item(),
        }

        return total_loss, loss_dict


class WeightedMSELoss(nn.Module):
    """
    加权MSE损失

    对时间序列的不同位置赋予不同权重：
    - 近期权重大（更重要）
    - 远期权重小
    """

    def __init__(
        self,
        horizon: int,
        decay_rate: float = 0.95,
    ):
        """
        参数:
            horizon: 预测长度
            decay_rate: 衰减率（0-1），越小则远期权重衰减越快
        """
        super().__init__()
        # 生成权重：近期权重大，远期权重小
        weights = torch.tensor([decay_rate ** i for i in range(horizon)])
        weights = weights / weights.sum()  # 归一化
        self.register_buffer('weights', weights)

    def forward(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor
    ) -> tuple[torch.Tensor, Dict[str, float]]:
        """
        前向传播
        """
        if y_pred.dim() == 3:
            y_pred = y_pred[:, 0, :]
            y_true = y_true[:, 0, :]

        # 逐点MSE
        pointwise_mse = (y_pred - y_true) ** 2

        # 加权平均
        weighted_mse = torch.mean(pointwise_mse * self.weights.unsqueeze(0))

        loss_dict = {
            'total': weighted_mse.item(),
            'mse': weighted_mse.item(),
        }

        return weighted_mse, loss_dict


def test_anti_lag_loss():
    """
    测试AntiLagLoss
    """
    print("=== 测试AntiLagLoss ===\n")

    # 创建测试数据
    batch_size = 4
    horizon = 24

    # 场景1：完美预测
    y_true_1 = torch.randn(batch_size, horizon)
    y_pred_1 = y_true_1.clone()

    # 场景2：预测滞后（向右偏移2步）
    y_pred_2 = torch.cat([y_true_1[:, :2], y_true_1[:, :-2]], dim=1)

    # 场景3：过度平滑（预测接近均值）
    y_pred_3 = y_true_1.mean(dim=1, keepdim=True).expand_as(y_true_1)

    # 场景4：方向相反
    y_pred_4 = -y_true_1

    # 创建损失函数
    criterion = AntiLagLoss(
        mse_weight=1.0,
        trend_weight=2.0,
        timing_weight=1.5,
        smooth_penalty=0.3,
    )

    # 测试各场景
    scenarios = [
        ("完美预测", y_pred_1),
        ("预测滞后2步", y_pred_2),
        ("过度平滑", y_pred_3),
        ("方向相反", y_pred_4),
    ]

    for name, y_pred in scenarios:
        loss, loss_dict = criterion(y_pred, y_true_1)
        print(f"{name}:")
        print(f"  总损失: {loss_dict['total']:.4f}")
        print(f"  MSE: {loss_dict['mse']:.4f}")
        print(f"  趋势: {loss_dict['trend']:.4f}")
        print(f"  时间对齐: {loss_dict['timing']:.4f}")
        print(f"  平滑惩罚: {loss_dict['smooth']:.4f}")
        print()

    print("测试完成！")
    print("\n预期结果：")
    print("- 完美预测：所有损失都应该接近0")
    print("- 预测滞后：timing损失应该较大")
    print("- 过度平滑：smooth惩罚应该较大")
    print("- 方向相反：trend损失应该很大")


if __name__ == "__main__":
    test_anti_lag_loss()
