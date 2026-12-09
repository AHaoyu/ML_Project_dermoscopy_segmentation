"""BCE + positive-image Soft Dice / BCE 与正样本 Soft Dice 组合损失。"""
import torch
from torch import nn
from torch.nn import functional as F


class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight=0.5, pos_weight=1.0):
        super().__init__()
        self.bce_weight = bce_weight
        self.register_buffer('pos_weight', torch.tensor(float(pos_weight)))

    def forward(self, logits, targets):
        # FP32 for numerical stability under AMP / 混合精度下用 FP32 计算损失
        logits = logits.float()
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=self.pos_weight)

        # BCE covers negative images too / BCE 覆盖全部样本，包括空 mask
        probabilities = logits.sigmoid().flatten(1)
        targets = targets.flatten(1)
        positive = targets.sum(dim=1) > 0
        intersection = (probabilities * targets).sum(dim=1)
        dice = (2 * intersection + 1e-6) / (
            probabilities.sum(dim=1) + targets.sum(dim=1) + 1e-6
        )

        # Matches the previous explanation / 与之前讲解一致：纯负批次使用 BCE
        if self.bce_weight == 1 or not positive.any():
            return bce

        dice_loss = 1 - dice[positive].mean()
        return self.bce_weight * bce + (1 - self.bce_weight) * dice_loss
