import torch
from torch import nn
import segmentation_models_pytorch as smp


class PretrainedUNet(nn.Module):

    def __init__(
        self,
        encoder_name="resnet18",
        pretrained=True,
        freeze_encoder=False
    ):
        super().__init__()

        # Pretrained encoder + U-Net decoder
        # 预训练编码器 + U-Net 解码器
        self.network = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights="imagenet" if pretrained else None,
            in_channels=3,
            classes=1,
            activation=None
        )

        # ImageNet normalization
        # ImageNet 输入归一化
        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406])
            .view(1, 3, 1, 1)
        )

        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225])
            .view(1, 3, 1, 1)
        )

        self.freeze_encoder = freeze_encoder

        # Freeze encoder parameters
        # 冻结编码器参数
        if freeze_encoder:
            self.network.encoder.requires_grad_(False)
            self.network.encoder.eval()

    def train(self, mode=True):
        super().train(mode)

        # Keep frozen BatchNorm statistics unchanged
        # 防止冻结的 BatchNorm 统计量继续更新
        if self.freeze_encoder:
            self.network.encoder.eval()

        return self

    def forward(self, x, boxes=None):

        # Input x must be RGB in [0, 1]
        x = (x - self.mean) / self.std

        # Return logits, not probabilities
        # 返回 logits，不进行 sigmoid
        return self.network(x)
