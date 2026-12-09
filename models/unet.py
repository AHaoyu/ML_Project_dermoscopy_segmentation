"""Plain U-Net, without final sigmoid / 标准 U-Net，末层不加 sigmoid。"""
import torch
from torch import nn


class DoubleConv(nn.Module):
    """Two 3x3 convolutions / 两次卷积，GroupNorm 适合小 batch。"""

    def __init__(self, in_channels, out_channels, groups):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)


class UNet(nn.Module):
    def __init__(self, base=16, depth=4, groups=8, dropout=0.0):
        super().__init__()
        channels = [base * 2**i for i in range(depth + 1)]

        # Encoder: default 3→16→32→64→128 / 编码器
        self.encoder = nn.ModuleList()
        in_channels = 3
        for width in channels[:-1]:
            self.encoder.append(DoubleConv(in_channels, width, groups))
            in_channels = width
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck: default 128→256 / 瓶颈层
        self.bottleneck = DoubleConv(channels[-2], channels[-1], groups)
        self.dropout = nn.Dropout2d(dropout)

        # Decoder: upsample + concatenate skip features / 上采样并拼接跳跃连接
        self.upconvs = nn.ModuleList()
        self.decoder = nn.ModuleList()
        for i in range(depth, 0, -1):
            self.upconvs.append(nn.ConvTranspose2d(channels[i], channels[i-1], 2, 2))
            self.decoder.append(DoubleConv(2 * channels[i-1], channels[i-1], groups))

        # Binary segmentation: one logit per pixel / 每像素一个 logit
        self.out = nn.Conv2d(base, 1, kernel_size=1)

    def forward(self, x, boxes=None):
        skips = []
        for block in self.encoder:
            x = block(x)
            skips.append(x)
            x = self.pool(x)

        x = self.dropout(self.bottleneck(x))

        for up, block, skip in zip(self.upconvs, self.decoder, reversed(skips)):
            x = up(x)
            x = torch.cat([x, skip], dim=1)
            x = block(x)

        return self.out(x)
