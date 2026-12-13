"""Central experiment configuration / 集中管理所有可调超参数。"""
from dataclasses import dataclass, asdict
import argparse
import json
from pathlib import Path


@dataclass
class Config:
    # Experiment / 实验设置
    model: str = 'unet'           # unet | unet_pretrained | segformer | medsam
    root: str = 'data'
    out: str = 'runs/unet'
    seed: int = 42               # Random seed / 随机种子
    device: str = 'auto'         # auto | cuda | cpu
    workers: int = 0             # Windows: start with 0 / Windows 建议从 0 开始

    # Input and optimization / 输入和优化超参数
    size: int = 1024             # 512 / 768 / 1024; MedSAM 固定 1024
    batch: int = 2               # Mini-batch / 小批量
    accumulation: int = 1        # Gradient accumulation / 梯度累积
    epochs: int = 100
    lr: float = 3e-4             # Learning rate / 学习率
    weight_decay: float = 1e-4
    amp: bool = True             # Automatic mixed precision / 混合精度
    patience: int = 15           # Early stopping / 早停
    scheduler_patience: int = 5
    scheduler_factor: float = 0.5
    bce_weight: float = 0.5      # BCE vs Dice mixing / 损失权重
    pos_weight: float = 1.0      # Foreground BCE weight / 前景权重
    threshold: float = 0.5       # Initial probability threshold / 初始阈值
    augment: bool = True
    flip_probability: float = 0.5
    rotate90: bool = True
    brightness: float = 0.1      # Multiplicative jitter / 亮度扰动
    contrast: float = 0.1

    # Stage 1: DermoSegDiff / 第一阶段：病变分割
    use_dermosegdiff: bool = False   # True: require cached lesion masks / 使用缓存
    roi_mode: str = 'mask'           # mask | prior; prior: MedSAM box only (RGB unchanged)
    roi_margin: int = 8              # Dilation radius in model-input pixels / 膨胀半径
    medsam_box_margin: float = 0.1   # Relative box expansion / 框扩展比例

    # U-Net / 自定义网络超参数
    base_channels: int = 16      # 8 / 16 / 32
    depth: int = 4               # Number of pooling levels / 下采样层数
    groups: int = 8              # GroupNorm groups / 组归一化
    dropout: float = 0.0         # Bottleneck dropout / 瓶颈丢弃率

    # SMP U-Net / 编码器初始化和冻结是两个独立选项
    unet_encoder: str = 'resnet18'
    unet_encoder_pretrained: bool = True
    unet_freeze_encoder: bool = False

    # SegFormer / Transformer 超参数
    segformer_checkpoint: str = 'nvidia/segformer-b0-finetuned-ade-512-512'
    segformer_variant: str = 'b0' # b0 | b1 | b2 | b3 | b4 | b5
    segformer_pretrained: bool = True
    segformer_freeze_encoder: bool = False
    segformer_decoder_dropout: float = 0.1

    # MedSAM / 医学 SAM 微调超参数
    medsam_checkpoint: str = 'weights/medsam_vit_b.pth'
    medsam_freeze_encoder: bool = True  # 8GB GPU: freeze ViT / 冻结图像编码器
    # Prompt encoder always frozen / prompt encoder 始终冻结

    def validate(self):
        if self.model not in ('unet', 'unet_pretrained', 'segformer', 'medsam'):
            raise ValueError('Unknown model')
        if self.model == 'unet_pretrained' and (not self.unet_encoder or self.size % 32):
            raise ValueError('SMP U-Net requires an encoder name and size divisible by 32')
        if self.roi_mode not in ('mask', 'prior'):
            raise ValueError('roi_mode must be mask or prior')
        if self.use_dermosegdiff and self.roi_mode == 'prior' and self.model != 'medsam':
            raise ValueError('prior is a MedSAM box-only mode')
        if self.model == 'medsam' and self.size != 1024:
            raise ValueError('MedSAM ViT-B requires size=1024')
        if self.model == 'unet' and (self.depth < 1 or self.size % 2**self.depth or self.groups < 1 or self.base_channels < 1 or self.base_channels % self.groups):
            raise ValueError('U-Net: size divisible by 2**depth; base divisible by groups')
        if self.size < 32 or min(self.batch, self.accumulation, self.epochs) < 1:
            raise ValueError('Invalid size/batch/accumulation/epochs')
        if not 0 <= self.bce_weight <= 1 or self.pos_weight <= 0 or not 0 < self.threshold < 1:
            raise ValueError('Invalid loss weights or threshold')
        if self.roi_margin < 0 or self.medsam_box_margin < 0:
            raise ValueError('ROI margins must be nonnegative')
        return self


def training_config():
    """Load optional JSON, then CLI overrides / 先读 JSON，再应用命令行覆盖。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    defaults = asdict(Config())
    for key, value in defaults.items():
        option = '--' + key.replace('_', '-')
        if isinstance(value, bool):
            parser.add_argument(option, action=argparse.BooleanOptionalAction, default=None)
        else:
            parser.add_argument(option, type=type(value), default=None)
    args = vars(parser.parse_args())
    path = args.pop('config')
    if path:
        defaults.update(json.loads(path.read_text(encoding='utf-8')))
    defaults.update({k: v for k, v in args.items() if v is not None})
    return Config(**defaults).validate()
