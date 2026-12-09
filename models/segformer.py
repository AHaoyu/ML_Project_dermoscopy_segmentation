"""SegFormer adapter / SegFormer 二分类适配器。"""
from torch import nn
import torch
from torch.nn import functional as F

# Official MiT architecture settings / MiT 架构参数（不要与预训练权重随意混用）
VARIANTS = {
    'b0': ([32, 64, 160, 256], [2, 2, 2, 2], 256),
    'b1': ([64, 128, 320, 512], [2, 2, 2, 2], 256),
    'b2': ([64, 128, 320, 512], [3, 4, 6, 3], 768),
    'b3': ([64, 128, 320, 512], [3, 4, 18, 3], 768),
    'b4': ([64, 128, 320, 512], [3, 8, 27, 3], 768),
    'b5': ([64, 128, 320, 512], [3, 6, 40, 3], 768),
}


class SegFormer(nn.Module):
    def __init__(self, cfg, initialize=True, architecture=None):
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        hidden, depths, decoder_size = VARIANTS[cfg.segformer_variant]
        if architecture is not None:
            self.network = SegformerForSemanticSegmentation(SegformerConfig.from_dict(architecture))
        elif cfg.segformer_pretrained and initialize:
            # Replace ADE20K classifier with one output / 替换分类头为单通道
            self.network = SegformerForSemanticSegmentation.from_pretrained(
                cfg.segformer_checkpoint,
                num_labels=1,
                ignore_mismatched_sizes=True,
                classifier_dropout_prob=cfg.segformer_decoder_dropout,
            )
            if list(self.network.config.hidden_sizes) != hidden or list(self.network.config.depths) != depths:
                raise ValueError('SegFormer variant and checkpoint do not match')
        else:
            model_config = SegformerConfig(
                num_labels=1, hidden_sizes=hidden, depths=depths,
                decoder_hidden_size=decoder_size,
                classifier_dropout_prob=cfg.segformer_decoder_dropout,
            )
            self.network = SegformerForSemanticSegmentation(model_config)
        self.freeze_encoder = cfg.segformer_freeze_encoder
        if self.freeze_encoder:
            self.network.segformer.requires_grad_(False)
            self.network.segformer.eval()
        self.register_buffer('mean', torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            self.network.segformer.eval()
        return self

    def forward(self, x, boxes=None):
        # ImageNet normalization; no second resize / 不重复缩放
        normalized = (x - self.mean) / self.std
        logits = self.network(pixel_values=normalized).logits
        return F.interpolate(logits, size=x.shape[-2:], mode='bilinear', align_corners=False)
