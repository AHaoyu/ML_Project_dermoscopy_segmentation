"""MedSAM ViT-B fine-tuning / MedSAM 医学预训练模型微调。"""
import torch
from torch import nn
from torch.nn import functional as F
from pathlib import Path
from contextlib import nullcontext


class MedSAM(nn.Module):
    def __init__(self, cfg, initialize=True):
        super().__init__()
        from segment_anything import sam_model_registry

        checkpoint = cfg.medsam_checkpoint if initialize else None
        if initialize and not Path(checkpoint).is_file():
            raise FileNotFoundError(f'Download official MedSAM weights: {checkpoint}')
        sam = sam_model_registry['vit_b'](checkpoint=checkpoint)
        self.image_encoder = sam.image_encoder
        self.prompt_encoder = sam.prompt_encoder
        self.mask_decoder = sam.mask_decoder
        self.freeze_encoder = cfg.medsam_freeze_encoder
        self.prompt_encoder.requires_grad_(False)
        self.prompt_encoder.eval()
        if self.freeze_encoder:
            self.image_encoder.requires_grad_(False)
            self.image_encoder.eval()

    def train(self, mode=True):
        super().train(mode)
        self.prompt_encoder.eval()
        if self.freeze_encoder:
            self.image_encoder.eval()
        return self

    def forward(self, x, boxes=None):
        if x.shape[-2:] != (1024, 1024) or boxes is None:
            raise ValueError('MedSAM expects 1024x1024 and image-derived boxes')
        # Match official MedSAM min-max normalization / 官方逐图 min-max 归一化
        low = x.amin(dim=(1, 2, 3), keepdim=True)
        high = x.amax(dim=(1, 2, 3), keepdim=True)
        x = (x - low) / (high - low).clamp_min(1e-8)
        context = torch.no_grad() if self.freeze_encoder else nullcontext()
        with context:
            image_embeddings = self.image_encoder(x)

        # Original SAM decoder is single-image/multiple-prompts oriented.
        # 逐图调用 decoder，避免多图 batch 时 repeat_interleave 维度错误。
        outputs = []
        for i in range(x.shape[0]):
            with torch.no_grad():
                sparse, dense = self.prompt_encoder(
                    points=None, boxes=boxes[i:i+1].float(), masks=None
                )
            logits, _ = self.mask_decoder(
                image_embeddings=image_embeddings[i:i+1],
                image_pe=self.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=dense,
                multimask_output=False,
            )
            outputs.append(logits)
        logits = torch.cat(outputs, dim=0)
        return F.interpolate(logits, size=x.shape[-2:], mode='bilinear', align_corners=False)
