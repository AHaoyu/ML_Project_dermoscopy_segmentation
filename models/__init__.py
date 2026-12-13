"""Common model factory / 四种模型共享接口。"""
from .unet import UNet


def build_model(cfg, initialize=True, architecture=None):
    if cfg.model == 'unet':
        return UNet(cfg.base_channels, cfg.depth, cfg.groups, cfg.dropout)
    if cfg.model == 'unet_pretrained':
        # Load SMP only for this branch. Complete checkpoints supply their own weights.
        from unet_pretrained import PretrainedUNet
        return PretrainedUNet(cfg.unet_encoder, cfg.unet_encoder_pretrained and initialize,
                              cfg.unet_freeze_encoder)
    if cfg.model == 'segformer':
        from .segformer import SegFormer
        return SegFormer(cfg, initialize, architecture)
    if cfg.model == 'medsam':
        from .medsam import MedSAM
        return MedSAM(cfg, initialize)
    raise ValueError(cfg.model)
