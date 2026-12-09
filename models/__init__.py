"""Common model factory / 三种模型共享接口。"""
from .unet import UNet


def build_model(cfg, initialize=True, architecture=None):
    if cfg.model == 'unet':
        return UNet(cfg.base_channels, cfg.depth, cfg.groups, cfg.dropout)
    if cfg.model == 'segformer':
        from .segformer import SegFormer
        return SegFormer(cfg, initialize, architecture)
    if cfg.model == 'medsam':
        from .medsam import MedSAM
        return MedSAM(cfg, initialize)
    raise ValueError(cfg.model)
