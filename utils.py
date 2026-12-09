"""Reproducibility and checkpoint I/O / 可复现性及权重读写。"""
import random
import json
import csv
import hashlib
from pathlib import Path
import numpy as np
import torch
from config import Config
from models import build_model
from losses import BCEDiceLoss


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_device(name):
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; install a GPU PyTorch build')
    return device


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')


def write_csv(path, rows):
    if rows:
        with open(path, 'w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def digest(path):
    with open(path,'rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()


def load_checkpoint(path, root=None, device_name='auto'):
    device = get_device(device_name)
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    cfg = Config(**checkpoint['config']).validate()
    if root is not None:
        cfg.root = root
    # No external weight download when restoring complete trained state.
    # 恢复已训练权重时不需要重新下载预训练参数。
    model = build_model(cfg, initialize=False, architecture=checkpoint.get('architecture'))
    model.load_state_dict(checkpoint['model'], strict=True)
    model.to(device)
    loss = BCEDiceLoss(cfg.bce_weight, cfg.pos_weight).to(device)
    return cfg, model, loss, device
