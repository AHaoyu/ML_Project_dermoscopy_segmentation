"""Run official DermoSegDiff once per image / 调用官方模型，离线生成 lesion masks。
Run this file with the separate DermoSegDiff environment, not the training env.
在单独的 DermoSegDiff 环境运行；不需要 CVAT 标注或任何 feature GT。
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image
import torch
import yaml


@torch.no_grad()
def infer_one(image, model, schedule, sample, size, channels, ensemble, threshold, device):
    # Upstream DiffusionTransform: resize then per-image min-max normalize.
    # 官方测试预处理：缩放，再逐图归一化到 [0,1]。
    from torchvision.transforms import Resize
    array = np.array(image.convert('RGB'), dtype=np.float32) / 255.0
    x = torch.from_numpy(array).permute(2,0,1).unsqueeze(0)
    x = Resize((size,size), antialias=True)(x).to(device)
    x = (x - x.min()) / (x.max() - x.min()).clamp_min(1e-8)
    results = []
    for i in range(ensemble):
        # Official reverse sampler; first channel is lesion / 第一通道为病变
        trajectory = sample(schedule, model, images=x, out_channels=channels,
                            desc=f'ensemble {i+1}/{ensemble}')
        results.append(trajectory[-1][0,0].float().cpu())
        del trajectory
    raw = torch.stack(results).mean(0)
    if not torch.isfinite(raw).all():
        raise ValueError('Non-finite DermoSegDiff prediction')
    # Official threshold is raw > 0 (NOT sigmoid threshold 0.5).
    # 官方扩散输出阈值为 0，不是 logit 的 0.5。
    binary = (raw > threshold).numpy().astype(np.uint8)*255
    return Image.fromarray(binary).resize(image.size, Image.Resampling.NEAREST)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path, help='Official repository root / 官方仓库路径')
    parser.add_argument('--config', required=True, type=Path, help='Original YAML matching weights / 对应权重配置')
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--root', default='data', type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--out-channels', type=int, default=None, help='Override only if official checkpoint needs it / 仅用于匹配官方权重')
    parser.add_argument('--ensemble', type=int, default=1, help='TUNABLE / 采样次数')
    parser.add_argument('--threshold', type=float, default=0.0, help='TUNABLE / 扩散值阈值')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.ensemble < 1:
        raise ValueError('ensemble must be positive')
    # Resolve before import: upstream has a package named models too.
    # 单独进程避免官方 models 与本项目 models 重名。
    repo_src = args.repo.resolve()/'src'
    if not (repo_src/'models').is_dir():
        raise FileNotFoundError(repo_src/'models')
    sys.path.insert(0,str(repo_src))
    import models as upstream_models
    from forward.forward_schedules import ForwardSchedule
    from reverse.reverse_process import sample
    from ema_pytorch import EMA

    cfg = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    device = torch.device(args.device)
    size = int(cfg['dataset']['input_size'])
    # Must match trained architecture and sampler / 严格遵守原配置，不随意改通道和步数
    # Official testing derives channel count from dataset mask, including boundary channels.
    dataset_cfg = cfg['dataset']
    derived = 1 + int(bool(dataset_cfg.get('add_boundary_mask'))) + int(bool(dataset_cfg.get('add_boundary_dist')))
    channels = args.out_channels if args.out_channels is not None else derived
    if channels < 1:
        raise ValueError('Invalid diffusion output channels')
    print('Diffusion output channels:', channels, '| configured msk_channels:', dataset_cfg.get('msk_channels'))
    schedule = ForwardSchedule(**cfg['diffusion']['schedule'])
    model = getattr(upstream_models,cfg['model']['class'])(**cfg['model']['params']).to(device)
    checkpoint = torch.load(args.checkpoint,map_location='cpu',weights_only=False)  # trusted official weights only
    if cfg['training']['ema']['use']:
        ema = EMA(model=model, **cfg['training']['ema']['params']).to(device)
        ema.load_state_dict(checkpoint['ema'],strict=True)
        model = ema.ema_model
    else:
        model.load_state_dict(checkpoint['model'],strict=True)
    del checkpoint
    model.eval()
    # Cache provenance / 防止不同模型设置混用同一批 lesion masks
    def sha(path):
        with open(path,'rb') as file:
            return hashlib.file_digest(file,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(file.read()).hexdigest()
    cache = args.root/'lesion_masks'
    cache.mkdir(parents=True,exist_ok=True)
    metadata = cache/'provenance.json'
    provenance = {'config_sha256':sha(args.config),'checkpoint_sha256':sha(args.checkpoint),
                  'size':size,'channels':channels,'ensemble':args.ensemble,'threshold':args.threshold,'seed':args.seed}
    if metadata.exists() and json.loads(metadata.read_text()) != provenance and not args.overwrite:
        raise ValueError('Cache settings changed; use --overwrite to regenerate all masks')
    if not metadata.exists() and any(cache.rglob('*.png')) and not args.overwrite:
        raise ValueError('Existing cache has no provenance; use --overwrite or move it')
    if args.overwrite:
        for split in ('train','val','test'):
            for path in (cache/split).glob('*.png'):
                path.unlink()
    metadata.write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    start = time.perf_counter()
    for split in ('train','val','test'):
        files = sorted(p for p in (args.root/'images'/split).glob('*') if p.suffix.lower() in ('.jpg','.jpeg','.png','.bmp','.tif','.tiff'))
        if not files:
            raise ValueError(f'No images in {split}')
        dst = cache/split
        dst.mkdir(parents=True,exist_ok=True)
        for i,path in enumerate(files):
            output = dst/f'{path.stem}.png'
            if output.exists():
                continue
            # Image-specific seed makes resumed runs reproducible / 每张图独立种子
            seed = (args.seed + int(hashlib.sha256(path.stem.encode()).hexdigest()[:8],16)) % 2**32
            torch.manual_seed(seed)
            with Image.open(path) as image:
                mask = infer_one(image,model,schedule,sample,size,channels,args.ensemble,args.threshold,device)
                mask.save(output)
            print(f'{split} {i+1}/{len(files)}: {path.stem}',flush=True)
    print('Finished lesion cache in seconds:',time.perf_counter()-start)


if __name__ == '__main__':
    main()
