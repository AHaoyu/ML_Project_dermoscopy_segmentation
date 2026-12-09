"""Evaluate locked model and threshold / 独立测试固定权重及阈值。"""
import argparse
import json
from pathlib import Path
import torch
from dataset import make_loader
from engine import evaluate
from utils import load_checkpoint, digest, write_csv, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default=None)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--validation', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    validation = json.loads(Path(args.validation).read_text(encoding='utf-8'))
    if validation['checkpoint_sha256'] != digest(args.checkpoint):
        raise ValueError('Validation threshold belongs to another checkpoint')
    threshold = float(validation['threshold'])
    cfg, model, loss, device = load_checkpoint(args.checkpoint, args.root, args.device)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    scores, meters, timing = evaluate(model, make_loader(cfg,'test'), loss, device, cfg, (threshold,), out/'predictions')
    report = {'model': cfg.model, 'use_dermosegdiff': cfg.use_dermosegdiff,
              'threshold': threshold, **scores[threshold], **timing,
              'parameters': sum(p.numel() for p in model.parameters()),
              'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
              'peak_cuda_allocated_mb': torch.cuda.max_memory_allocated(device)/1024**2 if device.type=='cuda' else None}
    write_json(out/'test_metrics.json', report)
    write_csv(out/'per_image.csv', meters[threshold].rows)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
