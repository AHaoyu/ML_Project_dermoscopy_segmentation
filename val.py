"""Select threshold on validation only / 仅用验证集搜索阈值。"""
import argparse
from pathlib import Path
from dataset import make_loader
from engine import evaluate
from utils import load_checkpoint, digest, write_csv, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default=None)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--tune-threshold', action='store_true')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg, model, loss, device = load_checkpoint(args.checkpoint, args.root, args.device)
    thresholds = tuple(i/20 for i in range(4,17)) if args.tune_threshold else (cfg.threshold,)
    scores, meters, _ = evaluate(model, make_loader(cfg,'val'), loss, device, cfg, thresholds)
    # Maximize micro Dice; ties favor 0.5 / 同分优先接近 0.5
    chosen = max(thresholds, key=lambda t: (scores[t]['dice_micro'] if scores[t]['dice_micro'] is not None else -1, -abs(t-0.5)))
    write_json(out/'validation.json', {'threshold': chosen, 'checkpoint_sha256': digest(args.checkpoint), 'metrics': scores[chosen]})
    write_csv(out/'thresholds.csv', [{'threshold': t, **scores[t]} for t in thresholds])
    write_csv(out/'per_image.csv', meters[chosen].rows)
    print('Chosen threshold:', chosen, scores[chosen])


if __name__ == '__main__':
    main()
