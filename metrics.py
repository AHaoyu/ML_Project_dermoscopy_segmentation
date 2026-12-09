"""Pixel confusion matrix and empty-mask policy / 像素指标及空标签策略。"""
import torch


def divide(a, b):
    return a / b if b else None


class Metrics:
    def __init__(self):
        self.rows = []

    def update(self, probabilities, targets, ids, threshold=0.5):
        pred = (probabilities >= threshold).flatten(1)
        truth = (targets > 0.5).flatten(1)
        # Boolean operations compute the four confusion counts / 混淆矩阵
        tp = (pred & truth).sum(1)
        fp = (pred & ~truth).sum(1)
        fn = (~pred & truth).sum(1)
        tn = (~pred & ~truth).sum(1)
        counts = torch.stack([tp, fp, fn, tn], dim=1).cpu().tolist()
        for image_id, (t, f, n, z) in zip(ids, counts):
            self.rows.append({
                'image_id': image_id, 'tp': t, 'fp': f, 'fn': n, 'tn': z,
                'positive': t+n > 0,
                'dice': divide(2*t, 2*t+f+n),
                'iou': divide(t, t+f+n),
                'fp_fraction': divide(f, f+z),
            })

    def compute(self):
        # Micro: aggregate counts before dividing / 全局像素先求和
        totals = {k: sum(r[k] for r in self.rows) for k in ('tp','fp','fn','tn')}
        t, f, n, z = (totals[k] for k in ('tp','fp','fn','tn'))
        positive = [r for r in self.rows if r['positive']]
        negative = [r for r in self.rows if not r['positive']]

        def mean(rows, key):
            values = [r[key] for r in rows if r[key] is not None]
            return divide(sum(values), len(values))

        # Empty-empty Dice is undefined; report negative metrics separately.
        # 空真值且空预测 Dice 不定义，单独报告负样本指标。
        return {
            **totals, 'n_images': len(self.rows), 'n_positive': len(positive),
            'n_negative': len(negative),
            'dice_micro': divide(2*t, 2*t+f+n), 'iou_micro': divide(t,t+f+n),
            'dice_positive': mean(positive,'dice'), 'iou_positive': mean(positive,'iou'),
            'precision': divide(t,t+f), 'recall': divide(t,t+n),
            'specificity': divide(z,z+f), 'accuracy': divide(t+z,t+z+f+n),
            'negative_fp_fraction': mean(negative,'fp_fraction'),
            'negative_empty_rate': divide(sum(r['fp']==0 for r in negative),len(negative)),
        }
