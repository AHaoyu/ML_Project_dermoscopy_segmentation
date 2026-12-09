"""Shared train/evaluation loops / 三种模型共享训练验证逻辑。"""
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from metrics import Metrics


def train_epoch(model, loader, criterion, optimizer, scaler, device, cfg):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss, total_samples = 0.0, 0
    amp = cfg.amp and device.type == 'cuda'
    accumulated_samples = 0

    for step, batch in enumerate(loader):
        images = batch['image'].to(device)
        masks = batch['mask'].to(device)
        boxes = batch['box'].to(device)
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(images, boxes)
            loss = criterion(logits, masks)

        # Accumulate sample-weighted gradients; handle a short final batch.
        # 按样本数累积梯度，最后不足 accumulation 的批次也正确归一化。
        count = images.shape[0]
        scaler.scale(loss * count).backward()
        accumulated_samples += count
        if (step+1) % cfg.accumulation == 0 or step+1 == len(loader):
            scaler.unscale_(optimizer)
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.div_(accumulated_samples)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            accumulated_samples = 0

        total_loss += loss.item() * count
        total_samples += count
    return total_loss / total_samples


def save_prediction(folder, image, target, prediction, image_id):
    def overlay(mask):
        canvas = image.copy()
        canvas[mask] = (canvas[mask]*0.55 + np.array([0,255,0])*0.45).astype(np.uint8)
        return canvas
    panel = np.concatenate([image, overlay(target), overlay(prediction)], axis=1)
    Image.fromarray(panel).save(folder/f'{image_id}_image_gt_pred.jpg')
    Image.fromarray(prediction.astype(np.uint8)*255).save(folder/f'{image_id}_mask.png')


@torch.inference_mode()
def evaluate(model, loader, criterion, device, cfg, thresholds=(0.5,), save_dir=None):
    model.eval()
    meters = {t: Metrics() for t in thresholds}
    total_loss, total_samples = 0.0, 0
    times = []
    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
    amp = cfg.amp and device.type == 'cuda'
    for batch in loader:
        images = batch['image'].to(device)
        masks = batch['mask'].to(device)
        boxes = batch['box'].to(device)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(images, boxes)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        times.append((time.perf_counter()-start)*1000)
        loss = criterion(logits, masks)
        total_loss += loss.item()*images.shape[0]
        total_samples += images.shape[0]

        # Evaluate on the same original CVAT grid at all model sizes.
        # 所有输入分辨率统一映射回 CVAT 原始坐标，再阈值化。
        targets = batch['original_mask']
        probabilities = F.interpolate(logits.float().sigmoid(), size=targets.shape[-2:],
                                      mode='bilinear', align_corners=False).cpu()
        for threshold, meter in meters.items():
            meter.update(probabilities, targets, batch['id'], threshold)
        if save_dir is not None:
            for i, image_id in enumerate(batch['id']):
                save_prediction(save_dir, batch['original'][i].numpy(),
                                targets[i,0].numpy(), probabilities[i,0].numpy() >= thresholds[0], image_id)
    results = {t: {'loss': total_loss/total_samples, **m.compute()} for t,m in meters.items()}
    # Eval loader batch=1; cold start included / 单图耗时含首轮，不含预处理
    timing = {'model_forward_mean_ms': sum(times)/len(times),
              'model_forward_median_ms': float(np.median(times))}
    return results, meters, timing
