"""Train with validation-only model selection / 训练及仅用验证集选权重。"""
from dataclasses import asdict
from pathlib import Path
import torch
from config import training_config
from dataset import make_loader
from models import build_model
from losses import BCEDiceLoss
from engine import train_epoch, evaluate
from utils import seed_all, get_device, write_json, write_csv
from prepare import audit


def main(cfg):
    seed_all(cfg.seed)
    device = get_device(cfg.device)
    out = Path(cfg.out)
    if (out/'best.pt').exists():
        raise FileExistsError('Choose a new --out directory for each experiment')
    out.mkdir(parents=True, exist_ok=True)
    # Re-check all split IDs without reading test pixels for model selection.
    # 每次训练前再次检查 group，测试图不参与选择。
    audit(Path(cfg.root), Path('metadata/student_manifest.csv'),
          Path('metadata/image_level_concept_labels.csv'), write_template=False)
    train_loader = make_loader(cfg, 'train')
    val_loader = make_loader(cfg, 'val')
    model = build_model(cfg).to(device)
    criterion = BCEDiceLoss(cfg.bce_weight, cfg.pos_weight).to(device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=cfg.scheduler_factor, patience=cfg.scheduler_patience)
    scaler = torch.amp.GradScaler('cuda', enabled=cfg.amp and device.type=='cuda')
    write_json(out/'config.json', asdict(cfg))
    print(f'{cfg.model} | {device} | trainable params: {sum(p.numel() for p in parameters):,}')
    best_dice = -1.0
    stale_epochs = 0
    history = []
    for epoch in range(1, cfg.epochs+1):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, scaler, device, cfg)
        scores, _, _ = evaluate(model, val_loader, criterion, device, cfg, (cfg.threshold,))
        metrics = scores[cfg.threshold]
        dice = metrics['dice_micro']
        if dice is None:
            raise ValueError('Validation must contain positive examples')
        row = {'epoch': epoch, 'lr': optimizer.param_groups[0]['lr'], 'train_loss': train_loss}
        row.update({f'val_{k}': v for k,v in metrics.items()})
        history.append(row)
        write_csv(out/'history.csv', history)
        print(f'Epoch {epoch}/{cfg.epochs} | train={train_loss:.4f} | val={metrics["loss"]:.4f} | Dice={dice:.4f}')
        if dice > best_dice:
            best_dice = dice
            stale_epochs = 0
            architecture = model.network.config.to_dict() if cfg.model == 'segformer' else None
            torch.save({'model': model.state_dict(), 'config': asdict(cfg),
                        'epoch': epoch, 'architecture': architecture}, out/'best.pt')
        else:
            stale_epochs += 1
        scheduler.step(dice)
        if stale_epochs >= cfg.patience:
            print('Early stopping / 提前停止')
            break
    print('Best validation Dice:', best_dice)


if __name__ == '__main__':
    main(training_config())
