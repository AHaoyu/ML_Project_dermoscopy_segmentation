import argparse, time
from pathlib import Path
import torch
from dataset import loader
from model import UNet
from losses import BCEDiceLoss
from metrics import Metrics
from engine import seed_all,evaluate,write_csv,write_json

def main(a):
    seed_all(a.seed); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    if (out/'best.pt').exists(): raise ValueError('Use a new --out directory for each experiment')
    tr=loader(a.root,'train',a.size,a.batch,a.workers,a.seed,not a.no_aug); va=loader(a.root,'val',a.size,a.batch,a.workers,a.seed)
    model=UNet(a.base).to(device); loss_fn=BCEDiceLoss(a.bce_weight,a.pos_weight).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.wd); sch=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=5)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda'); best=-1.; stale=0; hist=[]
    write_json(out/'config.json',vars(a)); print('Device:',device,'Parameters:',sum(p.numel() for p in model.parameters()))
    for epoch in range(1,a.epochs+1):
        start=time.perf_counter(); model.train(); total=0.; count=0; mt=Metrics()
        for x,y,ids in tr:
            x,y=x.to(device),y.to(device); opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
                z=model(x)
            loss=loss_fn(z,y); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            total+=loss.item()*len(ids); count+=len(ids); mt.update(z.detach().float().sigmoid(),y,ids)
        result,_=evaluate(model,va,loss_fn,device); v=result[.5]; score=v['dice_micro']
        if score is None: raise ValueError('Validation must contain positive examples')
        row=dict(epoch=epoch,lr=opt.param_groups[0]['lr'],train_loss=total/count,train_dice=mt.compute()['dice_micro'],**{'val_'+k:b for k,b in v.items()},seconds=time.perf_counter()-start)
        hist.append(row); write_csv(out/'history.csv',hist); print(f"Epoch {epoch:03d} train_loss={row['train_loss']:.4f} val_loss={v['loss']:.4f} val_dice={score:.4f}",flush=True)
        if score>best+1e-6:
            best=score; stale=0; torch.save(dict(model=model.state_dict(),config=vars(a),epoch=epoch,val_metrics=v),out/'best.pt')
        else: stale+=1
        sch.step(score)
        if stale>=a.patience: print('Early stopping'); break
    print('Best validation micro Dice:',best)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',required=True); p.add_argument('--out',required=True); p.add_argument('--size',type=int,default=1024); p.add_argument('--base',type=int,default=16); p.add_argument('--batch',type=int,default=2); p.add_argument('--epochs',type=int,default=100); p.add_argument('--lr',type=float,default=3e-4); p.add_argument('--wd',type=float,default=1e-4); p.add_argument('--patience',type=int,default=15); p.add_argument('--seed',type=int,default=42); p.add_argument('--workers',type=int,default=0); p.add_argument('--bce-weight',type=float,default=.5); p.add_argument('--pos-weight',type=float,default=1.); p.add_argument('--no-aug',action='store_true'); a=p.parse_args(); main(a)
