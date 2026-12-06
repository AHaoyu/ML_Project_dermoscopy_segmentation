from pathlib import Path
import random, json, csv, time
import numpy as np
import torch
from PIL import Image
from metrics import Metrics

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True

def evaluate(model,dl,loss_fn,device,thresholds=(.5,),save_dir=None):
    model.eval(); meters={t:Metrics() for t in thresholds}; total=0.; count=0
    if save_dir: save_dir=Path(save_dir); save_dir.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode():
        for x,y,ids in dl:
            x,y=x.to(device),y.to(device)
            with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
                z=model(x)
            loss=loss_fn(z,y); p=z.float().sigmoid(); total+=loss.item()*len(ids); count+=len(ids)
            for t,m in meters.items(): m.update(p,y,ids,t)
            if save_dir:
                t=thresholds[0]
                for i,key in enumerate(ids):
                    im=(x[i].cpu().permute(1,2,0).numpy()*255).astype(np.uint8); gt=y[i,0].cpu().numpy()>.5; pred=p[i,0].cpu().numpy()>=t
                    def overlay(mask):
                        a=im.copy(); a[mask]=(a[mask]*.55+np.array([0,255,0])*.45).astype(np.uint8); return a
                    Image.fromarray(np.concatenate([im,overlay(gt),overlay(pred)],axis=1)).save(save_dir/f'{key}_image_gt_pred.jpg')
                    Image.fromarray(pred.astype(np.uint8)*255).save(save_dir/f'{key}_mask.png')
    return {t:dict(loss=total/count,**m.compute()) for t,m in meters.items()},meters

def write_json(path,d): Path(path).write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf-8')
def write_csv(path,rows):
    if rows:
        with open(path,'w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
