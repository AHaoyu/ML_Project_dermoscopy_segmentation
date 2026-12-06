import argparse, hashlib
from pathlib import Path
import torch
from dataset import loader
from model import UNet
from losses import BCEDiceLoss
from engine import evaluate,write_json,write_csv

def load(checkpoint):
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); ck=torch.load(checkpoint,map_location=device,weights_only=True); a=ck['config']; m=UNet(a['base']).to(device); m.load_state_dict(ck['model']); loss=BCEDiceLoss(a['bce_weight'],a['pos_weight']).to(device); return device,m,loss,a

def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',required=True); p.add_argument('--checkpoint',required=True); p.add_argument('--out',required=True); p.add_argument('--tune-threshold',action='store_true'); a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    d,m,l,c=load(a.checkpoint); dl=loader(a.root,'val',c['size'],c['batch']); ts=tuple(i/20 for i in range(4,17)) if a.tune_threshold else (.5,)
    scores,meters=evaluate(m,dl,l,d,ts); chosen=max(ts,key=lambda t:(scores[t]['dice_micro'] if scores[t]['dice_micro'] is not None else -1,-abs(t-.5)))
    write_json(out/'validation.json',dict(threshold=chosen,checkpoint_sha256=digest(a.checkpoint),metrics=scores[chosen])); write_csv(out/'thresholds.csv',[dict(threshold=t,**scores[t]) for t in ts]); write_csv(out/'per_image.csv',meters[chosen].rows); print('Selected threshold',chosen,scores[chosen])
