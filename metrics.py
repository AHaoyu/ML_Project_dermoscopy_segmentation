import torch
import numpy as np

class Metrics:
    def __init__(self): self.rows=[]
    def update(self,p,y,ids,threshold=.5):
        a=(p>=threshold).flatten(1); b=(y>.5).flatten(1)
        tp=(a&b).sum(1); fp=(a&~b).sum(1); fn=(~a&b).sum(1); tn=(~a&~b).sum(1)
        for key,vals in zip(ids,torch.stack((tp,fp,fn,tn),1).cpu().tolist()):
            t,f,n,z=vals; pos=t+n>0
            self.rows.append(dict(image_id=key,tp=t,fp=f,fn=n,tn=z,positive=pos,dice=2*t/(2*t+f+n) if 2*t+f+n else 1.,iou=t/(t+f+n) if t+f+n else 1.,fp_fraction=f/(f+z) if f+z else None))
    def compute(self):
        if not self.rows: raise ValueError('No metric samples')
        s={k:sum(r[k] for r in self.rows) for k in ('tp','fp','fn','tn')}; t,f,n,z=[s[k] for k in ('tp','fp','fn','tn')]
        pos=[r for r in self.rows if r['positive']]; neg=[r for r in self.rows if not r['positive']]
        def div(a,b): return a/b if b else None
        def mean(rs,k): return float(np.mean([r[k] for r in rs])) if rs else None
        return dict(**s,n_images=len(self.rows),n_positive=len(pos),n_negative=len(neg),dice_micro=div(2*t,2*t+f+n),iou_micro=div(t,t+f+n),dice_positive=mean(pos,'dice'),iou_positive=mean(pos,'iou'),dice_all_empty_as_one=mean(self.rows,'dice'),precision=div(t,t+f),recall=div(t,t+n),specificity=div(z,z+f),accuracy=div(t+z,t+z+f+n),negative_fp_fraction=mean(neg,'fp_fraction'),negative_empty_rate=div(sum(r['fp']==0 for r in neg),len(neg)))
