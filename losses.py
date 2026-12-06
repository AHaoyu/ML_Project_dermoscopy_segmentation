import torch
from torch import nn
import torch.nn.functional as F

class BCEDiceLoss(nn.Module):
    def __init__(self,bce_weight=.5,pos_weight=1.):
        super().__init__(); self.bce_weight=bce_weight; self.register_buffer('pos_weight',torch.tensor(float(pos_weight)))
    def forward(self,z,y):
        z,y=z.float(),y.float()
        bce=F.binary_cross_entropy_with_logits(z,y,pos_weight=self.pos_weight)
        p=z.sigmoid().flatten(1); t=y.flatten(1); positive=t.sum(1)>0
        dice=(2*(p*t).sum(1)+1e-6)/(p.sum(1)+t.sum(1)+1e-6)
        if self.bce_weight==1 or not positive.any(): return bce
        return self.bce_weight*bce+(1-self.bce_weight)*(1-dice[positive].mean())
