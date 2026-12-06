import torch
from torch import nn

def block(i,o):
    return nn.Sequential(nn.Conv2d(i,o,3,padding=1,bias=False),nn.GroupNorm(8,o),nn.ReLU(inplace=True),nn.Conv2d(o,o,3,padding=1,bias=False),nn.GroupNorm(8,o),nn.ReLU(inplace=True))

class UNet(nn.Module):
    def __init__(self, base=16):
        super().__init__()
        if base%8: raise ValueError('base must be divisible by 8')
        widths=[base*2**i for i in range(5)]
        self.enc=nn.ModuleList([block(i,o) for i,o in zip([3]+widths[:-2],widths[:-1])])
        self.pool=nn.MaxPool2d(2); self.mid=block(widths[-2],widths[-1])
        self.up=nn.ModuleList(); self.dec=nn.ModuleList()
        for i in range(4,0,-1):
            self.up.append(nn.ConvTranspose2d(widths[i],widths[i-1],2,2)); self.dec.append(block(widths[i-1]*2,widths[i-1]))
        self.out=nn.Conv2d(base,1,1)
    def forward(self,x):
        skips=[]
        for layer in self.enc:
            x=layer(x); skips.append(x); x=self.pool(x)
        x=self.mid(x)
        for up,dec,skip in zip(self.up,self.dec,reversed(skips)):
            x=dec(torch.cat((up(x),skip),dim=1))
        return self.out(x)
