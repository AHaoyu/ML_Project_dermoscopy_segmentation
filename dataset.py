from pathlib import Path
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader

EXT={'.jpg','.jpeg','.png','.bmp','.tif','.tiff'}
class SegDataset(Dataset):
    def __init__(self,root,split,size=1024,augment=False):
        self.root=Path(root); self.split=split; self.size=size; self.augment=augment
        if size%16: raise ValueError('size must be divisible by 16')
        self.files=sorted(p for p in (self.root/'images'/split).iterdir() if p.suffix.lower() in EXT)
        if not self.files: raise ValueError(f'No images in {split}')
        if len({p.stem for p in self.files})!=len(self.files): raise ValueError('Duplicate stems')
        for p in self.files:
            if not self.maskpath(p).is_file(): raise FileNotFoundError(self.maskpath(p))
    def maskpath(self,p): return self.root/'masks'/self.split/(p.stem+'.png')
    def __len__(self): return len(self.files)
    def __getitem__(self,i):
        p=self.files[i]; im=Image.open(p).convert('RGB'); m=Image.open(self.maskpath(p)).convert('L')
        if im.size!=m.size: raise ValueError(f'Image/mask size mismatch {p}')
        if not set(np.unique(np.asarray(m))).issubset({0,255}): raise ValueError(f'Nonbinary mask {p}')
        w,h=im.size; s=self.size; scale=min(s/w,s/h); nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
        xy=((s-nw)//2,(s-nh)//2); canvas=Image.new('RGB',(s,s)); mask=Image.new('L',(s,s)); canvas.paste(im.resize((nw,nh),Image.Resampling.BILINEAR),xy); mask.paste(m.resize((nw,nh),Image.Resampling.NEAREST),xy)
        x=np.asarray(canvas,dtype=np.float32)/255.; y=np.asarray(mask,dtype=np.float32)/255.
        if self.augment:
            if random.random()<.5: x,y=x[:,::-1],y[:,::-1]
            if random.random()<.5: x,y=x[::-1],y[::-1]
            k=random.randrange(4); x,y=np.rot90(x,k),np.rot90(y,k)
            if random.random()<.5: x=np.clip(x*random.uniform(.9,1.1)+random.uniform(-.03,.03),0,1)
        return torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1))),torch.from_numpy(np.ascontiguousarray(y[None])),p.stem

def loader(root,split,size,batch,workers=0,seed=42,augment=False):
    return DataLoader(SegDataset(root,split,size,augment),batch_size=batch,shuffle=split=='train',num_workers=workers,pin_memory=torch.cuda.is_available(),generator=torch.Generator().manual_seed(seed))
