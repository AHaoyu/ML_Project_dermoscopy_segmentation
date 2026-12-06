import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
p=argparse.ArgumentParser(); p.add_argument('--history',required=True); a=p.parse_args(); path=Path(a.history); d=pd.read_csv(path)
for title,cols in [('loss',['train_loss','val_loss']),('dice',['train_dice','val_dice_micro','val_dice_positive']),('negative_fp',['val_negative_fp_fraction'])]:
    fig,ax=plt.subplots();
    for c in cols: ax.plot(d.epoch,d[c],label=c)
    ax.set_xlabel('Epoch'); ax.set_ylabel(title); ax.legend(); fig.tight_layout(); fig.savefig(path.parent/f'{title}.png',dpi=180); plt.close(fig)
