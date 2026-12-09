"""Synthetic end-to-end U-Net test / 人工数据测试，不代表真实分割性能。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
import csv
import numpy as np
import pandas as pd
from PIL import Image
import torch
from losses import BCEDiceLoss
from metrics import Metrics
from models.unet import UNet
from preprocessing.roi import lesion_roi


def main():
    torch.set_num_threads(1)
    x = torch.rand(2,3,64,64)
    y = torch.zeros(2,1,64,64)
    y[0,0,10:30,10:30] = 1
    model = UNet(base=8,depth=4)
    logits = model(x)
    assert logits.shape == y.shape
    loss = BCEDiceLoss()(logits,y)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(BCEDiceLoss()(logits,torch.zeros_like(y)))
    m = Metrics()
    m.update(y,y,['p','n'])
    assert m.compute()['dice_micro'] == 1 and m.compute()['negative_empty_rate'] == 1
    im = np.ones((16,16,3),np.float32)
    lesion = np.zeros((16,16),bool)
    lesion[4:8,4:8] = True
    roi,box = lesion_roi(im,lesion,True,'mask',0,0)
    assert roi.sum() == 16*3 and list(box) == [4,4,7,7]
    source = Path(__file__).resolve().parent
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        data = folder/'data'
        metadata = folder/'metadata'
        metadata.mkdir()
        rows,labels,xml = [],[],[]
        for i,split in enumerate(('train','val','test')):
            for k in range(2):
                key = f'fake_{i}_{k}'
                rows.append({'image_id':key,'split_group_id':str(i*2+k)})
                labels.append({'image_id':key,'pigment_network__typical':k,'pigment_network__atypical':0})
                img = np.full((64,64,3),100,np.uint8)
                if k: img[12:36,12:36] = [190,90,20]
                for name,array in [('images',img),('lesion_masks',np.pad(np.ones((48,48),np.uint8)*255,8))]:
                    dst = data/name/split/f'{key}.png'
                    dst.parent.mkdir(parents=True,exist_ok=True)
                    Image.fromarray(array).save(dst)
                polygon = '<polygon label="pigment_network" points="12,12;35,12;35,35;12,35"/>' if k else ''
                xml.append(f'<image name="{key}.png" width="64" height="64">{polygon}</image>')
        pd.DataFrame(rows).to_csv(metadata/'student_manifest.csv',index=False)
        pd.DataFrame(labels).to_csv(metadata/'image_level_concept_labels.csv',index=False)
        (folder/'annotations.xml').write_text('<annotations>'+''.join(xml)+'</annotations>')
        import os
        env = dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        def run(script,*args):
            subprocess.run([sys.executable,str(source/script),*args],cwd=folder,env=env,check=True)
        run('prepare.py')
        review = pd.read_csv(data/'review_template.csv')
        review['reviewed'] = review.expected
        review.to_csv(data/'review.csv',index=False)
        run('prepare.py','--review','data/review.csv','--exports','annotations.xml')
        for roi in (False,True):
            out = 'run_roi' if roi else 'run_full'
            run('train.py','--out',out,'--device','cpu','--size','32','--base-channels','8','--batch','1','--accumulation','2','--epochs','1','--use-dermosegdiff' if roi else '--no-use-dermosegdiff')
            run('val.py','--checkpoint',out+'/best.pt','--out',out+'/val','--tune-threshold')
            run('test.py','--checkpoint',out+'/best.pt','--validation',out+'/val/validation.json','--out',out+'/test')
            assert Image.open(folder/out/'test/predictions/fake_2_1_mask.png').size == (64,64)
            assert (folder/out/'test/test_metrics.json').exists()
    print('PASS: U-Net both ROI switches, CVAT conversion, threshold validation, test, original-grid outputs.')


if __name__ == '__main__':
    main()
