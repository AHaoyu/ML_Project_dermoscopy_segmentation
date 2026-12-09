"""Check how much manual feature GT lies outside the predicted lesion ROI / 检查第一阶段漏掉的目标。"""
import argparse
from pathlib import Path
import csv
import numpy as np
from PIL import Image
import cv2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('data'))
    parser.add_argument('--margin',type=int,default=8)
    parser.add_argument('--split',choices=['train','val','test'],default='val')
    args = parser.parse_args()
    rows = []
    for path in sorted((args.root/'masks'/args.split).glob('*.png')):
        target = np.array(Image.open(path).convert('L')) > 0
        lesion = np.array(Image.open(args.root/'lesion_masks'/args.split/path.name).convert('L')) > 0
        if lesion.shape != target.shape:
            raise ValueError(path)
        empty = not lesion.any()
        if empty:
            lesion = np.ones_like(lesion)  # same full-image fallback as dataset
        elif args.margin:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*args.margin+1,2*args.margin+1))
            lesion = cv2.dilate(lesion.astype(np.uint8),kernel)>0
        count = int(target.sum())
        outside = int((target & ~lesion).sum())
        rows.append({'image_id':path.stem,'empty_lesion_fallback':empty,
                     'gt_pixels':count,'outside_pixels':outside,'outside_fraction':outside/count if count else None})
    if not rows:
        raise ValueError('No feature masks')
    with open(args.root/f'roi_qc_{args.split}.csv','w',newline='',encoding='utf-8') as file:
        writer = csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('Review saved. Do not tune ROI with test results / 不用测试集调参')


if __name__ == '__main__':
    main()
