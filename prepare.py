"""Audit existing splits and convert reviewed CVAT image polygons to binary masks."""
import argparse, csv, zipfile, xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np
import cv2
from PIL import Image

SPLITS = ('train','val','test')
EXT = {'.jpg','.jpeg','.png','.bmp','.tif','.tiff'}

def scan(root):
    rows = []
    seen = set()
    for split in SPLITS:
        folder = root/'images'/split
        if not folder.is_dir(): raise ValueError(f'Missing {folder}')
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in EXT)
        if not files: raise ValueError(f'Empty {folder}')
        for p in files:
            if p.stem in seen: raise ValueError(f'Duplicate image ID: {p.stem}')
            seen.add(p.stem)
            with Image.open(p) as im: w,h = im.size
            rows.append(dict(image_id=p.stem,split=split,file=p,width=w,height=h))
    return rows

def audit(root, manifest, concepts):
    rows = scan(root)
    m = pd.read_csv(manifest, dtype={'split_group_id':str})
    c = pd.read_csv(concepts)
    d = m.merge(c,on='image_id',validate='one_to_one').set_index('image_id')
    groups = {}; out=[]
    for r in rows:
        q=d.loc[r['image_id']]; g=q['split_group_id']
        if pd.isna(g): raise ValueError(f'Missing group: {r["image_id"]}')
        groups.setdefault(g,set()).add(r['split'])
        a,b=q['pigment_network__typical'],q['pigment_network__atypical']
        expected='positive' if a==1 or b==1 else ('negative' if a==0 and b==0 else 'unknown')
        out.append(dict(image_id=r['image_id'],split=r['split'],split_group_id=g,expected=expected,reviewed=''))
    frame=pd.DataFrame(out)
    print(pd.crosstab(frame.split,frame.expected)); print('Selected groups:',len(groups))
    leaks={g:s for g,s in groups.items() if len(s)>1}
    if leaks: raise ValueError(f'Group leakage: {leaks}')
    path=root/'review_template.csv'
    if not path.exists(): frame.to_csv(path,index=False)
    print('No group leakage. Review template:',path)
    return rows,frame

def read_xml(p):
    if p.suffix.lower()=='.zip':
        with zipfile.ZipFile(p) as z:
            names=[n for n in z.namelist() if Path(n).name=='annotations.xml']
            if len(names)!=1: raise ValueError(f'Expected one annotations.xml in {p}')
            return ET.fromstring(z.read(names[0]))
    return ET.parse(p).getroot()

def convert(root, rows, frame, review, exports, label):
    r=pd.read_csv(review,dtype=str,keep_default_na=False)
    if r.image_id.duplicated().any(): raise ValueError('Duplicate review ID')
    if set(r.image_id)!=set(frame.image_id): raise ValueError('Review IDs do not match selected images')
    r=r.set_index('image_id'); expected=frame.set_index('image_id'); selected={x['image_id'] for x in rows}
    annotations={}
    for path in exports:
        for el in read_xml(path).findall('image'):
            key=Path(el.attrib['name'].replace('\\','/')).stem
            if key not in selected: raise ValueError(f'Unknown export image: {key}')
            if key in annotations: raise ValueError(f'Duplicate exported image: {key}; reconcile first')
            annotations[key]=el
    counts=Counter(); stats=[]
    for x in rows:
        key=x['image_id']; status=r.loc[key,'reviewed'].strip().lower()
        if r.loc[key,'split']!=x['split']: raise ValueError(f'Review split mismatch: {key}')
        if status not in {'positive','negative'}: raise ValueError(f'Unreviewed image: {key}')
        if status!=expected.loc[key,'expected']: print(f'REVIEW OVERRIDE {key}: {expected.loc[key,"expected"]} -> {status}')
        w,h=x['width'],x['height']; mask=np.zeros((h,w),np.uint8)
        el=annotations.get(key)
        if el is not None:
            if (int(el.attrib['width']),int(el.attrib['height']))!=(w,h): raise ValueError(f'Coordinate size mismatch: {key}')
            for shape in el:
                if shape.tag in {'tag','attribute'}: continue
                if shape.tag!='polygon' or shape.get('label')!=label:
                    raise ValueError(f'Unsupported shape or label: {key} {shape.tag} {shape.get("label")}')
                pts=np.array([[float(v) for v in pair.split(',')] for pair in shape.attrib['points'].split(';')])
                if pts.shape[0]<3 or not np.isfinite(pts).all(): raise ValueError(f'Invalid polygon: {key}')
                pts=np.rint(pts).astype(np.int32); pts[:,0]=np.clip(pts[:,0],0,w-1); pts[:,1]=np.clip(pts[:,1],0,h-1)
                cv2.fillPoly(mask,[pts],255)
        if bool(mask.any())!=(status=='positive'): raise ValueError(f'Review/mask disagreement: {key}')
        dst=root/'masks'/x['split']/f'{key}.png'; dst.parent.mkdir(parents=True,exist_ok=True)
        Image.fromarray(mask).save(dst)
        im=np.asarray(Image.open(x['file']).convert('RGB')).copy(); fg=mask>0
        im[fg]=(im[fg]*.55+np.array([0,255,0])*.45).astype(np.uint8)
        dst=root/'qc'/x['split']/f'{key}.jpg'; dst.parent.mkdir(parents=True,exist_ok=True); Image.fromarray(im).save(dst)
        counts[x['split'],status]+=1; stats.append(dict(image_id=key,split=x['split'],reviewed=status,foreground_fraction=float(fg.mean())))
    pd.DataFrame(stats).to_csv(root/'mask_stats.csv',index=False)
    print('Converted:',dict(counts)); print('Review overlays in',root/'qc')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); p.add_argument('--manifest',type=Path,required=True); p.add_argument('--concepts',type=Path,required=True); p.add_argument('--review',type=Path); p.add_argument('--exports',nargs='+',type=Path); p.add_argument('--label',default='pigment_network'); a=p.parse_args()
    rows,frame=audit(a.root,a.manifest,a.concepts)
    if a.review:
        if not a.exports: p.error('--review needs --exports')
        convert(a.root,rows,frame,a.review,a.exports,a.label)
