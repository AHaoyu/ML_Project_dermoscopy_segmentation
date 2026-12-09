"""Audit group separation and rasterize CVAT polygons / 检查分组及转换人工标注。"""
import argparse
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd
import numpy as np
import cv2
from PIL import Image
from dataset import image_paths

SPLITS = ('train','val','test')


def audit(root, manifest, concepts, write_template=True):
    """Use metadata only for expected labels and split integrity / 不把图像级标签当作像素真值。"""
    metadata = pd.read_csv(manifest, dtype={'split_group_id':str})
    labels = pd.read_csv(concepts)
    merged = metadata.merge(labels, on='image_id', validate='one_to_one').set_index('image_id')
    rows = []
    seen = set()
    for split in SPLITS:
        for path in image_paths(root, split):
            key = path.stem
            if key in seen:
                raise ValueError(f'Duplicate image ID: {key}')
            seen.add(key)
            row = merged.loc[key]
            group = row['split_group_id']
            if pd.isna(group):
                raise ValueError(f'Missing group: {key}')
            a = row['pigment_network__typical']
            b = row['pigment_network__atypical']
            expected = 'positive' if a == 1 or b == 1 else 'negative' if a == 0 and b == 0 else 'unknown'
            rows.append({'image_id':key,'split':split,'split_group_id':group,
                         'expected':expected,'reviewed':'','file':path})
    frame = pd.DataFrame(rows)
    print(pd.crosstab(frame.split, frame.expected))
    counts = frame.groupby('split_group_id').split.nunique()
    leaks = counts[counts > 1].index.tolist()
    print('Selected groups:',len(counts))
    if leaks:
        raise ValueError(f'Group leakage: {leaks}')
    print('No group leakage')
    if write_template:
        path = root/'review_template.csv'
        if not path.exists():
            frame.drop(columns='file').to_csv(path,index=False)
        print('Review template:',path)
    return frame


def read_xml(path):
    if path.suffix.lower() == '.zip':
        with zipfile.ZipFile(path) as archive:
            entries = [n for n in archive.namelist() if Path(n).name == 'annotations.xml']
            if len(entries) != 1:
                raise ValueError(f'Expected one annotations.xml: {path}')
            return ET.fromstring(archive.read(entries[0]))
    return ET.parse(path).getroot()


def collect_annotations(exports, selected):
    annotations = {}
    for path in exports:
        for element in read_xml(path).findall('image'):
            key = Path(element.attrib['name'].replace('\\','/')).stem
            if key not in selected:
                raise ValueError(f'Unknown export image: {key}')
            if key in annotations:
                raise ValueError(f'Duplicate CVAT annotation: {key}; reconcile pilot exports first')
            annotations[key] = element
    return annotations


def rasterize(element, shape, label, key):
    """Fill each polygon separately to take their union / 逐多边形填充，重叠区域取并集。"""
    h, w = shape
    mask = np.zeros(shape, np.uint8)
    if element is None:
        return mask
    if (int(element.attrib['width']),int(element.attrib['height'])) != (w,h):
        raise ValueError(f'CVAT canvas mismatch: {key}')
    for shape_element in element:
        if shape_element.tag in ('tag','attribute'):
            continue
        if shape_element.tag != 'polygon' or shape_element.get('label') != label:
            raise ValueError(f'Unsupported shape or label: {key}, {shape_element.tag}')
        points = np.array([[float(v) for v in pair.split(',')]
                           for pair in shape_element.attrib['points'].split(';')])
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
            raise ValueError(f'Invalid polygon: {key}')
        points = np.rint(points).astype(np.int32)
        points[:,0] = points[:,0].clip(0,w-1)
        points[:,1] = points[:,1].clip(0,h-1)
        if cv2.contourArea(points) <= 0:
            raise ValueError(f'Degenerate polygon: {key}')
        cv2.fillPoly(mask,[points],255)
    return mask


def convert(root, frame, review, exports, label):
    reviewed = pd.read_csv(review,dtype=str,keep_default_na=False)
    if reviewed.image_id.duplicated().any() or set(reviewed.image_id) != set(frame.image_id):
        raise ValueError('Review file must match all selected images exactly')
    reviewed = reviewed.set_index('image_id')
    annotations = collect_annotations(exports,set(frame.image_id))
    stats = []
    for row in frame.itertuples(index=False):
        key = row.image_id
        status = reviewed.loc[key,'reviewed'].strip().lower()
        if reviewed.loc[key,'split'] != row.split or status not in ('positive','negative'):
            raise ValueError(f'Unreviewed or wrong split: {key}')
        image = np.array(Image.open(row.file).convert('RGB'))
        mask = rasterize(annotations.get(key), image.shape[:2], label, key)
        if bool(mask.any()) != (status == 'positive'):
            raise ValueError(f'Review/mask disagreement: {key}')
        if status != row.expected:
            print(f'Review override: {key} {row.expected} -> {status}')
        dst = root/'masks'/row.split/f'{key}.png'
        dst.parent.mkdir(parents=True,exist_ok=True)
        Image.fromarray(mask).save(dst)
        # QC overlay / 用于人工质检的叠加图
        foreground = mask > 0
        image[foreground] = (image[foreground]*.55 + np.array([0,255,0])*.45).astype(np.uint8)
        dst = root/'qc'/row.split/f'{key}.jpg'
        dst.parent.mkdir(parents=True,exist_ok=True)
        Image.fromarray(image).save(dst)
        stats.append({'image_id':key,'split':row.split,'reviewed':status,
                      'foreground_fraction':float(foreground.mean())})
    pd.DataFrame(stats).to_csv(root/'mask_stats.csv',index=False)
    print('Converted',len(stats),'masks')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('data'))
    parser.add_argument('--manifest',type=Path,default=Path('metadata/student_manifest.csv'))
    parser.add_argument('--concepts',type=Path,default=Path('metadata/image_level_concept_labels.csv'))
    parser.add_argument('--review',type=Path)
    parser.add_argument('--exports',nargs='+',type=Path)
    parser.add_argument('--label',default='pigment_network')
    args = parser.parse_args()
    frame = audit(args.root,args.manifest,args.concepts)
    if args.review:
        if not args.exports:
            parser.error('--review requires --exports')
        convert(args.root,frame,args.review,args.exports,args.label)


if __name__ == '__main__':
    main()
