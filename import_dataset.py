"""Import existing group-safe ZIP without changing pixels / 原字节导入已修正数据集。"""
import argparse
from pathlib import Path
import zipfile
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zip',required=True,type=Path)
    parser.add_argument('--root',default='data',type=Path)
    parser.add_argument('--split-csv',default='metadata/corrected_split.csv',type=Path)
    args = parser.parse_args()
    rows = pd.read_csv(args.split_csv)
    if rows.image_id.duplicated().any() or (rows.groupby('group').new_split.nunique()>1).any():
        raise ValueError('Split CSV contains duplicate IDs or group leakage')
    if (args.root/'images').exists():
        raise FileExistsError('Back up existing data/images before import; never merge old split')
    with zipfile.ZipFile(args.zip) as archive:
        entries = {}
        for name in archive.namelist():
            path = Path(name)
            if path.suffix.lower() not in ('.jpg','.jpeg','.png','.bmp','.tif','.tiff'):
                continue
            if path.stem in entries:
                raise ValueError(f'Duplicate ZIP ID: {path.stem}')
            entries[path.stem] = name
        if set(entries) != set(rows.image_id):
            raise ValueError('ZIP and corrected_split.csv IDs do not match')
        for row in rows.itertuples(index=False):
            if row.new_split not in ('train','val','test'):
                raise ValueError('Invalid split')
            name = entries[row.image_id]
            dst = args.root/'images'/row.new_split/Path(name).name
            dst.parent.mkdir(parents=True,exist_ok=True)
            dst.write_bytes(archive.read(name))
    print(pd.crosstab(rows.new_split,rows.positive))
    print('Imported without recompressing images / 未重新压缩')


if __name__ == '__main__':
    main()
