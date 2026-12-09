"""Read aligned images, feature masks and optional lesion masks / 读取配准数据。"""
from pathlib import Path
import random
import numpy as np
import cv2
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from preprocessing.roi import lesion_roi

EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def image_paths(root, split):
    files = sorted(p for p in (Path(root)/'images'/split).glob('*') if p.suffix.lower() in EXT)
    if not files:
        raise ValueError(f'No images in {split}')
    if len({p.stem for p in files}) != len(files):
        raise ValueError(f'Duplicate image ID in {split}')
    return files


def binary_mask(path, shape):
    if not path.is_file():
        raise FileNotFoundError(path)
    mask = np.array(Image.open(path).convert('L'))
    if mask.shape != shape or not np.isin(mask, [0, 255]).all():
        raise ValueError(f'Invalid size or nonbinary mask: {path}')
    return mask > 0


class SegDataset(Dataset):
    def __init__(self, cfg, split):
        self.cfg = cfg
        self.root = Path(cfg.root)
        self.split = split
        self.augment = cfg.augment and split == 'train'
        self.files = image_paths(self.root, split)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.files[index]
        image = np.array(Image.open(path).convert('RGB'))
        h, w = image.shape[:2]
        # Existing CVAT image canvas is the reference grid / CVAT 图像为评价坐标系
        if h != w:
            raise ValueError(f'Use the original square CVAT canvas: {path}')
        target = binary_mask(self.root/'masks'/self.split/f'{path.stem}.png', (h,w))
        lesion = None
        if self.cfg.use_dermosegdiff:
            lesion = binary_mask(self.root/'lesion_masks'/self.split/f'{path.stem}.png', (h,w))

        # Train and validation always keep original GT / 绝不裁掉人工标签
        original = image.copy()
        original_target = target.copy()
        size = self.cfg.size
        interpolation = cv2.INTER_AREA if size < h else cv2.INTER_LINEAR
        image = cv2.resize(image, (size,size), interpolation=interpolation)
        target = cv2.resize(target.astype(np.uint8), (size,size), interpolation=cv2.INTER_NEAREST) > 0
        if lesion is not None:
            lesion = cv2.resize(lesion.astype(np.uint8), (size,size), interpolation=cv2.INTER_NEAREST) > 0

        # Apply identical geometry to RGB, GT and lesion / 几何增强同步
        arrays = [image, target, lesion]
        if self.augment:
            for axis in (0, 1):
                if random.random() < self.cfg.flip_probability:
                    arrays = [np.flip(a, axis) if a is not None else None for a in arrays]
            if self.cfg.rotate90:
                k = random.randrange(4)
                arrays = [np.rot90(a, k) if a is not None else None for a in arrays]
        image, target, lesion = arrays
        image = image.astype(np.float32) / 255.0
        if self.augment:
            brightness = random.uniform(1-self.cfg.brightness, 1+self.cfg.brightness)
            contrast = random.uniform(1-self.cfg.contrast, 1+self.cfg.contrast)
            image = np.clip((image - .5) * contrast + .5, 0, 1)
            image = np.clip(image * brightness, 0, 1)

        # ROI masking and prompt are calculated after augmentation / 增强后生成 ROI 与框
        image, box = lesion_roi(image, lesion, self.cfg.use_dermosegdiff,
                                self.cfg.roi_mode, self.cfg.roi_margin, self.cfg.medsam_box_margin)
        item = {
            'image': torch.from_numpy(np.ascontiguousarray(image.transpose(2,0,1))),
            'mask': torch.from_numpy(np.ascontiguousarray(target[None], dtype=np.float32)),
            'box': torch.from_numpy(box),
            'id': path.stem,
        }
        if self.split != 'train':
            item['original'] = torch.from_numpy(original)
            item['original_mask'] = torch.from_numpy(original_target[None])
        return item


def make_loader(cfg, split):
    generator = torch.Generator().manual_seed(cfg.seed)
    return DataLoader(SegDataset(cfg, split), batch_size=cfg.batch if split == 'train' else 1,
                      shuffle=split == 'train', num_workers=cfg.workers,
                      pin_memory=torch.cuda.is_available(), generator=generator)
