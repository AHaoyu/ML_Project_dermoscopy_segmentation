"""Lesion-mask preprocessing / 病变区域预处理，绝不修改 GT。"""
import cv2
import numpy as np


def lesion_roi(image, lesion, enabled, mode, margin, box_margin):
    """Return RGB and image-derived prompt box / 返回 RGB 和自动生成的框。"""
    h, w = image.shape[:2]
    full_box = np.array([0, 0, w - 1, h - 1], dtype=np.float32)
    if not enabled:
        return image, full_box
    if lesion is None:
        raise ValueError('DermoSegDiff enabled but lesion mask missing')
    if not lesion.any():
        # Empty prediction fallback: don't discard the entire image / 空预测时保留整图
        return image, full_box
    if margin:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*margin+1, 2*margin+1))
        lesion = cv2.dilate(lesion.astype(np.uint8), kernel) > 0
    ys, xs = np.where(lesion)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    dx = max(1, x1-x0+1) * box_margin
    dy = max(1, y1-y0+1) * box_margin
    box = np.array([max(0,x0-dx), max(0,y0-dy), min(w-1,x1+dx), min(h-1,y1+dy)], dtype=np.float32)
    if mode == 'mask':
        image = image * lesion[..., None]
    return image, box
