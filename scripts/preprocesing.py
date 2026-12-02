"""
Letterbox preprocessing for a folder of images.
Keeps aspect ratio: resize the long side to TARGET, then pad the short side
with black so every output is TARGET x TARGET. Output files are PNG and keep
the original file name stem (e.g. DERM_176012.jpg -> DERM_176012.png).

If RECURSIVE is True, sub-folders are processed too and the folder structure
is kept (e.g. INPUT_DIR/train1/x.jpg -> OUTPUT_DIR/train1/x.png).
"""
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps

INPUT_DIR = Path(r"D:\Labs\ML\student_dermoscopy_segmentation_dataset_v1\student_dermoscopy_segmentation_dataset_v1\train1")
OUTPUT_DIR = Path(r"D:\Labs\ML\student_dermoscopy_segmentation_dataset_v1\preprocessed\train1")
RECURSIVE = False
TARGET = 512
# ======================

PAD_COLOR = (0, 0, 0)
EXTS = {".jpg", ".jpeg", ".png"}


def letterbox(img: Image.Image, target: int):
    w, h = img.size
    scale = target / max(w, h)
    nw, nh = min(target, round(w * scale)), min(target, round(h * scale))
    resized = img.resize((nw, nh), Image.LANCZOS)

    canvas = Image.new("RGB", (target, target), PAD_COLOR)
    left, top = (target - nw) // 2, (target - nh) // 2
    canvas.paste(resized, (left, top))
    return canvas, dict(orig_w=w, orig_h=h, new_w=nw, new_h=nh,
                        scale=scale, pad_left=left, pad_top=top)


def main():
    pattern = "**/*" if RECURSIVE else "*"
    files = sorted(p for p in INPUT_DIR.glob(pattern)
                   if p.is_file() and p.suffix.lower() in EXTS)
    if not files:
        print(f"No images found in {INPUT_DIR}")
        return

    records = []
    for src in files:
        rel_dir = src.parent.relative_to(INPUT_DIR)
        dst_dir = OUTPUT_DIR / rel_dir
        dst_dir.mkdir(parents=True, exist_ok=True)

        img = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
        out, info = letterbox(img, TARGET)
        out.save(dst_dir / f"{src.stem}.png")      # PNG: lossless
        records.append(dict(image_id=src.stem, folder=str(rel_dir), **info))

    meta = pd.DataFrame(records)
    meta.to_csv(OUTPUT_DIR / "preprocess_metadata.csv", index=False)
    print(f"Done: {len(meta)} images -> {OUTPUT_DIR}")
    print(meta.groupby(["orig_w", "orig_h"]).size().sort_values(ascending=False))


if __name__ == "__main__":
    main()