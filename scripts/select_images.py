import csv
import shutil
from pathlib import Path

# ====== 按需修改这几个路径 ======
IMAGES_DIR = Path(r"D:\Labs\ML\student_dermoscopy_segmentation_dataset_v1\student_dermoscopy_segmentation_dataset_v1\images")
CSV_DIR = Path(r"D:\Labs\ML\ML_project")          # 三个 csv 所在的文件夹,请改成实际位置
OUT_DIR = IMAGES_DIR.parent            # train/val/test 建在 images 的同级目录
# =================================

EXTS = [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]

# 建立 {文件名(无扩展名): 完整路径} 的索引,避免对每个 id 反复查磁盘
index = {p.stem: p for p in IMAGES_DIR.iterdir() if p.suffix in EXTS}

splits = {
    "train": CSV_DIR / "train_ids.csv",
    "val": CSV_DIR / "val_ids.csv",
    "test": CSV_DIR / "test_ids.csv",
}

for split_name, csv_path in splits.items():
    dst_dir = OUT_DIR / split_name
    dst_dir.mkdir(parents=True, exist_ok=True)   # 不存在就新建

    copied, missing = 0, []
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            img_id = row["image_id"].strip()
            src = index.get(img_id)
            if src is None:
                missing.append(img_id)
                continue
            shutil.copy2(src, dst_dir / src.name)   # copy2 会保留修改时间等元数据
            copied += 1

    print(f"[{split_name}] 复制 {copied} 张 -> {dst_dir}")
    if missing:
        print(f"[{split_name}] 未找到 {len(missing)} 张: {missing[:10]}{' ...' if len(missing) > 10 else ''}")