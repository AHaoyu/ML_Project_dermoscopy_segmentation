import shutil
from pathlib import Path
import pandas as pd

# ====== 按需修改这几个路径 ======
IMAGES_DIR = Path(r"D:\Labs\ML\student_dermoscopy_segmentation_dataset_v1\student_dermoscopy_segmentation_dataset_v1\images")
CSV_DIR = Path(r"D:\Labs\ML")          # 三个 csv 所在的文件夹,请改成实际位置
OUT_DIR = IMAGES_DIR.parent            # train1~3 / val1~3 / test1~3 建在这里
# =================================

N_MEMBERS = 3
SEED = 42                              # 固定随机种子,保证每次分配结果一致
EXTS = {".jpg", ".jpeg", ".png"}

index = {p.stem: p for p in IMAGES_DIR.iterdir() if p.suffix.lower() in EXTS}

assignments = []   # 记录每张图分给了谁,方便之后查

for split in ["train", "val", "test"]:
    df = pd.read_csv(CSV_DIR / f"{split}_ids.csv", encoding="utf-8-sig")
    pos = df[df["binary_label"] == 1].copy()

    # 先随机打乱,再按 class_label 稳定排序,然后轮流分配(1,2,3,1,2,3...)
    # 这样每个组员在 typical / atypical 里拿到的数量几乎相同
    pos = pos.sample(frac=1, random_state=SEED)
    pos = pos.sort_values("class_label", kind="stable").reset_index(drop=True)
    pos["member"] = pos.index % N_MEMBERS + 1

    for m in range(1, N_MEMBERS + 1):
        dst = OUT_DIR / f"{split}{m}"
        dst.mkdir(parents=True, exist_ok=True)

        part = pos[pos["member"] == m]
        missing = []
        for img_id in part["image_id"].str.strip():
            src = index.get(img_id)
            if src is None:
                missing.append(img_id)
                continue
            shutil.copy2(src, dst / src.name)

        print(f"[{split}{m}] {len(part) - len(missing)} 张 -> {dst}"
              f"  (typical={int((part.class_label == 'typical').sum())}, "
              f"atypical={int((part.class_label == 'atypical').sum())})")
        if missing:
            print(f"   未找到 {len(missing)} 张: {missing}")

    pos["split"] = split
    assignments.append(pos[["image_id", "split", "class_label", "member"]])

# 保存分配表
pd.concat(assignments).to_csv(OUT_DIR / "annotation_assignment.csv", index=False)
print("分配表已保存:", OUT_DIR / "annotation_assignment.csv")