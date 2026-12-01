import pandas as pd, numpy as np

ROOT = "data/student_dermoscopy_segmentation_dataset_v1"
SEED = 42
N_PILOT, N_DEV, N_TEST = 20, 120, 30

labels = pd.read_csv(f"{ROOT}/metadata/image_level_concept_labels.csv")
manifest = pd.read_csv(f"{ROOT}/metadata/student_manifest.csv")
print(manifest.columns.tolist())   # 先确认列名，下面假设有 image_id 和 split_group_id

cols = ["pigment_network__typical", "pigment_network__atypical"]
pos = labels[(labels[cols] == 1).any(axis=1)]
print("positives:", len(pos))      # 文档给出的数字是 1256

df = pos.merge(manifest, on="image_id", how="inner")
print("groups:", df["split_group_id"].nunique())

rng = np.random.default_rng(SEED)
one_per_group = (df.sample(frac=1, random_state=SEED)
                   .drop_duplicates("split_group_id"))
n_total = N_PILOT + N_DEV + N_TEST
assert len(one_per_group) >= n_total, "分组数不足，需要改用分组划分"

chosen = one_per_group.sample(n=n_total, random_state=SEED)
ids = chosen["image_id"].tolist()
splits = {
    "pilot": ids[:N_PILOT],
    "dev":   ids[N_PILOT:N_PILOT + N_DEV],
    "test":  ids[N_PILOT + N_DEV:],
}
for name, lst in splits.items():
    with open(f"splits/{name}.txt", "w") as f:
        f.write("\n".join(lst))

# 看一下 typical / atypical 的分布是否合理
print(chosen[cols].sum())