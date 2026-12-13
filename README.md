# Pigment Network Segmentation v2 | 色素网络分割项目

UdG Machine Learning project. Three feature models share one dataset, loss, optimizer loop and evaluation protocol. / 三种模型共享数据、损失、训练、评价，便于控制变量实验。

## 0. What changed / 新旧版区别
- Readable, bilingual modules; explicit U-Net encoder, bottleneck, skip connections and decoder. / 清晰的中英注释，U-Net 自行实现。
- DermoSegDiff is a frozen, offline first-stage lesion segmentation model. The switch is `--use-dermosegdiff` / `--no-use-dermosegdiff`. It loads real cached masks, never fabricates a mask from CVAT GT. / 开启时读取真实病变预测，缺失文件直接报错。
- Three second-stage models: U-Net, SegFormer and MedSAM ViT-B (fine-tuned for pigment network). All produce one logit channel. / 统一单通道输出。
- Evaluation on the unchanged CVAT canvas, even when training input is 512 or 768. / 公平比较不同输入分辨率。
- No feature GT prompt in MedSAM, even during training. / MedSAM 的提示框只来自病变预测或整图，不从人工特征 mask 提取。
- Metadata includes the previously corrected split (300 images, 220/40/40). Images and pretrained weights are NOT bundled. / 不附图像、权重；保留原始 metadata。

## 1. Directory / 项目结构
```
config.py                       # All feature-stage tunables / 第二阶段全部超参数
configs/                        # Three experiment presets / 三份预设
models/unet.py                  # DoubleConv, UNet
models/segformer.py             # Hugging Face model adapter
models/medsam.py                # Image/prompt encoders, mask decoder
models/__init__.py              # Model factory
preprocessing/dermosegdiff_inference.py # Official checkpoint inference / 官方模型适配
preprocessing/roi.py            # Mask multiplication or MedSAM box prior
preprocessing/check_roi.py      # GT coverage diagnostic, default validation
import_dataset.py               # Flatten group-safe ZIP using corrected split
prepare.py                      # Group audit, CVAT polygons → PNG, QC
dataset.py                     # Dataset and augmentation
losses.py                       # BCE + positive-only Dice
metrics.py                      # Pixel-level metrics
engine.py                       # Forward, backward, validation loops
train.py / val.py / test.py      # Entry points
plot.py                         # Curves
utils.py                        # Seed, checkpoints, JSON/CSV
metadata/                       # Original CSVs, corrected_split.csv
```

## 2. Install / 安装
Run commands from this project directory in PyCharm Terminal, not Python Console. / 在项目根目录执行。
Use your existing `pigment_unet` Conda environment. Python 3.11, CUDA-enabled PyTorch 2.4+ recommended; tested here on CPU PyTorch 2.10. Install GPU PyTorch from https://pytorch.org/get-started/locally/ first. Do not reinstall CPU torch via requirements.
```
conda activate pigment_unet
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```
For SegFormer: `python -m pip install -r requirements-segformer.txt`.
For MedSAM: `python -m pip install -r requirements-medsam.txt` and ensure matching torchvision is installed. Download **medsam_vit_b.pth** from the official https://github.com/bowang-lab/MedSAM (not regular SAM weights), save under `weights/medsam_vit_b.pth`. SegFormer downloads its checkpoint on the first training run. If using a local checkpoint, set `--segformer-checkpoint` to its folder. Do not install a conflicting torch version. / 两个预训练模型需要外部依赖和权重。

## 3. Prepare the real dataset / 数据准备
If you already have correct `data/images/{train,val,test}`, keep it; otherwise copy the previously supplied `group_safe_dataset.zip` to the project root and run:
```
python import_dataset.py --zip group_safe_dataset.zip
python prepare.py --root data
```
If old images exist, back them up first. The importer refuses to merge old splits. `prepare.py` checks duplicate image IDs, missing metadata and group leakage; expect 110+110 train, 20+20 val, 20+20 test.
Fill `data/review_template.csv` reviewed column with `positive` or `negative` only after review; save as `data/review.csv`. Positive images must have non-empty polygons; negative images must not have a feature polygon. Image-level CSV zero means not reported, not automatically a verified empty mask.
Export all completed CVAT tasks as **CVAT for images 1.1** XML or ZIP. Keep filename and image geometry unchanged. Put in `exports/` and run:
```
python prepare.py --root data --review data/review.csv --exports exports/person1.zip exports/person2.zip exports/person3.zip
```
If you already generated correct masks, you may reuse them; use the same new split for images and masks. The expected directory structure:
```
data/
  images/{train,val,test}/DERM_xxx.jpg
  masks/{train,val,test}/DERM_xxx.png         # manual feature GT (0/255)
  lesion_masks/{train,val,test}/DERM_xxx.png  # DermoSegDiff output (0/255)
  qc/{train,val,test}/DERM_xxx.jpg
```
The existing 1024 square CVAT images are the reference; this version does not support non-square CVAT canvases. No additional letterbox is applied. Existing black padding is included as background in loss and evaluation (no valid-region mask). / 保留原标注坐标系，黑边目前仍计入背景。

## 4. DermoSegDiff / 第一阶段
Official repo: https://github.com/xmindflow/DermoSegDiff ; paper https://arxiv.org/abs/2308.02959 . The adapter uses the upstream model class, `ForwardSchedule`, EMA loading and `reverse.reverse_process.sample`; not a substitute U-Net. / 直接调用官方实现。
1. Clone the official repository, download DermoSegDiff-A (ISIC2018) or B (PH2) checkpoint via official README, choose the exact matching YAML in its `configs/` directory. Do not change architecture or training diffusion schedule when loading weights.
2. Use a separate Conda environment (prefer WSL2/Linux because upstream officially specifies Ubuntu). Upstream lists torch 2.0.1, torchvision 0.15.2, einops 0.6.1, ema_pytorch 0.2.3, numpy 1.24.4, Pillow 10, scipy, scikit-image, PyYAML, matplotlib, termcolor, tqdm, OpenCV. Install the upstream requirements plus `albumentations` if required by imports. Modern Python/torch may need compatibility adjustments; do not overwrite your working feature-model environment. Upstream recommends 12GB GPU; your RTX 4060 8GB may OOM even at batch 1. CPU is supported by this adapter as an option but can be very slow. Use trusted official checkpoints only: the upstream checkpoint is loaded with `weights_only=False`.
3. Run this project’s script directly from its root using that separate environment. Replace ALL three example paths with actual files (no claim these are upstream filenames):
```
python preprocessing/dermosegdiff_inference.py --repo path/to/DermoSegDiff --config path/to/matching.yaml --checkpoint path/to/official.pt --root data --device cuda --ensemble 1
```
This generates 300 masks once, without feature ground truth. Cache is reused on subsequent runs; `--overwrite` clears prior cached masks and regenerates. If GPU OOM, try `--device cpu`, another GPU, or a supported smaller official checkpoint, not changing channels of the same pretrained network. Default diffusion threshold 0 matches official `testing.py`. Output channel count is derived from lesion + configured boundary-mask/distance channels as official dataset does; `--out-channels` is only for matching an alternate checkpoint, not routine tuning. Check actual model config if dimensions fail. Inference uses original padded images; a distribution shift relative to original model training is possible.
4. Check coverage on TRAIN/VAL, NOT test for tuning:
```
python -m preprocessing.check_roi --root data --split val --margin 8
```
This diagnostic uses CVAT-canvas pixels; `--roi-margin` during training uses model-input pixels, so scale if comparing 512 vs 1024. Do not trim the human feature GT to match the predicted lesion. If the lesion prediction is entirely empty, the pipeline uses the full image and full box as a documented fallback. Missing lesion mask causes error, not fallback.
5. The switch is applied consistently to train/val/test via the saved config. `--roi-mode mask` zeros pixels outside the (optionally dilated) lesion. For MedSAM `--roi-mode prior` keeps RGB and uses lesion box only. `--no-use-dermosegdiff` uses unmodified RGB and full-image box. No hard output clipping: the target remains original and model can still predict outside ROI. / 第一阶段只改变输入，不篡改标签。

## 5. Train / 训练
```
python train.py --config configs/unet.json --out runs/unet_full --no-use-dermosegdiff
python train.py --config configs/unet.json --out runs/unet_roi --use-dermosegdiff
python train.py --config configs/segformer.json --out runs/segformer_roi --use-dermosegdiff --size 1024
python train.py --config configs/medsam.json --out runs/medsam_roi --use-dermosegdiff
```
Each command is a separate experiment. `--config` is optional, all switches in `config.py` are available on CLI; `python train.py --help` lists them. Explicit CLI values override JSON presets. Save separate run directories. U-Net defaults to 1024/batch2, try `--batch 1 --accumulation 2` on OOM. SegFormer defaults to 768/batch1/accumulation2, try 512 or 1024. MedSAM ViT-B requires 1024 and defaults to frozen image/prompt encoders, trainable mask decoder, batch1. The original model is prompt-based: our experimental adaptation trains it with the same automatically available lesion/full image box on positive and negative samples, targets the union of pigment regions rather than an individual object; performance is not guaranteed. If memory allows, try `--no-medsam-freeze-encoder` with smaller LR (may not fit 8GB). Do not use manual feature boxes at validation/test.

## 6. Loss / 损失
`BCEWithLogits` computed on all images, positive-only Soft Dice. Mixed batch uses alpha*BCE + (1-alpha)*DiceLoss. All-negative batch uses BCE. This matches the earlier explanation; effective weighting varies by batch composition. Gradient accumulation averages microbatch loss weighted by sample count, not exactly the same as computing positive-only Dice across a larger single batch. / 与前版定义一致，累积梯度并非严格等价于大 batch 的混合损失。

## 7. Hyperparameters / 超参数
| parameter / 参数 | U-Net | SegFormer | MedSAM | Tune / 调参 |
|---|---:|---:|---:|---|
| `size` | 1024 | 768 | 1024 fixed | 512/768/1024 for first two |
| `batch` | 2 | 1 | 1 | 1/2/4 if memory permits |
| `accumulation` | 1 | 2 | 2 | 1/2/4 |
| `lr` | 3e-4 | 6e-5 | 1e-4 | 0.3x/1x/3x |
| `epochs` | 100 | 100 | 50 | early stopping |
| `weight_decay` | 1e-4 | 1e-4 | 1e-4 | 0/1e-5/1e-4/1e-3 |
| `bce_weight` | .5 | .5 | .5 | 1 (BCE only), .3/.5/.7 |
| `pos_weight` | 1 | 1 | 1 | 1/3/5; monitor FP |
| `patience` | 15 | 15 | 15 | 10/15/20 |
| `scheduler_patience` / factor | 5 / .5 | same | same | 3/5, .2/.5 |
| `augment` | true | true | true | on/off; brightness/contrast .05/.1 |
| `roi_margin` | 8 | 8 | 8 | 0/8/16 pixels at input scale |
| `threshold` | .5 | .5 | .5 | .2–.8 validation sweep |
| `base_channels`, `depth`, `groups`, `dropout` | 16/4/8/0 | — | — | 8/16/32, 3/4, groups divide width, 0/.1/.2 |
| `segformer_variant` | — | b0 | — | b0/b1/b2…; matching checkpoint required |
| `segformer_pretrained` / `segformer_freeze_encoder` | — | true/false | — | transfer learning ablation |
| `segformer_decoder_dropout` | — | .1 | — | 0/.1/.2 |
| `medsam_freeze_encoder` / `medsam_box_margin` | — | — | true/.1 | freeze on/off; .05/.1/.2 |
| DermoSegDiff `ensemble`, `threshold`, `seed` | separate script | same | same | 1/3/5; raw threshold default 0; record seed |

DermoSegDiff architecture and diffusion schedule are fixed by checkpoint; do not tune them casually. / 第一阶段架构、步数与权重匹配，不作为普通超参数随意修改。

## 8. Validation, test and plots / 验证测试绘图
```
python val.py --checkpoint runs/unet_roi/best.pt --out runs/unet_roi/val --tune-threshold
python test.py --checkpoint runs/unet_roi/best.pt --validation runs/unet_roi/val/validation.json --out runs/unet_roi/test
python plot.py --history runs/unet_roi/history.csv
```
Replace run folder for other models. Best checkpoint chosen by validation micro Dice at the initial threshold. Validation threshold search records checkpoint SHA256; test rejects mismatched validation file. Predictions are resized as probabilities to original CVAT canvas then thresholded. Loss is computed at model input resolution. Metrics: micro Dice/IoU, positive-only macro Dice/IoU, precision, recall, specificity, accuracy, negative FP fraction, negative empty rate, counts. Empty-empty per-image Dice is undefined (blank), not artificially set to 1. Test outputs original/GT/prediction overlays, mask PNGs, per-image CSV, metrics JSON, parameter count and model-only forward timing (includes cold start; excludes DermoSegDiff, I/O, preprocessing). Peak GPU allocated memory is eval peak, not training peak. For fair timing use same device, AMP, resolution and warm-up protocol if reporting benchmark. Report DermoSegDiff cache time separately.

## 9. Experimental protocol / 实验设计
Use the same split and same CVAT annotations. Start with U-Net full vs U-Net ROI, then compare SegFormer and MedSAM with ROI. Use validation to select hyperparameters, freeze choices before independent testing. For strict controlled model comparison use same resolution, loss, augmentation, ROI mode where applicable; presets are practical starting points, not an already fair benchmark. MedSAM prior-only differs from hard mask, so record prompt strategy. Pretrained ISIC data may overlap your dataset; verify source IDs before claiming strict independence. Do not pick best model based on test. Report failures and possible annotation ambiguity. No clinical validation claims.

## 10. Verification / 检查
See `smoke_test.py` and `verification.txt`. No real training masks or model checkpoints were supplied in this task. The U-Net CPU synthetic test and actual corrected-split audit are separate from external model validation; pretrained DermoSegDiff, SegFormer and MedSAM require weights/dependencies and local GPU testing. / 不把模拟测试当作真实实验性能。


ResNet18 U-Net Extension for v2
This extension is designed for the original pigment_network_v2 project. Back up config.py and models/__init__.py before extracting the archive into the project root directory containing train.py. If you have already modified these two files, merge the changes manually. Place unet_pretrained.py in the project root directory.

The original v2 training, validation, testing, and data processing pipelines remain unchanged.
1. Installation and Training
Use the existing CUDA-enabled PyTorch environment and the prepared pigment network segmentation dataset with a 220/40/40 train/validation/test split.

After installing the dependencies, each experiment can be executed independently. Loading ImageNet pretrained weights for the first time requires an internet connection or locally cached weights. The package does not include datasets or model weights.

conda activate pigment_unet
python -m pip install -r requirements-unet-pretrained.txt
python train.py --config configs/r18_a2.json
python train.py --config configs/r18_a3.json

Both A2 and A3 are independently trained from epoch 1, with all encoder and decoder parameters trainable.
- A2 uses an ImageNet-pretrained encoder.
- A3 uses random initialization for the entire network.
Both experiments apply identical ImageNet input normalization.

A new output directory can be specified using --out runs/another_name.

Each configuration is derived from the corresponding original experiment's config.json, with only two modifications:
- Removal of the cache_inputs parameter, which is unsupported in v2.
- Assignment of a new output directory.
Use the configuration files provided in this package, as the original configurations and checkpoints from the latest implementation contain additional fields that are incompatible with v2.

2. Experiment Configurations
| Configuration file | Encoder initialization | Frozen encoder | Max epochs | LR | pos_weight | Actual epochs (original run) |
|---|---|---|---:|---:|---:|---:|
| r18_s2_000.json | ImageNet | No | 19 | 6e-05 | 3.0 | 19 |
| r18_s2_001.json | ImageNet | Yes | 19 | 6e-05 | 3.0 | 19 |
| r18_s2_002.json | ImageNet | No | 19 | 5.22669615685185e-05 | 1.0 | 12 |
| r18_s2_003.json | ImageNet | No | 19 | 1.0629965824084667e-05 | 5.0 | 10 |
| r18_s2_004.json | ImageNet | No | 19 | 0.0002616361612477895 | 3.0 | 10 |
| r18_s2_005.json | ImageNet | Yes | 19 | 5.995705842085312e-05 | 10.0 | 10 |
| r18_s2_random.json | Random | No | 19 | 6e-05 | 3.0 | 19 |
| r18_a2.json | ImageNet | No | 80 | 6e-05 | 3.0 | 27 |
| r18_a3.json | Random | No | 80 | 6e-05 | 3.0 | 66 |

3. Validation and Model Selection
The v2 implementation does not support training resumption from last.pt. The best-performing model is saved as best.pt based on the highest validation micro Dice score at a fixed probability threshold of 0.50.

Standard validation can be performed using the following command.
python val.py --checkpoint runs/v2_r18_a2/best.pt --out runs/v2_r18_a2/val

Adding --tune-threshold enables the original v2 coarse-grid threshold search over the range of 0.20 to 0.80, with a step size of 0.05.
python val.py --checkpoint runs/v2_r18_a2/best.pt --out runs/v2_r18_a2/val --tune-threshold

4. Reproducibility
This extension preserves the original v2 training and evaluation framework. The fine-grained threshold search with a step size of 0.01 and the sensitivity analysis used in the final experiments are not included.

Numerical results may vary slightly across independent training runs.