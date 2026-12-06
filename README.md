# Pigment Network Segmentation — PyTorch baseline

This package is a student-project baseline, not a clinical system. No original dermoscopy images are included. Keep data local and follow the course data-use restrictions. Python 3.10+ and PyTorch 2.4+ recommended; install a CUDA-enabled PyTorch build suitable for your GPU from https://pytorch.org/get-started/locally/ before installing remaining requirements.

## Data layout

```
pigment_unet/
  prepare.py, dataset.py, model.py, losses.py, metrics.py, engine.py
  train.py, val.py, test.py, plot.py
  metadata/student_manifest.csv
  metadata/image_level_concept_labels.csv
  exports/person1.zip
  exports/person2.zip
  exports/person3.zip
  data/images/train/DERM_....jpg
  data/images/val/DERM_....jpg
  data/images/test/DERM_....jpg
```

Images must have unique original ID stems and be exactly the same files (dimensions, orientation, content) as the CVAT annotation images. For preprocessed 1024 square images, use those files, not originals. If original rectangular images were annotated, the Dataset letterboxes images/masks jointly. Padding is included as background in this baseline. If reliable valid-image masks are available, consider excluding padding in a separate experiment. Do not mix preprocessing conventions. Preserve high-resolution originals separately.

CVAT: one label `pigment_network`, Polygon/Shape mode, one polygon per contiguous feature region, no holes/cutout labels, tags allowed but ignored. Export each final reviewed task as **CVAT for images 1.1** XML or ZIP; reconcile repeated pilot annotations separately before conversion. Do not export the same image from multiple tasks. No need to upload negative images to CVAT if independently reviewed; if exported they must have no target polygons. Never treat missing positive annotations as negatives.

## Run (Windows PowerShell, one command per line)

```
python -m pip install -r requirements.txt
python prepare.py --root data --manifest metadata/student_manifest.csv --concepts metadata/image_level_concept_labels.csv
```

The audit stops for duplicate image IDs, missing metadata or group leakage. Inspect class counts in all splits. Copy `data/review_template.csv` to `data/review.csv`; fill `reviewed` with `positive` or `negative` only after visually reviewing each selected image and its final annotation. `expected` is the original image-level label, not a verified mask. Resolve unclear images before running conversion. If excluding images, remove them from selected split folders and regenerate the template; never change the test set based on predictions. Keep a log of discrepancies and exclusions. Ensure both positive and negative in every split.

```
python prepare.py --root data --manifest metadata/student_manifest.csv --concepts metadata/image_level_concept_labels.csv --review data/review.csv --exports exports/person1.zip exports/person2.zip exports/person3.zip
```

Inspect `data/qc/` overlays and `data/mask_stats.csv`. Generated masks in `data/masks/{train,val,test}/` are 0/255 PNG. Do not edit them independently of CVAT. Test QC is for annotation correctness only, before training, not model selection. Remove stale files if rerunning a changed dataset.

```
python train.py --root data --out runs/baseline --size 1024 --base 16 --batch 2 --epochs 100 --lr 0.0003
python plot.py --history runs/baseline/history.csv
python val.py --root data --checkpoint runs/baseline/best.pt --out runs/baseline/val --tune-threshold
```

If CUDA OOM, reduce batch to 1, use base 8 or reduce input size; keep validation/test preprocessing identical. Use `--workers 0` on Windows initially. GroupNorm avoids small-batch BatchNorm instability. Training uses AMP on CUDA, AdamW, scheduler and early stopping by validation micro Dice at 0.5. BCE is applied to all images and Dice to positive masks only; all-negative batches use full BCE. `--bce-weight 1` is a BCE-only ablation. `--pos-weight 1` default. Training-only augmentation includes paired flips/rot90 and mild intensity jitter. Validation threshold search uses 0.20–0.80 in steps of 0.05. Report the chosen threshold and validation selection criterion. Use the same fixed splits across experiments. `train.py` never loads the test set. For baseline ablations, use new output directories and compare only validation metrics; freeze configuration before test.

```
python test.py --root data --checkpoint runs/baseline/best.pt --validation runs/baseline/val/validation.json --out runs/baseline/test
```

Test checks the validation checkpoint hash, then reports pixel micro Dice/IoU, positive-only macro Dice/IoU, precision, recall, specificity, accuracy, negative-image false-positive pixel fraction, exact empty prediction rate, model parameter count and model-only batch=1 inference latency. Exact empty rate is intentionally strict. Undefined ratios are null. Masks and side-by-side image/GT/prediction overlays are saved. Latency excludes decoding, CPU preprocessing and disk I/O. GPU memory value is peak allocated memory during the inference benchmark, not training memory. Metrics computed at the model input resolution (including padded background); report this limitation and use a consistent evaluation grid when comparing different resolutions, preferably map predictions back to the common annotated 1024 grid for final cross-resolution comparison. This code reports native input-grid metrics, not common-grid metrics.

For fair experiments, change one setting at a time; repeat promising runs across 3 seeds if resources allow. Never select thresholds/hyperparameters by test scores. Small test sample and uncertain human annotations limit interpretation. No real dataset training was performed here; smoke-tested on synthetic inputs only.
