# Oral Disease Classification with Deep Learning

Six-class classification of intra-oral photographs: **Calculus, Caries, Gingivitis, Hypodontia,
Mouth Ulcer, Tooth Discoloration**. We use the Kaggle
[Oral Diseases](https://www.kaggle.com/datasets/salmansajid05/oral-diseases) dataset.

The main point of the project is that **this dataset leaks**. It ships with offline-augmented copies
of every photo, plus thousands of byte-identical files. If you split it at random, every test image
has a near-copy in the training set. We build a leakage-free, group-based split. Then we benchmark a
CNN trained from scratch against four ImageNet-pretrained architectures, measure how much a naive
split inflates the scores, and explain the predictions with Grad-CAM.

## Key results

Leakage-free test set: 1,618 images from 114 independent groups. Single run with seed 42.

| Model | Test acc. | Test macro-F1 | Test AUC | Group-level acc. |
|---|---:|---:|---:|---:|
| ViT-Small/16 | 82.5% | 0.759 | 0.929 | 82.5% |
| ConvNeXt-Tiny | 82.0% | 0.744 | 0.937 | 82.5% |
| ResNet-50 | 77.8% | 0.720 | 0.932 | 85.1% |
| EfficientNet-B0 | 74.4% | 0.688 | 0.913 | 79.8% |
| SimpleCNN (scratch) | 62.7% | 0.580 | 0.881 | 69.3% |

| EfficientNet-B0 | Test acc. | Test macro-F1 |
|---|---:|---:|
| random image-level split (naive, leaky) | 97.9% | 0.966 |
| group split (ours) | 74.4% | 0.688 |
| group split, no online augmentation | 77.4% | 0.716 |
| group split, no ImageNet pre-training | 67.7% | 0.632 |

* **The naive random split inflates accuracy by 23.5 points.**
* ImageNet pre-training is the most important ingredient. Online augmentation gives no measurable gain
  (3-seed study: macro-F1 0.697 ± 0.016 with it vs. 0.707 ± 0.012 without it).
* The hardest pair is Calculus ↔ Gingivitis, two conditions that usually co-occur.

Figures are in `reports/figures/`, the full table is in `outputs/results_table.md`, and the discussion is in
`reports/Oral_Disease_Classification_Report.docx`.


## Repository layout

```
main.py                     CLI: prepare | eda | train | all | evaluate | demo
src/config.py               paths, class names, folder → class mapping
src/prepare_data.py         indexing, de-duplication, near-duplicate grouping, splits
src/eda.py                  EDA figures
src/dataset.py              PyTorch Dataset / transforms / loaders
src/models.py               SimpleCNN baseline + timm backbones, Grad-CAM target layers
src/train.py                training loop (AMP, AdamW, cosine LR, early stopping)
src/evaluate.py             results table, confusion matrices, ROC, curves, Grad-CAM, error gallery
src/app.py                  Gradio demo
notebooks/oral_diseases_end_to_end.ipynb   the whole pipeline with outputs
data/splits/splits.csv      the exact split used (path, label, group, split)
outputs/<run>/              config, history, metrics, test predictions (weights are git-ignored)
reports/                    report (.docx), slides (.pptx), figures
```

## How to reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # PyTorch with CUDA: see pytorch.org for your platform
# download the Kaggle archive, then:
unzip oral-diseases.zip -d data/raw

python main.py prepare      # ~5 min on GPU (DINOv2 embeddings are cached in data/cache)
python main.py eda
python main.py all          # 12 runs, ~2.5 h on an RTX 4050 Laptop (6 GB)
python main.py evaluate --gradcam convnext_tiny_group vit_small_group
python main.py demo         # http://127.0.0.1:7860
```

To train a single model: `python main.py train --model convnext_tiny --epochs 15 --name my_run`
(models: `simple_cnn`, `resnet50`, `efficientnet_b0`, `convnext_tiny`, `vit_small`; flags:
`--split random`, `--scratch`, `--no_augment`, `--img_size`, `--lr`, ...).

## Data pipeline in short

1. **Exact duplicates.** 12,320 image files sit in the class folders. After removing byte-identical
   copies (MD5), 10,264 remain.
2. **Near-duplicate groups.** The author's augmentation (rotation, shear, zoom and flip, with edge
   filling) keeps the image resolution. So an original and its augmented copies share
   `(class, width, height)`. In the folders that mix originals with copies, every resolution occurs
   about 9× (1 original + 8 copies) and never only once. Images with no size match, and
   near-identical photos (DINOv2 cosine ≥ 0.98), are attached through embeddings.
3. **Label conflicts.** 6 images that also appear in another class (Calculus ↔ Tooth Discoloration)
   are removed.
4. **Split by group.** Each class is split about 70/15/15. Very large resolution buckets (shared by
   many distinct photos) stay in train. With a naive random split, **100 %** of val/test images
   would have a near-copy in train.

## Team contributions

| Member | Contributions |
|---|---|
| [Member 1] (Team leader) | Project planning and coordination; dataset audit (duplicates, augmentation, label conflicts); near-duplicate grouping and leakage-free split (prepare_data.py); GitHub repository; final submission |
| [Member 2] | Training loop (train.py: AMP, AdamW, cosine schedule, early stopping); SimpleCNN baseline; ResNet-50 and EfficientNet-B0 experiments |
| [Member 3] | ConvNeXt-Tiny and ViT-Small experiments; ablations (random vs. group split, pre-training, augmentation, seed study); evaluation metrics and figures (evaluate.py) |
| [Member 4] | EDA figures (eda.py); Grad-CAM and error analysis; Gradio demo (app.py); presentation slides; report editing |

(Names and the split of work are edited in `reports/build/team.json`; rebuild the report and slides with the commands below.)

```bash
cd reports/build && npm install docx pptxgenjs
python export_data.py && node build_report.js && node build_slides.js
```

## Disclaimer

Educational project. The models are not medical devices and must not be used for diagnosis.
The dataset licence is listed as "Unknown" on Kaggle, so the data is not redistributed here.
