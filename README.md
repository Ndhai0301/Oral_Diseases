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
main.py                     single entry point: prepare | eda | train | all | cv | evaluate | stats | demo
src/config.py               paths, class names, folder → class mapping (imported by every other file)
src/prepare_data.py         indexing, de-duplication, near-duplicate grouping, splits (+ group 3-fold CV)
src/eda.py                  EDA figures
src/dataset.py              PyTorch Dataset / transforms / loaders
src/models.py               SimpleCNN baseline + timm backbones, Grad-CAM target layers
src/train.py                training loop (AMP, AdamW, cosine LR, early stopping)
src/evaluate.py             results table, confusion matrices, ROC, curves, Grad-CAM, error gallery
src/stats.py                bootstrap confidence intervals, ensembles, cross-validation summary
src/export_weights.py       export trained weights as small fp16 files (for a GitHub release)
src/app.py                  Gradio demo
notebooks/oral_diseases_end_to_end.ipynb   the whole pipeline with outputs
data/splits/splits.csv      the exact splits used (path, label, group, split_group, split_random, split_cv0..2)
outputs/<run>/              config, history, metrics, test predictions (weights are git-ignored)
reports/                    report (.docx), slides (.pptx), figures; reports/build/ = generators
requirements.txt            dependencies (version ranges); requirements-lock.txt = exact tested versions
```

All code lives in `src/`; `main.py` and the notebook only call those scripts. Run every command
from the repository root.

## How to run

### 0. Requirements

| | Minimum | Used for the reported results |
|---|---|---|
| Python | 3.10 | 3.14.4 |
| GPU | NVIDIA, 6 GB VRAM (CPU works but training is ~20× slower) | RTX 4050 Laptop 6 GB, CUDA 13.0 |
| RAM / disk | 8 GB / ~5 GB (data + cache + checkpoints) | 9 GB, WSL2 Ubuntu |
| Node.js | only to rebuild the report and slides | 20+ |

### 1. Set up the environment

```bash
git clone https://github.com/<username>/oral-disease-classification.git
cd oral-disease-classification
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate

# 1) PyTorch first, matching your CUDA version (see https://pytorch.org/get-started/locally/), e.g.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
# 2) everything else
pip install -r requirements.txt           # or: pip install -r requirements-lock.txt (exact versions)

python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # should print True on a GPU machine
```

The first run downloads pretrained weights (timm / Hugging Face Hub, ~0.5 GB in total) to `~/.cache`.

### 2. Get the data

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/salmansajid05/oral-diseases), either
with the browser ("Download" → `archive.zip`) or with the Kaggle CLI:

```bash
kaggle datasets download -d salmansajid05/oral-diseases    # -> oral-diseases.zip
```

Unzip it into `data/raw/` (the file name does not matter):

```bash
mkdir -p data/raw && unzip -q oral-diseases.zip -d data/raw
ls data/raw
# Calculus  Data caries  Gingivitis  Mouth Ulcer  Tooth Discoloration  hypodontia  Caries_Gingivitus_...
```

The folder names must stay exactly as in the archive (including the trailing space inside
`Tooth Discoloration/Tooth Discoloration /`); they are mapped to classes in `src/config.py`.

### 3. Choose what to run

**A. Only look at the results (no data, no GPU).** Everything is already in the repository:
`reports/Oral_Disease_Classification_Report.docx`, `reports/Oral_Disease_Classification_Slides.pptx`,
`notebooks/oral_diseases_end_to_end.ipynb` (with outputs), `outputs/results_table.md` and `reports/figures/`.

**B. Run the demo without training (no data needed).** Download `vit_small_group.pt` (and optionally
`convnext_tiny_group.pt`) from the repository's **Releases** page into `weights/`, then:

```bash
mkdir -p weights        # put vit_small_group.pt here
python main.py demo --run vit_small_group      # open http://127.0.0.1:7860, upload an intra-oral photo
```

The app shows the class probabilities and a Grad-CAM heat-map. Add `--share` for a temporary public link.

**C. Reproduce everything.** Steps in order (times on an RTX 4050 Laptop):

```bash
python main.py prepare     # ~5 min   clean, group and split the data -> data/splits/  (needs data/raw)
python main.py eda         # ~2 min   EDA figures -> reports/figures/
python main.py all         # ~3 h     13 training runs of the report -> outputs/<run>/
python main.py cv          # ~2 h     group 3-fold cross-validation, 4 pretrained models (12 runs)
python main.py evaluate --gradcam convnext_tiny_group vit_small_group   # tables, plots, Grad-CAM
python main.py stats       # ~3 min   bootstrap CIs, ensembles, CV summary -> outputs/*.csv
python main.py demo        # Gradio demo with the best model
```

* `all` and `cv` skip runs whose `outputs/<run>/results.json` already exists, so an interrupted
  session can simply be restarted. Add `--force` to `all` to retrain everything.
* `prepare` caches the DINOv2 embeddings in `data/cache/`; a second call takes seconds and produces
  the identical `splits.csv` (fixed seed 42).
* `data/splits/splits.csv` is committed, so you can skip `prepare` if you only want to train (the raw
  images are still needed).

**D. Run the notebook.** `notebooks/oral_diseases_end_to_end.ipynb` calls the same steps through
`main.py` and displays every table and figure. Open it in Jupyter / VS Code and *Run All*, or:

```bash
pip install jupyter && jupyter nbconvert --to notebook --execute --inplace notebooks/oral_diseases_end_to_end.ipynb
```

Runs that already exist in `outputs/` are not retrained, so the notebook finishes in a few minutes.

### 4. Train a single model

```bash
python main.py train --model convnext_tiny --lr 5e-4 --name my_convnext
```

| Option | Values / default | Meaning |
|---|---|---|
| `--model` | `simple_cnn`, `resnet50`, `efficientnet_b0` (default), `convnext_tiny`, `vit_small` | architecture |
| `--split` | `group` (default), `random`, `cv0`, `cv1`, `cv2` | leakage-free split, naive split, or a CV fold |
| `--epochs` / `--patience` | 15 / 5 | max epochs / early-stopping patience (on val macro-F1) |
| `--lr` / `--backbone_lr_mult` | 1e-3 / 0.1 | head learning rate / factor for the pretrained backbone |
| `--img_size` / `--batch_size` | 224 / 32 | input resolution / batch size |
| `--scratch`, `--no_augment` | off | random initialisation / no online augmentation |
| `--seed`, `--workers` | 42 / 6 | random seed / data-loader processes |

Each run writes `outputs/<name>/`: `config.json`, `history.json`, `results.json`, `test_preds.npz`
and `best.pt` (weights, not committed). Then run `python main.py evaluate` to add it to the results table.

### 5. Rebuild the report and slides

Edit names, student IDs and the contribution split in `reports/build/team.json`, then:

```bash
cd reports/build
npm install docx pptxgenjs
python export_data.py && node build_report.js && NODE_PATH=$PWD/node_modules node build_slides.js
```

The numbers in both documents are read from `outputs/` and `data/splits/`, so they always match the code.

### 6. Publish model weights (maintainers)

```bash
python src/export_weights.py vit_small_group convnext_tiny_group   # -> weights/*.pt (fp16, 43-56 MB)
```

Upload the files in `weights/` as assets of a GitHub release (Releases → *Draft a new release*).

### Troubleshooting

| Problem | Fix |
|---|---|
| `missing folder: data/raw/...` | the archive is not unzipped into `data/raw/`, or a folder was renamed |
| `CUDA out of memory` | `--batch_size 16` (or 8 with `--img_size 320`) |
| Data-loader errors / hangs on Windows or in notebooks | `--workers 0` |
| `No weights for '<run>'` in the demo | train the run, or download `<run>.pt` into `weights/` (step 3B) |
| Slow first run / Hugging Face rate-limit warning | pretrained weights are being downloaded; the warning is harmless |
| `torch.cuda.is_available()` is `False` | install the PyTorch build matching your CUDA driver (step 1) |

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

(Names and the split of work are edited in `reports/build/team.json`; see "Rebuild the report and slides" above.)

## Disclaimer

Educational project. The models are not medical devices and must not be used for diagnosis.
The dataset licence is listed as "Unknown" on Kaggle, so the data is not redistributed here.
