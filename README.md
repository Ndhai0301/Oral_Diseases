# Oral Disease Classification with Deep Learning

This project classifies **6 oral diseases** from intra-oral photographs:
**Calculus, Caries, Gingivitis, Hypodontia, Mouth Ulcer, and Tooth Discoloration**.
The data comes from the [Oral Diseases](https://www.kaggle.com/datasets/salmansajid05/oral-diseases) dataset on Kaggle.

The repository uses an end-to-end notebook to prepare the data, train models, evaluate results, and display charts.
The dataset contains duplicate and augmented copies of the same photographs, so the project uses group-based splitting to prevent data leakage.

## Repository Structure

```text
src/                         Data processing, training, and evaluation code
notebooks/                   End-to-end pipeline notebook
  └─ oral_diseases_end_to_end.ipynb
data/                        Raw data, cache, and train/validation/test splits
outputs/                     Results, metrics, training history, and checkpoints
requirements.txt             Python dependencies
requirements-lock.txt        Tested dependency versions
README.md                    Usage instructions
```

Important files in `src/`:

- `prepare_data.py`: cleans the data, finds duplicate images, and creates the splits.
- `eda.py`: performs exploratory data analysis and generates charts.
- `dataset.py`, `models.py`, `train.py`: create the dataset, models, and training pipeline.
- `evaluate.py`, `stats.py`: calculate metrics, compare models, and estimate confidence intervals.
- `app.py`: runs a Gradio demo for uploading images and viewing predictions.

## Environment Setup

Python 3.10 or newer is required. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

The PyTorch installation command may vary depending on your CUDA or CPU setup. You can then open the notebook in VS Code or Jupyter.

## Download the Kaggle Data

The data is not stored on GitHub. Download the [Oral Diseases](https://www.kaggle.com/datasets/salmansajid05/oral-diseases) dataset and extract it into `data/raw/`:

```bash
mkdir -p data/raw
unzip -q oral-diseases.zip -d data/raw
```

Alternatively, use the Kaggle CLI:

```bash
kaggle datasets download -d salmansajid05/oral-diseases
mkdir -p data/raw
unzip -q oral-diseases.zip -d data/raw
```

The extracted folder structure should look like:

```text
data/raw/
  Calculus/
  Data caries/
  Gingivitis/
  hypodontia/
  Mouth Ulcer/
  Tooth Discoloration/
  Caries_Gingivitus_ToothDiscoloration_Ulcer-yolo_annotated-Dataset/
```

Keep the original folder names. The notebook reads images from `data/raw/` and automatically creates the cache and data split files.

## Run the Notebook

Open the notebook and select **Run All**:

```bash
jupyter notebook notebooks/oral_diseases_end_to_end.ipynb
```

You can also open `notebooks/oral_diseases_end_to_end.ipynb` in VS Code or JupyterLab and run every cell in order.
The notebook automatically prepares the data, performs EDA, trains unfinished experiments, evaluates the models, and displays tables and charts. Completed runs with `outputs/<run>/results.json` are skipped.

## Results

The complete results table is available in `outputs/results_table.md`, while model outputs and metrics are stored in `outputs/`.
