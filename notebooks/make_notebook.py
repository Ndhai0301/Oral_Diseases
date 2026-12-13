"""Builds notebooks/oral_diseases_end_to_end.ipynb (run once; then execute the notebook)."""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Oral Disease Classification: end-to-end notebook\n"
       "Dataset: [Oral Diseases (Kaggle, salmansajid05)](https://www.kaggle.com/datasets/salmansajid05/oral-diseases): "
       "6 classes (Calculus, Caries, Gingivitis, Hypodontia, Mouth Ulcer, Tooth Discoloration).\n\n"
       "This notebook runs the full pipeline through the project scripts in `src/` and shows every result used "
       "in the report. Steps that already have outputs are skipped (delete `outputs/<run>` to retrain).\n\n"
       "**Setup:** download the Kaggle archive and unzip it into `data/raw/`, then `pip install -r requirements.txt`."),
    code("import json, subprocess, sys\nfrom pathlib import Path\nimport pandas as pd\n"
         "from IPython.display import Image, Markdown, display\n"
         "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
         "FIG = ROOT / 'reports' / 'figures'\n"
         "def run(*args):\n"
         "    r = subprocess.run([sys.executable, str(ROOT / 'main.py'), *args], cwd=ROOT, capture_output=True, text=True)\n"
         "    print(r.stdout[-4000:], r.stderr[-2000:] if r.returncode else '')\n"
         "def show(name, width=900):\n    display(Image(filename=str(FIG / name), width=width))"),
    md("## 1. Data preparation: cleaning, near-duplicate grouping, leakage-free split\n"
       "* exact duplicates are removed with MD5;\n"
       "* the author's offline augmentation keeps the image resolution, so an original and its augmented copies "
       "share `(class, width, height)`: these buckets form the *groups*; near-identical images "
       "(DINOv2 cosine ≥ 0.98) merge buckets; photos that appear in two classes are dropped;\n"
       "* train/val/test is split **by group**: no photo, nor any augmented copy of it, appears in two splits."),
    code("if not (ROOT / 'data/splits/splits.csv').exists():\n    run('prepare')\n"
         "s = json.loads((ROOT / 'data/splits/summary.json').read_text())\n"
         "print({k: s[k] for k in ['files_in_archive_folders', 'after_exact_duplicate_removal', "
         "'after_label_conflict_removal', 'n_groups']})\nprint(s['grouping'])\n"
         "print('random split: share of val/test images whose group is also in train =', "
         "s['random_split_eval_images_sharing_group_with_train'])\n"
         "pd.read_csv(ROOT / 'data/splits/split_table.csv', index_col=0)"),
    md("## 2. Exploratory data analysis"),
    code("run('eda')\nfor f in ['eda_class_distribution.png', 'eda_samples.png', 'eda_duplicate_group.png', "
         "'eda_image_sizes.png', 'eda_tsne.png']:\n    show(f)"),
    md("## 3. Training\nAll runs: AdamW, 1-epoch warm-up + cosine schedule, label smoothing 0.1, class-balanced "
       "cross-entropy, mixed precision, early stopping on validation macro-F1. Pretrained backbones use a 10x "
       "lower learning rate than the classifier head. See `main.py` for the exact list of experiments."),
    code("run('all')  # ~2.5 h on an RTX 4050 laptop GPU if nothing is trained yet (finished runs are skipped)"),
    md("## 4. Results"),
    code("run('evaluate', '--gradcam', 'convnext_tiny_group', 'vit_small_group')\n"
         "display(Markdown((ROOT / 'outputs/results_table.md').read_text()))"),
    code("show('model_comparison.png', 700)\nshow('training_curves.png')"),
    md("### Best model: confusion matrix, ROC, Grad-CAM, errors"),
    code("best = pd.read_csv(ROOT / 'outputs/results_table.csv').query(\"split == 'group'\").iloc[0]['name']\n"
         "print('best run:', best)\n"
         "rep = json.loads((ROOT / 'outputs' / best / 'classification_report.json').read_text())\n"
         "display(pd.DataFrame(rep).T.round(3))\n"
         "show(f'cm_{best}.png')\nshow(f'roc_{best}.png', 550)\n"
         "if (FIG / f'gradcam_{best}.png').exists():\n    show(f'gradcam_{best}.png')\n"
         "show(f'errors_{best}.png')"),
    md("## 5. Ablation: how much does data leakage inflate the score?\n"
       "Same model (EfficientNet-B0), same hyper-parameters; only the split differs."),
    code("t = pd.read_csv(ROOT / 'outputs/results_table.csv').set_index('name')\n"
         "t.loc[[n for n in ['efficientnet_b0_group', 'efficientnet_b0_random', 'efficientnet_b0_noaug', "
         "'efficientnet_b0_scratch'] if n in t.index], ['split', 'pretrained', 'augment', 'test_acc', 'test_macro_f1', 'test_auc']]"),
    code("display(pd.read_csv(ROOT / 'outputs/seed_table.csv', header=[0, 1], index_col=0).round(4))"),
    md("## 6. Demo\n`python main.py demo` starts a Gradio app (upload a photo → probabilities + Grad-CAM)."),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, Path(__file__).with_name("oral_diseases_end_to_end.ipynb"))
print("written")
