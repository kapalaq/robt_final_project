# ROBT 407 Final Project: Controlled Study of Dropout Regularization on Fashion-MNIST

**Team members:** Ruslan Nagimov, Aibar Kenbay, Dulat Zhanbyrshyn

We compare three models on Fashion-MNIST (10 clothing classes, 28x28 grayscale):

1. **Baseline:** multinomial logistic regression on standardized flattened pixels (scikit-learn).
2. **Plain CNN:** 2 conv/ReLU/pool blocks + dense head, 206,922 parameters (PyTorch).
3. **Dropout CNN:** the same CNN with `Dropout(p=0.5)` before the last linear layer. This is the one controlled change.

**Hypothesis:** dropout shrinks the train-validation gap and slightly improves held-out macro-F1.
**Result:** partly supported. The gap shrank a lot, but test macro-F1 was flat within seed noise.

| Model | Test accuracy | Test macro-F1 |
|---|---|---|
| Logistic regression (C=0.01) | 0.8452 | 0.8443 |
| Plain CNN (3 seeds) | 0.9124 ± 0.0020 | 0.9122 ± 0.0023 |
| Dropout CNN (3 seeds) | 0.9148 ± 0.0041 | 0.9146 ± 0.0039 |

## Repository layout

```
config.yaml              frozen settings: split seed, train seeds, hyperparameters
requirements.txt         pinned package versions
notebooks/
  01_setup_and_data.ipynb        download data, stratified 54k/6k split, train-only normalization stats
  02_baseline.ipynb              logistic regression, C grid on validation, test evaluation
  03_cnn.ipynb                   plain CNN: shapes, parameter count, sanity checks, 3-seed training
  04_cnn_dropout.ipynb           hypothesis + dropout CNN, same protocol, 3 seeds
  05_results_and_analysis.ipynb  test evaluation of all checkpoints, tables, figures, error analysis
results/
  metrics.json             all final numbers (per seed, mean/std, comparison, hypothesis verdict)
  baseline_metrics.json    baseline C grid and test results
  cnn_*_history.json       per-epoch training/validation curves
  data_summary.json        dataset, split sizes, class counts, environment
  figures/                 learning curves, confusion matrices, error grid
report/                  IEEE conference report LaTeX source and figures
```

## Reproducing

### 1. Environment

The results were produced with Python 3.15 on CPU (Apple arm64, macOS, 4 PyTorch threads).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If the pinned `torch`/`torchvision` wheels are not available for your platform, install a matching pair from the [PyTorch selector](https://pytorch.org/get-started/locally/). Then install the rest of the requirements.

### 2. Data

You don't need to download anything by hand. Notebook 01 calls `torchvision.datasets.FashionMNIST(..., download=True)`, which saves the data to `data/`. This folder is gitignored.

Source: H. Xiao, K. Rasul, R. Vollgraf, *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*, arXiv:1708.07747, 2017. https://github.com/zalandoresearch/fashion-mnist

### 3. Run the notebooks in order

```bash
jupyter notebook notebooks/
```

Run `01` → `02` → `03` → `04` → `05`. Each notebook reads `config.yaml` and the files written by earlier ones:

- `01` writes `results/split.npz` (train/val indices and normalization stats). Every later notebook uses this exact split.
- `02`, `03` and `04` write model checkpoints to `results/checkpoints/`.
- `05` loads all checkpoints, evaluates them once on the official test set, and writes `results/metrics.json` and the figures.

`split.npz` and the checkpoints are gitignored (`*.npz`, `*.pt`, `*.joblib`), so you must run notebook 01 first. Approximate CPU time: baseline about 30 s for the full C grid, each CNN seed about 1–2 min.

### Protocol notes

- **Split:** stratified 54,000 train / 6,000 validation from the official training set (`split_seed=42`). The official 10,000-image test set is used only in notebooks 02 and 05, after the models were frozen.
- **Preprocessing:** the baseline `StandardScaler` sits inside a scikit-learn `Pipeline` fitted on training data only. CNN normalization uses the train-split mean and std (0.2862 / 0.3532). No augmentation.
- **Model selection:** baseline `C` was chosen on validation macro-F1. The CNNs use early stopping on validation loss (patience 5, max 30 epochs) and restore the best checkpoint. CNN hyperparameters (Adam, lr 1e-3, batch 64, p=0.5) were fixed in advance and not tuned, identically for both variants.
- **Seeds:** training seeds 0, 1, 2 with a fixed split. All seeds are reported. Seeds may not reproduce bit-for-bit across hardware or library versions.

## References

- Fashion-MNIST: Xiao et al., 2017 (arXiv:1708.07747)
- Dropout: Srivastava et al., JMLR 15, 2014
- Adam: Kingma & Ba, ICLR 2015
- PyTorch "Learn the Basics" tutorial: training loop structure adapted from it
- scikit-learn pipelines: https://scikit-learn.org/stable/modules/compose.html
