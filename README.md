# KhmerWrite AI

**Handwritten Khmer Text Recognition Using Convolutional Recurrent Neural Network (CRNN) and Connectionist Temporal Classification (CTC)**

Individual Machine Learning Final Project — Year 3 Information Technology Engineering, Royal University of Phnom Penh (RUPP).

---

## 1. Overview

KhmerWrite AI recognizes a single handwritten Khmer text-line image and outputs editable NFC-normalized Khmer Unicode text. The model is implemented from scratch in **PyTorch** using a **CNN + BiLSTM + CTC** architecture optimized for an **NVIDIA RTX 4050 Laptop GPU (6GB VRAM)**.

- **Input:** Grayscale image containing one handwritten Khmer text line.
- **Output:** Editable Khmer Unicode text (CLI text output only).
- **Dataset:** [`Thareah/khmer-handwriting`](https://huggingface.co/datasets/Thareah/khmer-handwriting) — 2,891 lines across 147 scanned pages (`2,311` train / `291` validation / `289` test, split strictly by page).
- **Best Held-Out Test Performance:** **24.34% CER**, **33.11% Khmer Cluster WER**, **18.19 ms/image** inference speed on RTX 4050 GPU.

---

## 2. Project Structure

Items marked `*` are created locally (by downloading the dataset or training) and are not stored in the repository.

```text
khmer-handwriting-recognition/
├── configs/                 # Reproducible YAML configs (Exp A, B, C1, C2, C3)
├── data/
│   ├── raw/                 # * Downloaded Thareah/khmer-handwriting dataset
│   └── processed/           # vocab.json (+ * dataset_metadata.csv)
├── experiments/
│   ├── baseline/            # Exp A logs, curves (+ * checkpoints)
│   ├── augmentation/        # Exp B logs, curves (+ * checkpoints)
│   ├── hyperparameters/     # Exp C1, C2, C3 logs, curves (+ * checkpoints)
│   └── generalization/      # Exp D domain-shift & robustness outputs
├── models/
│   └── best_model.pt        # Final selected best checkpoint (Exp C3, weights only)
├── notebooks/
│   ├── dataset_exploration.ipynb
│   ├── inference_demo.ipynb
│   └── model_testing_demo.ipynb
├── outputs/
│   ├── dataset_analysis/    # Dataset stats, plots, character frequencies
│   ├── evaluation/          # Held-out test predictions & error analysis
│   └── experiments_comparison/
├── reports/
│   ├── research_report.md
│   ├── presentation_outline.md
│   ├── system_architecture.png
│   ├── KhmerWrite_AI_Simple_Guide.docx
│   └── KhmerWrite_AI_Research_Report.docx
├── src/
│   ├── analyze_dataset.py
│   ├── build_docx_report.py
│   ├── compare_experiments.py
│   ├── dataset.py
│   ├── decode.py
│   ├── download_data.py
│   ├── evaluate.py
│   ├── generalization_analysis.py
│   ├── generate_architecture_diagram.py
│   ├── metrics.py
│   ├── model.py
│   ├── preprocessing.py
│   ├── train.py
│   └── vocabulary.py
├── tests/
│   └── test_pipeline.py
├── samples/                 # 3 test-set line images + labels.tsv for quick demos
├── predict.py               # Final single-line recognition CLI script
├── requirements.txt
└── README.md
```

---

## 3. Setup Instructions

Requires **Python 3.10+** and **PyTorch 2.3+** (developed on Python 3.11, PyTorch 2.11, CUDA 12.6).

```bash
git clone https://github.com/phearunpo101/khmer-handwriting-recognition.git
cd khmer-handwriting-recognition
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

> For GPU training, install the CUDA build of PyTorch that matches your driver first (see https://pytorch.org/get-started/locally/), e.g. `pip install torch --index-url https://download.pytorch.org/whl/cu126`.

### What is (and is not) included in this repository

| Item | In repo? | How to get it |
|---|---|---|
| Source code, configs, tests, reports | Yes | — |
| `models/best_model.pt` (final Exp C3 weights, ~42 MB, optimizer state stripped) | Yes | — |
| `data/processed/vocab.json` | Yes | — |
| Raw dataset images (`data/raw/`) | No | `python src/download_data.py --output-dir data/raw` |
| Per-experiment checkpoints (`experiments/**/*.pt`) | No | Re-train with the configs below |

You can run `predict.py` on the images in `samples/` right after cloning. You only need to download the dataset to train or evaluate.

(Optional) check PyTorch and GPU support:

```bash
python -c "import torch; print(torch.__version__, 'CUDA:', torch.cuda.is_available())"
```

---

## 4. Usage

### Download & Analyze Dataset
```powershell
python src/download_data.py --output-dir data/raw
python -m src.analyze_dataset
```

### Train Experiments
```powershell
python -m src.train --config configs/exp_a_baseline.yaml
python -m src.train --config configs/exp_b_augmentation.yaml
python -m src.train --config configs/exp_c1_lr5e4_cosine.yaml
python -m src.train --config configs/exp_c2_hidden384.yaml
python -m src.train --config configs/exp_c3_batch32_lr15e4.yaml
```

### Compare, Evaluate & Run Generalization Study
```powershell
python -m src.compare_experiments
python -m src.evaluate --checkpoint models/best_model.pt --split test --output-dir outputs/evaluation
python -m src.generalization_analysis --checkpoint models/best_model.pt --output-dir experiments/generalization
```

### Recognize a Handwritten Khmer Line (`predict.py`)
```bash
python predict.py --image samples/1203.jpg --show-time
```

Expected output (the label of `1203.jpg` is `I ពន្យល់ពាក្យ`, where `I` is a section numeral):
```text
Recognized Khmer text: I ពន្យល់ពាក្យ
```

More samples (true labels are in `samples/labels.tsv`):

| Image | Ground truth | Model output | CER |
|---|---|---|---:|
| `samples/1203.jpg` | I ពន្យល់ពាក្យ | I ពន្យល់ពាក្យ | 0.0% |
| `samples/210.jpg` | -ខ្ញុំទៅរៀននៅស្នឹង គេទៅរៀននៅភ្នំសំពៅ | -ខ្ញុំទៅរៀននៅស្នឹងគេទៅរៀនភ្នំសំពៅ | 8.3% |
| `samples/817.jpg` | ស្រាយបញ្ហាដោយប្រើកម្លាំងបាយអ្នកណាខ្លាំងអ្នកនោះជាអ្នកឈ្នះ នោះប្រាកដណាស់ | ស្រាយបញ្ហាដោយប្រើ តែកម្លាំងបានអ្នកខ្លាំងជាអ្នកឈ្នះនោះប្រាកដណាស់ | 20.0% |

You can also pass your own single-line images: `python predict.py --image path/to/line.png` (add `--device cpu` if you have no GPU).

### Build Word (`.docx`) Reports
```powershell
python -m src.build_docx_report
```

### Run Unit Tests
```powershell
python -m pytest -v
```

---

## 5. Summary of Experimental Results

| Experiment | Augment | Hidden | Batch | LR | Val CER (%) | Val Cluster WER (%) | Val Segment WER (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Exp A: Baseline | No | 256 | 16 | 1.0e-3 | 24.26% | 35.54% | 87.50% |
| Exp B: Augmentation | Yes | 256 | 16 | 1.0e-3 | 21.58% | 31.14% | 85.03% |
| Exp C1: LR=5e-4 + Cosine | Yes | 256 | 16 | 5.0e-4 | 21.57% | 31.77% | 83.95% |
| Exp C2: Hidden=384 | Yes | 384 | 16 | 1.0e-3 | 21.58% | 30.98% | 85.34% |
| **Exp C3: Batch=32, LR=1.5e-3** | **Yes** | **256** | **32** | **1.5e-3** | **21.32%** | **31.01%** | **83.95%** |

**Final Held-Out Test Set (`models/best_model.pt`, 289 unseen lines):**
- **CER:** `24.34%`
- **Khmer Orthographic Cluster WER:** `33.11%`
- **Whitespace/Punctuation Segment WER:** `81.05%`
- **Exact Line Accuracy:** `4.84%` (`21.31%` on short lines of 1–25 chars)
- **CER by line length:** short 1–25 chars `14.59%` · medium 26–50 `21.78%` · long 51–80 `24.19%` · very long 81+ `47.38%`
- **Average Inference Time:** `18.19 ms/image` on NVIDIA RTX 4050 GPU (model forward pass + decoding only; excludes image loading/preprocessing and one-time model loading)

---

## 6. Known Limitations

- Inputs must be **single text lines**; full pages need a separate line-segmentation step.
- Images are resized to height 64 px and capped at width 1280 px, so very long lines (roughly the top 5%) are horizontally compressed.
- Differences between Exp B, C1, C2 and C3 (21.32–21.58% Val CER) are within single-seed run-to-run noise.
- Greedy CTC decoding without a language model.
- The final model (Exp C3) reached its best validation CER at epoch 59 of 60, so longer training may improve it further.

---

## 7. Acknowledgements

- Dataset: [`Thareah/khmer-handwriting`](https://huggingface.co/datasets/Thareah/khmer-handwriting) on Hugging Face (MIT License). The images in `samples/` come from this dataset's test split.
- Royal University of Phnom Penh (RUPP), Information Technology Engineering.
