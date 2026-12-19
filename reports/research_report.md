# Handwritten Khmer Text Recognition Using Convolutional Recurrent Neural Network (CRNN) and Connectionist Temporal Classification (CTC)

## 1. Abstract

Handwritten Khmer text recognition (HTR) remains a challenging low-resource computer vision and sequence-modeling problem due to the intricate structure of the Khmer abugida script, which combines 33 consonants, stacked subscript consonants (*coeng*, `្`), multi-positional dependent vowels, diacritics, and the absence of explicit inter-word spacing. This study presents **KhmerWrite AI**, an end-to-end handwritten Khmer text-line recognition system implemented from scratch in PyTorch using a Convolutional Recurrent Neural Network (CRNN) trained with Connectionist Temporal Classification (CTC). The model integrates a 6-stage VGG-style CNN with asymmetric pooling (`W/4` horizontal downsampling to preserve dense Khmer Unicode sequences), a 2-layer Bidirectional LSTM for contextual sequence modeling, and a greedy CTC decoder. Using the open-source `Thareah/khmer-handwriting` dataset (2,891 text-line images across 147 page-separated scans), five controlled experiments were conducted on a consumer NVIDIA RTX 4050 Laptop GPU (6GB VRAM). Controlled handwriting data augmentation reduced validation Character Error Rate (CER) from 24.26% (baseline) to 21.58%, and hyperparameter tuning with batch size 32 and learning rate 1.5e-3 further improved validation CER to 21.32%. On the strictly held-out test set (289 unseen lines across 14 unseen pages), the final model achieved **24.34% CER**, **33.11% Khmer orthographic cluster WER**, **81.05% whitespace/punctuation segment WER**, **4.84% exact line accuracy** (21.31% on short lines of 1–25 characters), and an average single-line inference latency of **18.19 ms** on GPU. Domain-shift robustness experiments confirmed strong invariance to low-contrast scans (+0.13% CER), blur (+0.66%), and stroke thickness variation (+0.67% to +0.99%), while identifying baseline rotation (±2.5°) and rare multi-line annotation noise as primary error sources.

## 2. Introduction

Cambodia's educational institutions, administrative offices, libraries, and historical archives maintain vast quantities of handwritten Khmer documents—including student lecture notes, examination scripts, medical records, and legal forms. Digitizing these records into searchable, editable Khmer Unicode text is essential for preserving cultural heritage and accelerating digital transformation. While Optical Character Recognition (OCR) for printed Latin scripts has achieved near-human accuracy, handwritten Khmer text recognition lags behind due to limited public datasets, complex two-dimensional character stacking, and high inter-writer variability.

Modern deep learning offers an effective paradigm for unconstrained handwriting recognition without fragile character segmentation. Specifically, the Convolutional Recurrent Neural Network (CRNN) paired with Connectionist Temporal Classification (CTC) maps variable-width text-line images directly to Unicode character sequences. This project designs, implements, trains, evaluates, and documents **KhmerWrite AI**, a complete PyTorch-based CRNN + CTC recognition system optimized for consumer GPU hardware (NVIDIA RTX 4050, 6GB VRAM).

## 3. Background

The Khmer script (Unicode block `U+1780`–`U+17FF`) is an abugida derived from ancient Pallava and Brahmi scripts. Unlike linear alphabetic scripts such as English, Khmer exhibits several structural properties that complicate automated recognition:

- **Multi-tier vertical stacking:** A single orthographic cluster can contain a base consonant, a subscript consonant (*coeng* `U+17D2` + consonant) stacked underneath, a dependent vowel positioned to the left, right, above, below, or surrounding the base, and additional diacritic signs (*musakatoan*, *triisap*, *bantoc*, *toandakhiat*).
- **No spaces between words:** Khmer writes phrases continuously; spaces are used primarily as clause or phrase separators rather than word delimiters.
- **High visual similarity among glyphs:** Several consonant pairs (e.g., `ន`/`ទ`, `ក`/`ត`, `ដ`/`ត`, `ល`/`ស`, `ម`/`ប`) and above-base vowel signs (`ិ`/`ឹ`) differ only by small loops, serifs, or dots that frequently blur or merge in cursive handwriting.
- **Unicode encoding order vs. visual order:** Visual left-side vowels (e.g., `េ`, `ែ`, `ៃ`) appear visually before the consonant they modify, yet are encoded *after* the base consonant and subscript in standard Khmer Unicode (NFC). Sequence models must therefore learn contextual reordering from visual features.

## 4. Problem Statement

Conventional OCR pipelines that rely on explicit character segmentation fail on handwritten Khmer because strokes touch horizontally and stack vertically across multiple tiers. Meanwhile, commercial or large pretrained multilingual OCR systems often treat Khmer as a low-resource language, offer limited transparency for academic study, or require substantial compute resources. There is a clear need for a reproducible, modular, from-scratch deep learning architecture capable of recognizing unconstrained handwritten Khmer text lines directly into NFC-normalized Khmer Unicode on accessible student hardware.

## 5. Research Objectives

1. Inspect, verify, and analyze the `Thareah/khmer-handwriting` dataset for split integrity, image dimensions, Unicode normalization, and vocabulary coverage.
2. Design a Khmer-aware preprocessing and data augmentation pipeline that preserves aspect ratio and stacked diacritics without geometric distortion.
3. Implement a modular CRNN (CNN + BiLSTM) + CTC model from scratch in PyTorch suitable for 6GB VRAM GPU training.
4. Conduct systematic, reproducible experiments comparing a non-augmented baseline, handwriting data augmentation, hyperparameter configurations, and held-out generalization robustness.
5. Evaluate the final model on a strictly held-out test set using CER, documented Khmer WER metrics, exact line accuracy, inference latency, and detailed error analysis.
6. Deliver a clean, standalone command-line recognition script (`predict.py`) and complete academic documentation.

## 6. Research Questions

- **RQ1:** Can a from-scratch CRNN + CTC model trained solely on 2,311 handwritten Khmer text lines learn to accurately transcribe multi-tier Khmer Unicode sequences?
- **RQ2:** To what extent does controlled handwriting data augmentation improve generalization to unseen scanned pages compared to an unaugmented baseline?
- **RQ3:** How do key hyperparameters—learning rate, scheduler, BiLSTM hidden dimension, and batch size—affect convergence stability and validation CER?
- **RQ4:** What character confusions, sequence-length effects, and visual degradations dominate recognition errors on unseen handwritten Khmer lines?

## 7. Research Scope

- **In Scope:** Single-line handwritten Khmer text recognition; grayscale text-line input; NFC-normalized Khmer Unicode text output; PyTorch CRNN + CTC implemented from scratch; controlled experiments (A–D); held-out test evaluation; CLI inference script (`predict.py`).
- **Out of Scope:** Full-page layout analysis or line detection/segmentation, document management systems, mobile or web applications, and pretrained third-party OCR engines as the main recognition model.

## 8. Significance of the Study

This project provides an open, reproducible benchmark for handwritten Khmer text-line recognition using modern PyTorch practices. For students and researchers in Cambodia, it demonstrates how script-specific architectural choices (such as 64-pixel input height and `W/4` asymmetric pooling) and linguistically grounded evaluation metrics (Khmer orthographic cluster WER alongside CER) address the unique challenges of Khmer script under modest GPU constraints.

## 9. Literature Review

End-to-end sequence recognition for scene text and handwriting was transformed by Graves et al. (2006), who introduced **Connectionist Temporal Classification (CTC)** to train recurrent neural networks on unsegmented sequence data without frame-level alignment labels. Building on deep convolutional feature extractors (Simonyan & Zisserman, 2015) and Batch Normalization (Ioffe & Szegedy, 2015), Shi, Bai, and Yao (2017) proposed the **CRNN** architecture—combining a CNN feature extractor, a Bidirectional LSTM (Hochreiter & Schmidhuber, 1997; Schuster & Paliwal, 1997), and a CTC transcription layer. CRNN remains a foundational architecture for handwritten text recognition (HTR) due to its parameter efficiency, natural handling of variable-width inputs, and fast inference.

For Khmer document analysis, prior research has largely focused on historical palm-leaf manuscripts (SleukRith dataset; Valy et al., 2017, 2018), printed Khmer OCR, or isolated character classification. Valy et al. demonstrated the effectiveness of deep CNNs and recurrent architectures for Khmer character and line recognition on historical manuscripts, highlighting vertical stacking and diacritic confusion as persistent bottlenecks. Modern handwritten Khmer notebook/paper datasets remain scarce, making the recently released `Thareah/khmer-handwriting` dataset a valuable resource for contemporary handwritten Khmer HTR research.

## 10. Related Work

- **CRNN (Shi et al., 2017):** Introduced the canonical CNN + BiLSTM + CTC pipeline for variable-length image-based sequence recognition. Our architecture adapts CRNN to Khmer by doubling the input height from 32 px to 64 px and preserving horizontal width at `W/4`.
- **SleukRith Khmer Manuscript Recognition (Valy et al., 2017, 2018):** Addressed Khmer palm-leaf manuscript character and line recognition, underscoring the challenge of subscript consonants (*coeng*) and touching strokes.
- **Transformer-based HTR (e.g., TrOCR, Li et al., 2023):** Achieves strong accuracy on large-scale English/multilingual corpora using pretrained Vision Transformers and language decoders, but requires large pretraining datasets and high GPU memory, whereas a from-scratch CRNN + CTC is lightweight, interpretable, and well-suited to 2,311 training lines on 6GB VRAM.

## 11. Research Methodology

The project followed an eight-stage engineering and experimental methodology:
1. **Environment & Reproducibility Setup:** Fixed random seed (`42`), YAML-driven experiment configs, CUDA mixed precision (`AMP`) with `float32` CTC loss.
2. **Dataset Verification & Analysis:** Automated inspection of all 2,891 images, MD5 duplicate checks, Unicode NFC verification, and CTC length validation.
3. **Preprocessing & Augmentation Design:** Aspect-ratio-preserving resize, border-median padding, and handwriting-safe geometric/photometric augmentations.
4. **Model Implementation & Unit Testing:** Modular PyTorch CRNN + CTC verified with automated pytest unit tests on GPU.
5. **Iterative Experimentation (Experiments A–C):** Baseline training, augmentation ablation, and hyperparameter comparison selected strictly on the validation set.
6. **Final Held-Out Evaluation (Stage 7) & Generalization Study (Experiment D):** Single final evaluation of the winning checkpoint on the untouched 289-line test set plus controlled domain-shift stress tests.
7. **Deployment Script Verification:** End-to-end CLI testing of `predict.py` on real test images.

## 12. Dataset Description

The primary dataset is **Thareah Khmer Handwriting Lines** (`Thareah/khmer-handwriting`, MIT License), consisting of 2,891 grayscale handwritten Khmer text-line images cropped from 147 scanned pages. Splits are constructed strictly at the **page level**, preventing page leakage across train, validation, and test sets.

| Split | Pages | Lines | Unique Chars | Total Chars | Width Median (Min–Max) | Height (Min–Max) | Label Length Median (Min–Max) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 118 | 2,311 | 113 | 99,268 | 1,700 (83–3,736) | 111–112 px | 45 (1–102) |
| Validation | 15 | 291 | 99 | 13,318 | 1,713 (129–3,570) | 111–112 px | 52 (1–90) |
| Test | 14 | 289 | 98 | 13,054 | 1,795 (159–3,075) | 111–112 px | 45 (2–165) |
| **Total** | **147** | **2,891** | **113 (train vocab)** | **125,640** | **1,700** | **111–112 px** | **45** |

Automated integrity checks verified:
- **0** corrupt images, **0** empty transcriptions, and **0** non-NFC raw labels.
- **0** duplicate image MD5 hashes within or across splits (confirming strict split integrity).
- **100% Khmer character coverage:** The training vocabulary contains 113 unique characters plus 1 CTC `<BLANK>` token (`114` output classes). Only two rare non-Khmer symbols in validation (`'`, `—`) and two in test (`/`, `J`) do not appear in training; every Khmer Unicode character in validation and test is present in the training vocabulary.
- **100% CTC length compatibility:** At `H=64` and `max_width=1280`, `W // 4 >= L` holds for all 2,891 lines (`0` violations).

[FIGURE: outputs/dataset_analysis/sample_lines.png | Figure 1: Sample handwritten Khmer text-line images from the training split.]

[FIGURE: outputs/dataset_analysis/dimension_and_length_distributions.png | Figure 2: Image width, height, aspect ratio, and transcription length distributions across splits.]

## 13. Data Preprocessing

To preserve Khmer orthographic fidelity while maintaining GPU efficiency:
- **Grayscale Conversion:** Loaded as single-channel 8-bit grayscale (`L`).
- **Aspect-Ratio-Preserving Resizing:** Scaled to fixed height `H = 64` pixels (capped at `max_width = 1280`, minimum `32`), using area interpolation for downsampling and bicubic interpolation for upsampling. Choosing `H = 64` instead of `32` preserves vertical separation between base consonants, subscripts, and above-base diacritics.
- **Normalization:** Pixel intensities scaled to `[0, 1]` and standardized to `[-1, 1]` via `(x - 0.5) / 0.5`.
- **Border-Median Right Padding:** Variable-width lines in each mini-batch are right-padded to the batch's maximum width (rounded to a multiple of 4) using each image's estimated border background median, preventing artificial vertical step edges.
- **Unicode NFC Normalization & Vocabulary:** All labels are normalized to Unicode NFC; index `0` is strictly reserved for the CTC `<BLANK>` token.
- **Controlled Handwriting Augmentation (Experiments B & C):** Applied only during training with conservative magnitudes to avoid clipping diacritics: small rotation (`±2.5°`, p=0.5), slight horizontal scaling (`0.92–1.08`) and shear (`±0.08`, p=0.5), brightness/contrast jitter (`±20`, `0.85–1.15`, p=0.6), slight Gaussian blur (`3x3`, p=0.25), Gaussian noise (p=0.25), and 2x2 morphological erosion/dilation (p=0.20) to simulate pen-thickness variation.

## 14. CRNN Architecture

The recognition model (`src/model.py`, 10,599,474 trainable parameters for `hidden_size=256`) follows a modular three-part CRNN pipeline:

1. **CNN Feature Extractor (6 Stages):** VGG-style `3x3` convolutional blocks with `BatchNorm2d` and `ReLU`. Stages 1–2 use `(2, 2)` max pooling (`H: 64 -> 16`, `W: W -> W/4`). Stages 3–5 use asymmetric `(2, 1)` max pooling (`H: 16 -> 2`, `W` unchanged at `W/4`) with `Dropout2d(0.10)` in Stage 4. Stage 6 applies a `(2, 1)` convolution to collapse height to `1`, producing feature maps of shape `(B, 512, 1, W/4)`.
2. **Map-to-Sequence & BiLSTM:** The height dimension is squeezed and permuted to `(T = W/4, B, 512)`. A 2-layer Bidirectional LSTM (`hidden_size=256` per direction, `dropout=0.25`) captures left-to-right and right-to-left context—crucial for Khmer visual-to-logical vowel ordering.
3. **Linear Classifier & Log-Softmax:** A fully connected layer projects `512 -> 114` classes followed by `log_softmax`, producing `(T, B, 114)` log-probabilities.

[FIGURE: reports/system_architecture.png | Figure 3: KhmerWrite AI end-to-end CRNN + CTC system architecture.]

## 15. CTC Algorithm

Connectionist Temporal Classification (Graves et al., 2006) enables end-to-end training without character-level bounding boxes. Given an input feature sequence of length `T` and target label sequence `y` of length `L <= T`, CTC introduces a `<BLANK>` symbol (`index 0`) and defines a many-to-one collapse function `B` that merges consecutive identical tokens and removes blanks. The conditional probability `P(y | x)` is computed as the sum over all valid alignments `pi` in `B^-1(y)` via the dynamic-programming forward-backward algorithm, and the training objective minimizes `-log P(y | x)`.

During training, we pass exact unpadded sequence lengths (`valid_width // 4`) to `nn.CTCLoss(blank=0, zero_infinity=True)` in `float32` precision (even under FP16 AMP) for numerical stability. During inference, **Greedy CTC Decoding** selects `argmax` at each valid timestep, collapses consecutive duplicates, and strips `<BLANK>` tokens.

## 16. Experimental Design

All experiments were executed on an **ASUS TUF Gaming F17** (Intel Core i7-13620H, NVIDIA RTX 4050 Laptop GPU 6GB VRAM, 32GB RAM, Windows 11) with PyTorch 2.11.0+cu126, AdamW (`weight_decay=1e-4`), gradient clipping (`5.0`), and `seed=42`. Model selection used **validation CER only**; the test set was strictly untouched during tuning.

- **Experiment A (Baseline):** CRNN (`hidden=256`), `batch_size=16`, `lr=1e-3`, `ReduceLROnPlateau`, **no data augmentation**.
- **Experiment B (Data Augmentation):** Identical to Baseline, with handwriting data augmentation enabled.
- **Experiment C1 (LR & Scheduler):** Augmentation + lower learning rate (`5e-4`) with `CosineAnnealingLR`.
- **Experiment C2 (Model Capacity):** Augmentation + wider BiLSTM (`hidden=384`, `dropout=0.30`, 13.78M parameters).
- **Experiment C3 (Batch Size & LR Scaling):** Augmentation + larger batch size (`32`) with scaled learning rate (`1.5e-3`).
- **Experiment D (Generalization & Robustness):** Evaluation of the winning checkpoint on the 14 unseen test pages, length-bucketed generalization analysis, and controlled domain-shift perturbations (rotation, low contrast, blur, stroke thickness).

## 17. Evaluation Metrics

- **Character Error Rate (CER):** Corpus-level Levenshtein edit distance over NFC-normalized Unicode characters divided by total reference characters (`(S + D + I) / N`).
- **Word Error Rate (WER) — Two Documented Khmer Tokenizations:** Because Khmer does not place spaces between words, we report both:
  1. **Khmer Orthographic Cluster WER:** Text is segmented via deterministic Unicode rules into orthographic syllable clusters (base consonant + optional *coeng*/subscripts + dependent vowels/diacritics). This is linguistically faithful to Khmer writing without relying on an external black-box word segmenter.
  2. **Whitespace/Punctuation Segment WER:** Text is split on spaces, zero-width spaces, and Khmer punctuation (`។ ៕ ៖ ៗ`), reflecting phrase/clause-level exactness.
- **Exact Line Accuracy:** Percentage of lines matching ground truth 100% character-for-character after NFC normalization.
- **Average Inference Time:** Mean single-line forward + greedy decode latency (ms/image) measured over 50 test images with CUDA synchronization.

## 18. Results

### 18.1 Validation Comparison (Experiments A, B, and C)

| Experiment | Augment | Hidden | Batch | LR | Params | Best Epoch | Val CER (%) | Val Cluster WER (%) | Val Segment WER (%) | Val Exact Acc (%) | Train Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exp A: Baseline | No | 256 | 16 | 1.0e-3 | 10.60M | 48 | 24.26% | 35.54% | 87.50% | 5.15% | 1,504.6 |
| Exp B: Augmentation | Yes | 256 | 16 | 1.0e-3 | 10.60M | 42 | 21.58% | 31.14% | 85.03% | 5.84% | 1,636.5 |
| Exp C1: LR=5e-4 + Cosine | Yes | 256 | 16 | 5.0e-4 | 10.60M | 47 | 21.57% | 31.78% | 83.95% | 3.09% | 1,750.9 |
| Exp C2: Hidden=384 | Yes | 384 | 16 | 1.0e-3 | 13.78M | 60 | 21.58% | 30.98% | 85.34% | 3.78% | 1,855.8 |
| **Exp C3: Batch=32, LR=1.5e-3** | **Yes** | **256** | **32** | **1.5e-3** | **10.60M** | **59** | **21.32%** | **31.01%** | **83.95%** | **4.47%** | **1,544.2** |

[FIGURE: outputs/experiments_comparison/val_cer_comparison.png | Figure 4: Validation CER (%) convergence across Experiments A, B, C1, C2, and C3.]

### 18.2 Final Held-Out Test Set Evaluation (`models/best_model.pt` from Exp C3)

| Metric | Held-Out Test Set (289 Lines, 14 Unseen Pages) |
|---|---:|
| Character Error Rate (CER) | **24.34%** |
| Khmer Orthographic Cluster WER | **33.11%** |
| Whitespace/Punctuation Segment WER | **81.05%** |
| Exact Line Accuracy | **4.84%** |
| Total Reference Characters | 13,054 |
| Substitutions / Deletions / Insertions | 1,202 / 1,622 / 353 |
| Average Single-Line Inference Time (RTX 4050 GPU) | **18.19 ms** (median 18.29 ms, p95 23.95 ms) |

### 18.3 Length-Bucketed Generalization & Sample Predictions

| Line Length Bucket | Samples | Test CER (%) | Exact Line Acc (%) |
|---|---:|---:|---:|
| Short (1–25 chars) | 61 | **14.59%** | **21.31%** |
| Medium (26–50 chars) | 107 | 21.78% | 0.93% |
| Long (51–80 chars) | 112 | 24.19% | 0.00% |
| Very Long (81+ chars) | 9 | 47.38% | 0.00% |

Selected exact predictions from the held-out test set (CER = 0.0%):
- `1496.jpg`: Ground Truth `1,អ្នកស្រុកខ្ញុំមានស្រែចម្ការ។` → Predicted `1,អ្នកស្រុកខ្ញុំមានស្រែចម្ការ។`
- `172.jpg`: Ground Truth `I ចូលពន្យល់ពាក្យ` → Predicted `I ចូលពន្យល់ពាក្យ`
- `192.jpg`: Ground Truth `ចោទនិងដោះស្រាយ។` → Predicted `ចោទនិងដោះស្រាយ។`
- `800.jpg`: Ground Truth `សេចក្តីអធិប្បាយ` → Predicted `សេចក្តីអធិប្បាយ`
- `1203.jpg`: Ground Truth `I ពន្យល់ពាក្យ` → Predicted `I ពន្យល់ពាក្យ`

[FIGURE: outputs/evaluation/test_error_analysis.png | Figure 5: Per-line CER distribution and line-length vs. CER relationship on the held-out test set.]

### 18.4 Experiment D: Generalization & Domain-Shift Robustness

| Test Condition (289 Held-Out Lines) | CER (%) | Delta vs. Clean | Cluster WER (%) | Segment WER (%) |
|---|---:|---:|---:|---:|
| Clean Held-Out Test (14 unseen pages) | 24.31% | — | 33.24% | 81.34% |
| Low-Contrast Scan (`0.75x + 45`) | 24.44% | +0.13% | 33.56% | 81.91% |
| Slight Camera Blur (`sigma=1.0`) | 24.97% | +0.66% | 34.01% | 81.20% |
| Thicker Pen Strokes (erode `2x2`) | 24.98% | +0.67% | 34.49% | 82.05% |
| Thinner Pen Strokes (dilate `2x2`) | 25.30% | +0.99% | 34.83% | 82.48% |
| Mild Rotation (`+2.5 deg`) | 29.56% | +5.25% | 39.44% | 83.33% |
| Mild Rotation (`-2.5 deg`) | 30.05% | +5.74% | 39.53% | 83.05% |

[FIGURE: experiments/generalization/generalization_robustness.png | Figure 6: Experiment D held-out generalization and domain-shift robustness.]

## 19. Discussion

1. **Impact of Data Augmentation (RQ2):** Controlled handwriting augmentation produced the single largest performance gain, cutting validation CER by 2.68 percentage points (24.26% → 21.58%, an 11.0% relative reduction) and dropping validation CTC loss from 1.6109 to 1.2106. With only 2,311 training lines, augmentation is essential to prevent overfitting to page-specific ink and slant styles.
2. **Hyperparameter Sensitivity (RQ3):** Increasing BiLSTM hidden size from 256 to 384 added 3.18M parameters (+30%) without improving validation CER (21.58%), indicating that dataset size—not model capacity—is the primary bottleneck. Conversely, increasing batch size to 32 with scaled LR (`1.5e-3`, Exp C3) yielded smoother BatchNorm statistics, faster training (25.7 min), and the best validation CER (**21.32%**).
3. **Error Patterns & Khmer Script Challenges (RQ4):**
   - **Deletions dominate (51.1% of edits):** Dense cursive strokes and small above/below vowels are occasionally missed by greedy CTC decoding.
   - **Visually similar Khmer pairs:** The top substitutions are `ន`↔`ទ` (11), `ល`↔`ស` (10), `ក`↔`ត` (10), `ដ`↔`ត` (9), `ស`↔`ប` (9), `ម`↔`ប` (9), `គ`↔`ក` (7), and small vowels `ឹ`↔`ិ` (5 each way)—all classic lookalike pairs in handwritten Khmer.
   - **Multi-line annotation noise in the test set:** Inspection of the worst test samples revealed that `2183.jpg` (165 chars) and `2185.jpg` (107 chars) contain multi-line ground-truth transcriptions paired with single-line crops, inflating CER in the `81+` char bucket (47.38%). Excluding such extreme outliers, performance on normal single lines (1–80 chars) ranges from 14.59% to 24.19% CER.
   - **Rotation sensitivity:** While photometric and stroke-width shifts degrade CER by <1%, a ±2.5° rotation raises CER by ~5.5%, because horizontal pooling assumes text lines are horizontally aligned.

## 20. Limitations

- **Limited dataset size and writer diversity:** 2,311 training lines from 118 pages limit generalization to radically different handwriting styles or unseen domain vocabularies. Additional external writer samples were not collected in this study; instead, unseen-page generalization and synthetic domain-shift stress tests were conducted on the held-out test split.
- **No external Khmer language model:** Greedy CTC decoding predicts characters purely from visual/BiLSTM probabilities without lexicon or n-gram language-model rescoring, which causes spelling errors on visually ambiguous consonants.
- **Skew sensitivity:** Without an explicit deskewing or Spatial Transformer Network (STN) preprocessor, tilted text lines degrade recognition accuracy.
- **Single-line scope:** The system expects pre-cropped text-line images rather than full multi-line pages.

## 21. Conclusion

This project successfully designed, implemented, trained, and evaluated **KhmerWrite AI**, a complete from-scratch CRNN + CTC system for handwritten Khmer text-line recognition in PyTorch. Through systematic experimentation on `Thareah/khmer-handwriting`, we demonstrated that Khmer-aware preprocessing (`H=64`, `W/4` asymmetric pooling, border-median padding), controlled handwriting data augmentation, and tuned mini-batch optimization (`batch=32`, `lr=1.5e-3`) achieve **21.32% validation CER** and **24.34% held-out test CER** (**33.11% Khmer Cluster WER**) at real-time speed (**18.19 ms/line** on RTX 4050). All source code, reproducible configs, trained weights, evaluation artifacts, and the standalone CLI tool (`predict.py`) are verified and ready for academic submission.

## 22. Future Work

1. **CTC Beam Search with Khmer Language Model:** Combine prefix beam search with a Khmer character/syllable n-gram or neural language model to resolve visually similar consonant confusions (`ន`/`ទ`, `ក`/`ត`, `ល`/`ស`).
2. **Automatic Deskewing / Spatial Transformer Network (STN):** Add baseline angle estimation or a lightweight STN before the CNN to eliminate the ~5.5% CER penalty under line rotation.
3. **Dataset Expansion & Multi-Writer Collection:** Augment training with additional handwritten Khmer samples from diverse writers and clean rare multi-line annotation anomalies.
4. **Modern Sequence Architectures:** Compare CRNN + CTC against hybrid CNN-Transformer encoders trained with CTC or attention-based decoders once larger training corpora are available.

## 23. References

1. Graves, A., Fernández, S., Gomez, F., & Schmidhuber, J. (2006). Connectionist temporal classification: Labelling unsegmented sequence data with recurrent neural networks. *Proceedings of the 23rd International Conference on Machine Learning (ICML)*, 369–376.
2. Shi, B., Bai, X., & Yao, C. (2017). An end-to-end trainable neural network for image-based sequence recognition and its application to scene text recognition. *IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)*, 39(11), 2298–2304.
3. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.
4. Schuster, M., & Paliwal, K. K. (1997). Bidirectional recurrent neural networks. *IEEE Transactions on Signal Processing*, 45(11), 2673–2681.
5. Simonyan, K., & Zisserman, A. (2015). Very deep convolutional networks for large-scale image recognition. *International Conference on Learning Representations (ICLR)*.
6. Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. *Proceedings of the 32nd International Conference on Machine Learning (ICML)*, 448–456.
7. Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *International Conference on Learning Representations (ICLR)*.
8. Valy, D., Verleysen, M., Chhun, S., & Burie, J.-C. (2017). A new Khmer palm leaf manuscript dataset for document analysis and recognition: SleukRith set. *Proceedings of the 4th International Workshop on Historical Document Imaging and Processing (HIP)*, 1–6.
9. Valy, D., Verleysen, M., Chhun, S., & Burie, J.-C. (2018). Character and text recognition of Khmer historical palm leaf manuscripts. *16th International Conference on Frontiers in Handwriting Recognition (ICFHR)*.
10. Paszke, A., Gross, S., Massa, F., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. *Advances in Neural Information Processing Systems (NeurIPS)*, 32.
11. The Unicode Consortium. *The Unicode Standard — Khmer Block (U+1780–U+17FF)*. https://unicode.org/charts/PDF/U1780.pdf
12. Thareah. (2026). *Khmer Handwriting Lines Dataset (`Thareah/khmer-handwriting`)*. Hugging Face Datasets. https://huggingface.co/datasets/Thareah/khmer-handwriting
