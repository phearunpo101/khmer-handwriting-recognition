# KhmerWrite AI — Final Presentation Outline (12 Slides)

**Title:** Handwritten Khmer Text Recognition Using Convolutional Recurrent Neural Network (CRNN) and Connectionist Temporal Classification (CTC)  
**Presenter:** Year 3 ITE Student, Royal University of Phnom Penh (RUPP)  
**Course:** Introduction to AI and Machine Learning  

---

### Slide 1: Title Slide
- Project Name: **KhmerWrite AI**
- Full Research Title, Student Name, Department of Information Technology Engineering, RUPP.

### Slide 2: Motivation & Problem Statement
- Why digitizing handwritten Khmer matters (education, archives, administration).
- Why Khmer handwriting is hard: stacked subscripts (*coeng* `្`), multi-positional vowels/diacritics, no inter-word spaces, visual-to-Unicode reordering, lookalike consonants.

### Slide 3: Research Objectives & Scope
- Scope: Single handwritten Khmer text-line image → editable NFC Khmer Unicode text.
- From-scratch PyTorch CRNN + CTC (no pretrained OCR engine), optimized for RTX 4050 (6GB VRAM).

### Slide 4: Dataset Analysis (`Thareah/khmer-handwriting`)
- 2,891 lines across 147 scanned pages (`2,311` train / `291` val / `289` test), strictly page-separated.
- Verified integrity: 0 corrupt images, 0 duplicate hashes, 113 training chars + `<BLANK>` = 114 classes, 100% Khmer vocab coverage.
- Visual: `outputs/dataset_analysis/sample_lines.png`.

### Slide 5: Khmer-Aware Preprocessing & Data Augmentation
- Grayscale, aspect-ratio resize to `H = 64 px` (preserves stacked diacritics), normalize to `[-1, 1]`, border-median right padding.
- Handwriting-safe augmentation: small rotation (±2.5°), slight shear/stretch, brightness/contrast, blur, noise, pen-thickness morphology.

### Slide 6: CRNN + CTC Model Architecture
- 6-stage VGG-style CNN with asymmetric pooling (`W -> W/4`) → 2-layer BiLSTM (`hidden=256`) → Linear (`114` classes) → CTC Loss & Greedy Decoder.
- Why `W/4`: guarantees `T >= L` for dense Khmer Unicode sequences (0 CTC length violations).
- Visual: `reports/system_architecture.png`.

### Slide 7: Training Setup & Hardware Optimization
- RTX 4050 Laptop GPU (6GB VRAM), PyTorch 2.11+cu126, AMP mixed precision + `float32` CTC loss, AdamW, gradient clipping (`5.0`), early stopping, fixed `seed=42`.

### Slide 8: Experimental Comparison (Experiments A, B, C1–C3)
- Table comparing all 5 experiments:
  - Baseline (No Aug): **24.26% Val CER**
  - + Data Augmentation: **21.58% Val CER** (-2.68 pts, 11% relative gain!)
  - Best Config (Batch=32, LR=1.5e-3): **21.32% Val CER**
- Visual: `outputs/experiments_comparison/val_cer_comparison.png`.

### Slide 9: Held-Out Test Set Results (289 Unseen Lines)
- **CER:** `24.34%` | **Khmer Cluster WER:** `33.11%` | **Segment WER:** `81.05%` | **Exact Acc:** `4.84%` (`21.31%` on short lines 1–25 chars).
- **Speed:** `18.19 ms/line` (~55 lines/sec on GPU).
- Real exact Khmer predictions (`1,អ្នកស្រុកខ្ញុំមានស្រែចម្ការ។`, `សេចក្តីអធិប្បាយ`, `I ពន្យល់ពាក្យ`).

### Slide 10: Error Analysis & Generalization (Experiment D)
- Deletions (51.1%), Substitutions (37.8%), Insertions (11.1%).
- Top lookalike confusions: `ន↔ទ`, `ល↔ស`, `ក↔ត`, `ដ↔ត`, `ឹ↔ិ`.
- Robustness: invariant to low contrast (+0.13%), blur (+0.66%), stroke thickness (+0.67%–0.99%); sensitive to ±2.5° rotation (~30% CER).
- Visual: `experiments/generalization/generalization_robustness.png`.

### Slide 11: Live CLI Demo (`predict.py`)
- Show command: `python predict.py --image data/raw/test/1203.jpg --checkpoint models/best_model.pt --show-time`
- Output: `Recognized Khmer text: I ពន្យល់ពាក្យ`

### Slide 12: Limitations, Future Work & Conclusion
- Limitations: 2,311 training lines, no language model, skew sensitivity, rare multi-line ground-truth noise.
- Future work: CTC beam search + Khmer LM, deskewing/STN, larger multi-writer datasets.
- Q&A.
