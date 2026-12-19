"""
Generate clean, easy-to-read Microsoft Word (.docx) documents for KhmerWrite AI:
1. reports/KhmerWrite_AI_Simple_Guide.docx   (concise, easy-to-read project summary)
2. reports/KhmerWrite_AI_Research_Report.docx (full 23-section academic research report)

Usage:
    python -m src.build_docx_report
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Sequence

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


def _set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill_hex)
    tcPr.append(shd)


def _style_document(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Segoe UI"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.2

    for section in doc.sections:
        section.top_margin = Inches(0.85)
        section.bottom_margin = Inches(0.85)
        section.left_margin = Inches(0.9)
        section.right_margin = Inches(0.9)


def _add_title_banner(doc: Document, title: str, subtitle: str, meta_lines: Sequence[str]) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(title)
    r.bold = True
    r.font.size = Pt(20)
    r.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)

    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p2.paragraph_format.space_after = Pt(10)
    r2 = p2.add_run(subtitle)
    r2.italic = True
    r2.font.size = Pt(11.5)
    r2.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    for line in meta_lines:
        pm = doc.add_paragraph()
        pm.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pm.paragraph_format.space_after = Pt(2)
        rm = pm.add_run(line)
        rm.font.size = Pt(9.5)
        rm.font.color.rgb = RGBColor(0x33, 0x41, 0x55)

    doc.add_paragraph()


def _add_heading(doc: Document, text: str, level: int = 1) -> None:
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D) if level == 1 else RGBColor(0x0F, 0x4C, 0x81)


def _add_bullets(doc: Document, items: Sequence[str]) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(3)
        if "**" in item:
            parts = item.split("**")
            for i, part in enumerate(parts):
                run = p.add_run(part)
                if i % 2 == 1:
                    run.bold = True
        else:
            p.add_run(item)


def _add_table(doc: Document, headers: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    hdr_cells = table.rows[0].cells
    for idx, text in enumerate(headers):
        hdr_cells[idx].text = text
        _set_cell_shading(hdr_cells[idx], "1B365D")
        for p in hdr_cells[idx].paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(9)
                r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for r_idx, row in enumerate(rows):
        cells = table.rows[r_idx + 1].cells
        bg = "F8FAFC" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row):
            cells[c_idx].text = str(val)
            _set_cell_shading(cells[c_idx], bg)
            for p in cells[c_idx].paragraphs:
                for r in p.runs:
                    r.font.size = Pt(8.8)

    doc.add_paragraph()


def _add_image_if_exists(doc: Document, path: Path, caption: str, width_in: float = 6.2) -> None:
    if not path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(path), width=Inches(width_in))

    pc = doc.add_paragraph()
    pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pc.paragraph_format.space_after = Pt(8)
    rc = pc.add_run(caption)
    rc.italic = True
    rc.font.size = Pt(9)
    rc.font.color.rgb = RGBColor(0x47, 0x55, 0x69)


def build_simple_guide(root: Path, test_eval: dict, gen_rows: list) -> Path:
    """Create a concise, easy-to-read summary Word document."""
    doc = Document()
    _style_document(doc)

    _add_title_banner(
        doc,
        "KhmerWrite AI — Project Summary Guide",
        "Handwritten Khmer Text Recognition Using CRNN and CTC",
        [
            "Royal University of Phnom Penh (RUPP) — Year 3 Information Technology Engineering",
            "Course: Introduction to AI and Machine Learning | Framework: PyTorch (RTX 4050 6GB)",
        ],
    )

    _add_heading(doc, "1. What This Project Does", level=1)
    doc.add_paragraph(
        "KhmerWrite AI is a deep learning system that takes an image of a single handwritten "
        "Khmer text line and converts it into editable Khmer Unicode text. The model is built "
        "from scratch in PyTorch using a Convolutional Recurrent Neural Network (CRNN) trained "
        "with Connectionist Temporal Classification (CTC) loss — no pretrained OCR engine is used."
    )
    _add_bullets(
        doc,
        [
            "**Input:** One grayscale handwritten Khmer text-line image (variable width).",
            "**Output:** Recognized Khmer Unicode text (NFC normalized).",
            "**Model:** 6-stage VGG-style CNN + 2-layer Bidirectional LSTM + Linear Classifier + CTC (10.60M parameters).",
            "**Speed:** 18.19 ms per line on NVIDIA RTX 4050 Laptop GPU.",
        ],
    )

    _add_heading(doc, "2. Dataset Overview (Thareah/khmer-handwriting)", level=1)
    doc.add_paragraph(
        "We trained and evaluated on the open-source Thareah/khmer-handwriting dataset "
        "(147 scanned pages, 2,891 text-line images). Pages are strictly separated across splits "
        "so no page appears in more than one split."
    )
    _add_table(
        doc,
        ["Split", "Pages", "Lines", "Unique Chars", "Median Width (px)", "Median Text Length"],
        [
            ["Train", "118", "2,311", "113", "1,700", "45 chars"],
            ["Validation", "15", "291", "99", "1,713", "52 chars"],
            ["Test (Held-Out)", "14", "289", "98", "1,795", "45 chars"],
            ["Total", "147", "2,891", "113 (+1 blank = 114 classes)", "1,700", "45 chars"],
        ],
    )
    _add_bullets(
        doc,
        [
            "**Data quality verified:** 0 corrupt images, 0 empty labels, 0 non-NFC labels, 0 duplicate image hashes across splits.",
            "**Preprocessing:** Grayscale conversion, aspect-ratio resize to height = 64 px (max width 1,280 px), normalization to [-1, 1], and border-median right padding.",
            "**Why height = 64 px and W/4 downsampling?** Khmer stacks consonants (coeng ្), subscripts, and vowels vertically. Height 64 preserves fine diacritics while W/4 ensures enough CTC time steps (T >= L for 100% of lines).",
        ],
    )

    _add_heading(doc, "3. System Architecture", level=1)
    _add_image_if_exists(
        doc,
        root / "reports" / "system_architecture.png",
        "Figure 1: KhmerWrite AI end-to-end CRNN + CTC recognition pipeline.",
        width_in=6.3,
    )

    _add_heading(doc, "4. Experiments & Results", level=1)
    doc.add_paragraph(
        "Five controlled experiments were trained on the NVIDIA RTX 4050 GPU using identical "
        "random seeds (seed=42) and mixed-precision training (with float32 CTC loss for stability)."
    )
    _add_table(
        doc,
        ["Experiment", "Augment", "Hidden", "Batch", "LR", "Best Val CER", "Val Cluster WER", "Time"],
        [
            ["Exp A: Baseline", "No", "256", "16", "1.0e-3", "24.26%", "35.54%", "25.1 min"],
            ["Exp B: Data Augmentation", "Yes", "256", "16", "1.0e-3", "21.58%", "31.14%", "27.3 min"],
            ["Exp C1: LR=5e-4 + Cosine", "Yes", "256", "16", "5.0e-4", "21.57%", "31.78%", "29.2 min"],
            ["Exp C2: Hidden=384", "Yes", "384", "16", "1.0e-3", "21.58%", "30.98%", "30.9 min"],
            ["Exp C3: Batch=32, LR=1.5e-3 (Best)", "Yes", "256", "32", "1.5e-3", "21.32%", "31.01%", "25.7 min"],
        ],
    )
    _add_bullets(
        doc,
        [
            "**Biggest gain came from Data Augmentation:** Adding small rotations (±2.5°), slight shear/stretch, brightness/contrast jitter, blur, noise, and pen-thickness morphology reduced Validation CER from **24.26% to 21.58%** (-2.68 points, 11% relative error reduction).",
            "**Best overall model (Exp C3):** Batch size 32 with LR 1.5e-3 achieved **21.32% Validation CER** and trained faster (25.7 min).",
        ],
    )
    _add_image_if_exists(
        doc,
        root / "outputs" / "experiments_comparison" / "val_cer_comparison.png",
        "Figure 2: Validation CER (%) learning curves across all 5 experiments.",
        width_in=6.0,
    )

    _add_heading(doc, "5. Final Held-Out Test Set Performance (289 Unseen Lines)", level=1)
    m = test_eval["metrics"]
    inf = test_eval["inference_time_ms"]
    _add_table(
        doc,
        ["Metric", "Held-Out Test Result", "Meaning"],
        [
            ["Character Error Rate (CER)", f"{m['cer']*100:.2f}%", "Average character edit errors per reference character"],
            ["Khmer Cluster WER", f"{m['wer_cluster']*100:.2f}%", "Error rate over Khmer orthographic syllable clusters"],
            ["Segment WER (Whitespace/Punct)", f"{m['wer_whitespace']*100:.2f}%", "Error rate over space/punctuation-separated phrases"],
            ["Exact Line Accuracy (All Lines)", f"{m['exact_line_accuracy']*100:.2f}%", "Lines matching ground truth 100% character-for-character"],
            ["Short Lines (1–25 chars) CER / Exact", "14.59% / 21.31%", "Strong accuracy on shorter handwritten lines"],
            ["Avg Inference Time (GPU)", f"{inf['mean']:.2f} ms / image", "Real-time capable (~55 lines/sec on RTX 4050)"],
        ],
    )

    _add_heading(doc, "6. Sample Real Predictions (Held-Out Test Set)", level=1)
    sample_rows = []
    for s in test_eval["best_samples"][:6]:
        sample_rows.append([s["file_name"], s["target"], s["prediction"], f"{s['cer']*100:.1f}%"])
    _add_table(doc, ["Image", "Ground Truth (Khmer)", "Model Prediction", "CER"], sample_rows)

    _add_heading(doc, "7. Error Analysis & Robustness (Experiment D)", level=1)
    bd = test_eval["error_breakdown"]
    _add_bullets(
        doc,
        [
            f"**Error types (13,054 test chars):** {bd['deletions']} deletions (51.1%), {bd['substitutions']} substitutions (37.8%), and {bd['insertions']} insertions (11.1%).",
            "**Most common visual confusions:** ន↔ទ (11), ល↔ស (10), ក↔ត (10), ដ↔ត (9), ស↔ប (9), ម↔ប (9), and small above-base vowels ឹ↔ិ (5 each way).",
            "**Robustness to scan & pen variations:** Low-contrast scans (+0.13% CER), slight blur (+0.66%), and thicker/thinner pen strokes (+0.67% to +0.99%) barely affected accuracy.",
            "**Key sensitivity:** Mild rotation (±2.5°) increased CER to ~29.6%–30.1%, showing that line deskewing is a high-value improvement for future work.",
            "**Dataset noise discovered:** A few very long test samples (e.g., 2183.jpg with 165 chars) contain multi-line ground-truth transcriptions, driving the 81+ char bucket CER to 47.38%.",
        ],
    )
    _add_image_if_exists(
        doc,
        root / "experiments" / "generalization" / "generalization_robustness.png",
        "Figure 3: Held-out generalization and domain-shift robustness (Experiment D).",
        width_in=6.0,
    )

    _add_heading(doc, "8. How to Run KhmerWrite AI", level=1)
    _add_bullets(
        doc,
        [
            "**Recognize a single image:** python predict.py --image data/raw/test/1203.jpg --checkpoint models/best_model.pt",
            "**Evaluate on test set:** python -m src.evaluate --checkpoint models/best_model.pt --split test",
            "**Retrain best model:** python -m src.train --config configs/exp_c3_batch32_lr15e4.yaml",
        ],
    )

    out_path = root / "reports" / "KhmerWrite_AI_Simple_Guide.docx"
    doc.save(out_path)
    return out_path


def build_full_report_docx(root: Path, md_path: Path) -> Path:
    """Convert the 23-section Markdown research report into a formatted .docx file."""
    doc = Document()
    _style_document(doc)

    _add_title_banner(
        doc,
        "KhmerWrite AI",
        "Handwritten Khmer Text Recognition Using Convolutional Recurrent Neural Network (CRNN) and Connectionist Temporal Classification (CTC)",
        [
            "Individual Machine Learning Final Project Report",
            "Year 3 Information Technology Engineering — Royal University of Phnom Penh (RUPP)",
            "Course: Introduction to AI and Machine Learning",
        ],
    )

    lines = md_path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line:
            i += 1
            continue

        # Skip top markdown H1 title since we already added a styled cover banner
        if i < 5 and line.startswith("# "):
            i += 1
            continue

        # Markdown table block
        if line.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|---"):
            headers = [c.strip() for c in line.strip("|").split("|")]
            i += 2
            rows: List[List[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                row = [c.strip().replace("**", "") for c in lines[i].strip().strip("|").split("|")]
                rows.append(row)
                i += 1
            _add_table(doc, headers, rows)
            continue

        # Image placeholder tag: [FIGURE: path | caption]
        if line.startswith("[FIGURE:"):
            inner = line[len("[FIGURE:") : -1].strip()
            rel_path, caption = [p.strip() for p in inner.split("|", 1)]
            _add_image_if_exists(doc, root / rel_path, caption, width_in=6.1)
            i += 1
            continue

        if line.startswith("## "):
            _add_heading(doc, line[3:].strip(), level=1)
        elif line.startswith("### "):
            _add_heading(doc, line[4:].strip(), level=2)
        elif line.startswith("- ") or line.startswith("* "):
            bullets = []
            while i < len(lines) and (lines[i].startswith("- ") or lines[i].startswith("* ")):
                bullets.append(lines[i][2:].strip())
                i += 1
            _add_bullets(doc, bullets)
            continue
        else:
            p = doc.add_paragraph()
            parts = line.split("**")
            for idx, part in enumerate(parts):
                run = p.add_run(part)
                if idx % 2 == 1:
                    run.bold = True
        i += 1

    out_path = root / "reports" / "KhmerWrite_AI_Research_Report.docx"
    doc.save(out_path)
    return out_path


def main():
    root = Path(__file__).resolve().parent.parent
    with open(root / "outputs" / "evaluation" / "test_evaluation.json", "r", encoding="utf-8") as f:
        test_eval = json.load(f)
    with open(
        root / "experiments" / "generalization" / "generalization_stress_test.json",
        "r",
        encoding="utf-8",
    ) as f:
        gen_rows = json.load(f)

    simple_path = build_simple_guide(root, test_eval, gen_rows)
    print(f"Created simple readable DOCX: {simple_path}")

    md_path = root / "reports" / "research_report.md"
    if md_path.exists():
        full_path = build_full_report_docx(root, md_path)
        print(f"Created full academic report DOCX: {full_path}")


if __name__ == "__main__":
    main()
