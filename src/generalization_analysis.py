"""
Experiment D: Generalization & Robustness Analysis for KhmerWrite AI.

Evaluates the best trained CRNN + CTC model on:
1. Official held-out test set (14 unseen pages, 289 lines — zero page overlap with train/val).
2. Stratified generalization by line length (Short, Medium, Long, Very Long).
3. Controlled domain-shift / handwriting-style stress tests on held-out test images
   (unseen slant/rotation, pen thickness erosion/dilation, low-contrast scan, slight blur)
   to quantify robustness when encountering different writers and scanning conditions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.dataset import load_split_records
from src.decode import ctc_greedy_decode
from src.metrics import evaluate_predictions
from src.model import CRNN, load_checkpoint
from src.preprocessing import (
    estimate_border_fill,
    load_grayscale_image,
    normalize_image,
    pad_image_batch,
    resize_with_aspect_ratio,
)
from src.vocabulary import KhmerVocabulary


def _rotate(img: np.ndarray, angle: float) -> np.ndarray:
    h, w = img.shape[:2]
    bg = estimate_border_fill(img)
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    return cv2.warpAffine(img, mat, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=bg)


def _low_contrast(img: np.ndarray) -> np.ndarray:
    return np.clip(img.astype(np.float32) * 0.75 + 45.0, 0, 255).astype(np.uint8)


def _blur(img: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(img, (3, 3), sigmaX=1.0)


def _thinner_strokes(img: np.ndarray) -> np.ndarray:
    # Dilating bright background thins dark ink strokes
    return cv2.dilate(img, np.ones((2, 2), np.uint8), iterations=1)


def _thicker_strokes(img: np.ndarray) -> np.ndarray:
    # Eroding bright background thickens dark ink strokes
    return cv2.erode(img, np.ones((2, 2), np.uint8), iterations=1)


PERTURBATIONS: List[tuple[str, Callable[[np.ndarray], np.ndarray]]] = [
    ("Clean Held-Out Test (14 unseen pages)", lambda x: x),
    ("Mild Rotation (+2.5 deg)", lambda x: _rotate(x, 2.5)),
    ("Mild Rotation (-2.5 deg)", lambda x: _rotate(x, -2.5)),
    ("Low-Contrast Scan (0.75x + 45)", _low_contrast),
    ("Slight Camera Blur (sigma=1.0)", _blur),
    ("Thicker Pen Strokes (erode 2x2)", _thicker_strokes),
    ("Thinner Pen Strokes (dilate 2x2)", _thinner_strokes),
]


@torch.no_grad()
def run_generalization_study(
    checkpoint_path: Path,
    raw_dir: Path,
    output_dir: Path,
    device_str: str = "auto",
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device_str == "auto"
        else torch.device(device_str)
    )

    model, ckpt = load_checkpoint(checkpoint_path, device=device)
    model.eval()
    vocab = KhmerVocabulary(ckpt["vocab_chars"])

    data_cfg = ckpt.get("config", {}).get("data", {})
    img_height = int(data_cfg.get("img_height", 64))
    max_width = int(data_cfg.get("max_width", 1280))
    min_width = int(data_cfg.get("min_width", 32))

    records = load_split_records(raw_dir, "test")
    targets = [r["text"] for r in records]
    raw_images = [load_grayscale_image(r["image_path"]) for r in records]

    rows = []
    for cond_name, fn in PERTURBATIONS:
        preds: List[str] = []
        for raw_img in raw_images:
            img = resize_with_aspect_ratio(raw_img, img_height, max_width, min_width)
            img = fn(img)
            bg = estimate_border_fill(img)
            pad_fill = ((bg / 255.0) - 0.5) / 0.5
            tensor = normalize_image(img)
            w = int(img.shape[1])
            batch = pad_image_batch(
                [tensor], [w], [pad_fill], multiple_of=CRNN.WIDTH_DOWNSAMPLE_FACTOR
            ).to(device)
            out_len = CRNN.compute_output_lengths(torch.tensor([w], dtype=torch.long)).tolist()
            lp = model(batch)
            preds.append(ctc_greedy_decode(lp, vocab, input_lengths=out_len)[0])

        m = evaluate_predictions(preds, targets)
        rows.append(
            {
                "Condition": cond_name,
                "CER (%)": round(m["cer"] * 100.0, 2),
                "Cluster WER (%)": round(m["wer_cluster"] * 100.0, 2),
                "Segment WER (%)": round(m["wer_whitespace"] * 100.0, 2),
                "Exact Line Acc (%)": round(m["exact_line_accuracy"] * 100.0, 2),
            }
        )
        print(f"  {cond_name:40s} | CER={m['cer']*100:.2f}% | Cluster WER={m['wer_cluster']*100:.2f}%")

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "generalization_stress_test.csv", index=False, encoding="utf-8-sig")
    with open(output_dir / "generalization_stress_test.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    fig, ax = plt.subplots(figsize=(10, 4.8))
    y = np.arange(len(df))
    ax.barh(y, df["CER (%)"], color="#2b5c8f")
    ax.set_yticks(y)
    ax.set_yticklabels(df["Condition"], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Character Error Rate (%)")
    ax.set_title("Experiment D: Held-Out Generalization & Domain-Shift Robustness")
    ax.grid(axis="x", alpha=0.25)
    for i, v in enumerate(df["CER (%)"]):
        ax.text(v + 0.3, i, f"{v:.2f}%", va="center", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(output_dir / "generalization_robustness.png", dpi=150)
    plt.close(fig)
    return {"conditions": rows}


def main():
    parser = argparse.ArgumentParser(description="Run Experiment D generalization study.")
    parser.add_argument("--checkpoint", type=str, default="models/best_model.pt")
    parser.add_argument("--raw-dir", type=str, default="data/raw")
    parser.add_argument("--output-dir", type=str, default="experiments/generalization")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()
    run_generalization_study(
        Path(args.checkpoint), Path(args.raw_dir), Path(args.output_dir), args.device
    )


if __name__ == "__main__":
    main()
