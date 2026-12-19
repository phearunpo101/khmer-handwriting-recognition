"""
Stage 2: Comprehensive Dataset Analysis for Thareah/khmer-handwriting.

Inspects all splits (train, validation, test):
- Sample counts, missing/corrupt images, empty labels
- Exact duplicate image hashes and duplicate text overlaps across splits
- Image width, height, and aspect ratio statistics
- Transcription length statistics and CTC length compatibility check
- Unicode NFC verification and character frequency distribution
- Vocabulary creation (saved to data/processed/vocab.json)
- Visualizations saved to outputs/dataset_analysis/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.dataset import load_split_records
from src.model import CRNN
from src.vocabulary import KhmerVocabulary, normalize_khmer_text


def md5_file(path: str | Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def analyze_dataset(
    raw_dir: Path,
    processed_dir: Path,
    output_dir: Path,
    target_height: int = 64,
    max_width: int = 1280,
) -> Dict:
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    splits = ("train", "validation", "test")
    split_records: Dict[str, List[Dict[str, str]]] = {}
    all_rows = []
    split_summaries = {}
    split_hashes: Dict[str, set] = {}
    split_texts: Dict[str, set] = {}
    split_chars: Dict[str, Counter] = {}

    for split in splits:
        records = load_split_records(raw_dir, split)
        split_records[split] = records
        hashes = set()
        texts_set = set()
        char_counter = Counter()

        corrupt_count = 0
        empty_text_count = 0
        non_nfc_count = 0
        ctc_short_count = 0
        widths, heights, aspect_ratios, text_lens, scaled_widths = [], [], [], [], []
        modes = Counter()

        # Also check raw un-normalized text for NFC compliance
        meta_path = raw_dir / split / "metadata.jsonl"
        raw_texts_by_fname = {}
        with open(meta_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    fn = obj.get("file_name") or obj.get("image")
                    raw_texts_by_fname[fn] = obj.get("text", "")

        for rec in records:
            img_path = Path(rec["image_path"])
            raw_t = raw_texts_by_fname.get(rec["file_name"], rec["text"])
            if raw_t != unicodedata.normalize("NFC", raw_t):
                non_nfc_count += 1

            text = rec["text"]
            if not text:
                empty_text_count += 1

            try:
                with Image.open(img_path) as im:
                    w, h = im.size
                    modes[im.mode] += 1
            except Exception:
                corrupt_count += 1
                continue

            file_hash = md5_file(img_path)
            hashes.add(file_hash)
            texts_set.add(text)
            char_counter.update(text)

            ar = w / float(h)
            scaled_w = min(max_width, max(32, int(round(w * (target_height / float(h))))))
            t_steps = scaled_w // CRNN.WIDTH_DOWNSAMPLE_FACTOR
            if t_steps < len(text):
                ctc_short_count += 1

            widths.append(w)
            heights.append(h)
            aspect_ratios.append(ar)
            text_lens.append(len(text))
            scaled_widths.append(scaled_w)

            all_rows.append(
                {
                    "split": split,
                    "id": rec["id"],
                    "file_name": rec["file_name"],
                    "width": w,
                    "height": h,
                    "aspect_ratio": round(ar, 3),
                    "scaled_width_h64": scaled_w,
                    "ctc_timesteps": t_steps,
                    "text_length": len(text),
                    "md5": file_hash,
                    "text": text,
                }
            )

        split_hashes[split] = hashes
        split_texts[split] = texts_set
        split_chars[split] = char_counter

        split_summaries[split] = {
            "num_samples": len(records),
            "unique_image_hashes": len(hashes),
            "within_split_duplicate_images": len(records) - len(hashes),
            "corrupt_images": corrupt_count,
            "empty_transcriptions": empty_text_count,
            "non_nfc_raw_labels": non_nfc_count,
            "image_modes": dict(modes),
            "unique_chars": len(char_counter),
            "total_chars": int(sum(char_counter.values())),
            "width": {
                "min": int(np.min(widths)),
                "median": float(np.median(widths)),
                "mean": float(np.mean(widths)),
                "p95": float(np.percentile(widths, 95)),
                "max": int(np.max(widths)),
            },
            "height": {
                "min": int(np.min(heights)),
                "median": float(np.median(heights)),
                "mean": float(np.mean(heights)),
                "p95": float(np.percentile(heights, 95)),
                "max": int(np.max(heights)),
            },
            "aspect_ratio": {
                "min": float(np.min(aspect_ratios)),
                "median": float(np.median(aspect_ratios)),
                "mean": float(np.mean(aspect_ratios)),
                "p95": float(np.percentile(aspect_ratios, 95)),
                "max": float(np.max(aspect_ratios)),
            },
            "text_length": {
                "min": int(np.min(text_lens)),
                "median": float(np.median(text_lens)),
                "mean": float(np.mean(text_lens)),
                "p95": float(np.percentile(text_lens, 95)),
                "max": int(np.max(text_lens)),
            },
            "ctc_timesteps_shorter_than_label": ctc_short_count,
        }

    # Cross-split integrity checks
    cross_split = {
        "image_hash_overlap_train_val": len(split_hashes["train"] & split_hashes["validation"]),
        "image_hash_overlap_train_test": len(split_hashes["train"] & split_hashes["test"]),
        "image_hash_overlap_val_test": len(split_hashes["validation"] & split_hashes["test"]),
        "exact_text_overlap_train_val": len(split_texts["train"] & split_texts["validation"]),
        "exact_text_overlap_train_test": len(split_texts["train"] & split_texts["test"]),
        "val_chars_unseen_in_train": sorted(
            list(set(split_chars["validation"].keys()) - set(split_chars["train"].keys()))
        ),
        "test_chars_unseen_in_train": sorted(
            list(set(split_chars["test"].keys()) - set(split_chars["train"].keys()))
        ),
    }

    # Build vocabulary from training split (no test leakage)
    train_texts = [r["text"] for r in split_records["train"]]
    vocab = KhmerVocabulary.from_texts(train_texts)
    vocab_path = processed_dir / "vocab.json"
    vocab.save(vocab_path)

    # Save full metadata table
    df = pd.DataFrame(all_rows)
    df.to_csv(processed_dir / "dataset_metadata.csv", index=False, encoding="utf-8-sig")

    # Save character frequency table
    total_char_counts = Counter()
    for split in splits:
        total_char_counts.update(split_chars[split])

    char_rows = []
    for ch, cnt in total_char_counts.most_common():
        char_rows.append(
            {
                "char": ch,
                "codepoint": f"U+{ord(ch):04X}",
                "unicode_name": unicodedata.name(ch, "UNKNOWN"),
                "total_count": cnt,
                "train_count": split_chars["train"].get(ch, 0),
                "val_count": split_chars["validation"].get(ch, 0),
                "test_count": split_chars["test"].get(ch, 0),
                "in_train_vocab": ch in vocab.char_to_idx,
            }
        )
    char_df = pd.DataFrame(char_rows)
    char_df.to_csv(output_dir / "character_distribution.csv", index=False, encoding="utf-8-sig")

    summary = {
        "dataset": "Thareah/khmer-handwriting",
        "total_samples": len(df),
        "train_vocab_size_without_blank": len(vocab.chars),
        "train_vocab_num_classes_with_blank": vocab.num_classes,
        "splits": split_summaries,
        "cross_split_integrity": cross_split,
    }
    with open(output_dir / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # --- Visualizations ---
    # 1. Sample images grid (8 training examples)
    fig, axes = plt.subplots(8, 1, figsize=(12, 11))
    sample_recs = split_records["train"][:8]
    for ax, rec in zip(axes, sample_recs):
        with Image.open(rec["image_path"]) as im:
            ax.imshow(np.array(im.convert("L")), cmap="gray")
        ax.set_title(
            f"ID: {rec['id']} | Size: {im.size[0]}x{im.size[1]} | Label len: {len(rec['text'])} chars",
            fontsize=9,
            loc="left",
        )
        ax.axis("off")
    plt.suptitle("Sample Handwritten Khmer Text-Line Images (Train Split)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "sample_lines.png", dpi=150)
    plt.close(fig)

    # 2. Image dimension & text length distributions
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for split, color in zip(splits, ["#1f77b4", "#ff7f0e", "#2ca02c"]):
        sub = df[df["split"] == split]
        axes[0, 0].hist(sub["width"], bins=35, alpha=0.55, label=split, color=color)
        axes[0, 1].hist(sub["height"], bins=35, alpha=0.55, label=split, color=color)
        axes[1, 0].hist(sub["aspect_ratio"], bins=35, alpha=0.55, label=split, color=color)
        axes[1, 1].hist(sub["text_length"], bins=35, alpha=0.55, label=split, color=color)

    axes[0, 0].set_title("Raw Image Width Distribution (px)")
    axes[0, 0].set_xlabel("Width (px)")
    axes[0, 1].set_title("Raw Image Height Distribution (px)")
    axes[0, 1].set_xlabel("Height (px)")
    axes[1, 0].set_title("Aspect Ratio (Width / Height) Distribution")
    axes[1, 0].set_xlabel("Aspect Ratio")
    axes[1, 1].set_title("Transcription Length Distribution (Unicode chars)")
    axes[1, 1].set_xlabel("Characters per Line")
    for ax in axes.flat:
        ax.set_ylabel("Count")
        ax.legend()
        ax.grid(alpha=0.25)
    plt.suptitle("Khmer Handwriting Dataset Distributions Across Splits", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "dimension_and_length_distributions.png", dpi=150)
    plt.close(fig)

    # 3. Top 30 characters frequency (labeled by Unicode codepoint + short name for universal font rendering)
    top30 = char_df.head(30)
    labels = [
        f"{row['codepoint']} ({row['unicode_name'].replace('KHMER LETTER ', '').replace('KHMER VOWEL SIGN ', 'V:').replace('KHMER SIGN ', 'S:')[:14]})"
        for _, row in top30.iterrows()
    ]
    fig, ax = plt.subplots(figsize=(12, 7))
    y_pos = np.arange(len(top30))
    ax.barh(y_pos, top30["total_count"], color="#2b5c8f")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Character Frequency (All Splits)")
    ax.set_title("Top 30 Most Frequent Unicode Characters in Thareah/khmer-handwriting")
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "top30_character_frequency.png", dpi=150)
    plt.close(fig)

    print(f"Dataset analysis complete. Summary saved to: {output_dir / 'dataset_summary.json'}")
    print(f"Vocabulary saved to: {vocab_path} ({vocab.num_classes} classes including <BLANK>)")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Analyze Thareah/khmer-handwriting dataset.")
    parser.add_argument("--raw-dir", type=str, default="data/raw")
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--output-dir", type=str, default="outputs/dataset_analysis")
    parser.add_argument("--img-height", type=int, default=64)
    parser.add_argument("--max-width", type=int, default=1280)
    args = parser.parse_args()

    summary = analyze_dataset(
        raw_dir=Path(args.raw_dir),
        processed_dir=Path(args.processed_dir),
        output_dir=Path(args.output_dir),
        target_height=args.img_height,
        max_width=args.max_width,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
