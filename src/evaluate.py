"""
Stage 7: Model Evaluation and Error Analysis for KhmerWrite AI.

Evaluates a trained CRNN + CTC checkpoint on a specified dataset split (default: held-out test set):
- Character Error Rate (CER)
- Word Error Rate (WER) - both whitespace/punctuation segment WER and Khmer orthographic cluster WER
- Exact Line Accuracy
- Average single-image inference time (ms)
- Error breakdown (substitutions, deletions, insertions, top character confusions)
- Length-bucketed generalization analysis
- Saves predictions CSV, JSON report, and error analysis plots
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from src.dataset import KhmerHandwritingDataset, ctc_collate_fn, load_split_records
from src.decode import ctc_greedy_decode
from src.metrics import (
    compute_cer,
    error_breakdown,
    evaluate_predictions,
    levenshtein_distance,
)
from src.model import CRNN, load_checkpoint
from src.preprocessing import ImagePreprocessor, pad_image_batch
from src.vocabulary import KhmerVocabulary, normalize_khmer_text


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint_path: Path,
    raw_dir: Path,
    split: str = "test",
    output_dir: Path | None = None,
    device_str: str = "auto",
    batch_size: int = 16,
) -> Dict[str, Any]:
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    model, ckpt = load_checkpoint(checkpoint_path, device=device)
    model.eval()
    vocab = KhmerVocabulary(ckpt["vocab_chars"])

    cfg = ckpt.get("config", {})
    data_cfg = cfg.get("data", {})
    img_height = int(data_cfg.get("img_height", 64))
    max_width = int(data_cfg.get("max_width", 1280))
    min_width = int(data_cfg.get("min_width", 32))

    preprocessor = ImagePreprocessor(
        img_height=img_height,
        max_width=max_width,
        min_width=min_width,
        augment=False,
    )
    records = load_split_records(raw_dir, split)
    dataset = KhmerHandwritingDataset(records, vocab, preprocessor)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=ctc_collate_fn,
    )

    all_ids: List[str] = []
    all_files: List[str] = []
    all_targets: List[str] = []
    all_preds: List[str] = []

    for batch in loader:
        images = batch["images"].to(device)
        log_probs = model(images)
        preds = ctc_greedy_decode(
            log_probs, vocab, input_lengths=batch["input_lengths"].tolist()
        )
        all_ids.extend(batch["ids"])
        all_files.extend(batch["file_names"])
        all_targets.extend(batch["texts"])
        all_preds.extend(preds)

    # Measure average single-image inference time (batch_size=1) on up to 50 samples
    sample_count = min(50, len(records))
    single_times_ms: List[float] = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    for rec in records[:sample_count]:
        tensor, width, pad_fill = preprocessor.process_file(rec["image_path"])
        b_img = pad_image_batch(
            [tensor], [width], [pad_fill], multiple_of=CRNN.WIDTH_DOWNSAMPLE_FACTOR
        ).to(device)
        out_len = CRNN.compute_output_lengths(torch.tensor([width], dtype=torch.long)).tolist()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        lp = model(b_img)
        _ = ctc_greedy_decode(lp, vocab, input_lengths=out_len)
        if device.type == "cuda":
            torch.cuda.synchronize()
        single_times_ms.append((time.perf_counter() - t0) * 1000.0)

    overall = evaluate_predictions(all_preds, all_targets)
    breakdown = error_breakdown(all_preds, all_targets, top_k=20)

    # Per-sample CER table
    rows = []
    for sid, fn, tgt, pred in zip(all_ids, all_files, all_targets, all_preds):
        t_norm = normalize_khmer_text(tgt)
        p_norm = normalize_khmer_text(pred)
        ed = levenshtein_distance(list(t_norm), list(p_norm))
        cer_i = ed / max(len(t_norm), 1)
        rows.append(
            {
                "id": sid,
                "file_name": fn,
                "target": t_norm,
                "prediction": p_norm,
                "target_len": len(t_norm),
                "pred_len": len(p_norm),
                "edit_distance": ed,
                "cer": round(cer_i, 5),
                "exact_match": int(t_norm == p_norm),
            }
        )
    df = pd.DataFrame(rows)

    # Generalization by line length bucket
    buckets = [(0, 25, "Short (1-25)"), (26, 50, "Medium (26-50)"), (51, 80, "Long (51-80)"), (81, 999, "Very Long (81+)")]
    length_analysis = []
    for lo, hi, label in buckets:
        sub = df[(df["target_len"] >= lo) & (df["target_len"] <= hi)]
        if len(sub) > 0:
            sub_cer = compute_cer(sub["prediction"].tolist(), sub["target"].tolist())
            length_analysis.append(
                {
                    "bucket": label,
                    "count": int(len(sub)),
                    "cer": round(sub_cer, 5),
                    "exact_acc": round(float(sub["exact_match"].mean()), 5),
                }
            )

    results = {
        "checkpoint": str(checkpoint_path),
        "split": split,
        "device": str(device),
        "num_parameters": model.count_parameters(),
        "metrics": {
            "cer": round(overall["cer"], 5),
            "wer_whitespace": round(overall["wer_whitespace"], 5),
            "wer_cluster": round(overall["wer_cluster"], 5),
            "exact_line_accuracy": round(overall["exact_line_accuracy"], 5),
            "num_samples": overall["num_samples"],
        },
        "inference_time_ms": {
            "mean": round(float(np.mean(single_times_ms)), 3),
            "median": round(float(np.median(single_times_ms)), 3),
            "p95": round(float(np.percentile(single_times_ms, 95)), 3),
            "measured_samples": sample_count,
        },
        "error_breakdown": breakdown,
        "length_bucket_analysis": length_analysis,
        "best_samples": df.sort_values(["cer", "target_len"], ascending=[True, False]).head(10).to_dict(orient="records"),
        "worst_samples": df.sort_values("cer", ascending=False).head(10).to_dict(orient="records"),
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_dir / f"{split}_predictions.csv", index=False, encoding="utf-8-sig")
        with open(output_dir / f"{split}_evaluation.json", "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        # Plot per-sample CER histogram & length vs CER scatter
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        axes[0].hist(df["cer"] * 100.0, bins=30, color="#2b5c8f", edgecolor="white")
        axes[0].axvline(overall["cer"] * 100.0, color="red", linestyle="--", label=f"Corpus CER: {overall['cer']*100:.2f}%")
        axes[0].set_title(f"Per-Line CER Distribution ({split} split)")
        axes[0].set_xlabel("Line CER (%)")
        axes[0].set_ylabel("Number of Lines")
        axes[0].legend()
        axes[0].grid(alpha=0.25)

        axes[1].scatter(df["target_len"], df["cer"] * 100.0, alpha=0.5, s=18, color="#d95f02")
        axes[1].set_title(f"Line Length vs. CER ({split} split)")
        axes[1].set_xlabel("Reference Text Length (Unicode chars)")
        axes[1].set_ylabel("Line CER (%)")
        axes[1].grid(alpha=0.25)

        plt.tight_layout()
        plt.savefig(output_dir / f"{split}_error_analysis.png", dpi=150)
        plt.close(fig)

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained CRNN + CTC model.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--raw-dir", type=str, default="data/raw")
    parser.add_argument("--split", type=str, default="test", choices=["train", "validation", "test"])
    parser.add_argument("--output-dir", type=str, default="outputs/evaluation")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    res = evaluate_checkpoint(
        checkpoint_path=Path(args.checkpoint),
        raw_dir=Path(args.raw_dir),
        split=args.split,
        output_dir=Path(args.output_dir),
        device_str=args.device,
        batch_size=args.batch_size,
    )
    print(f"\n=== Evaluation Results ({args.split}) ===")
    m = res["metrics"]
    print(f"Samples:               {m['num_samples']}")
    print(f"CER:                   {m['cer']*100:.2f}%")
    print(f"WER (Khmer clusters):  {m['wer_cluster']*100:.2f}%")
    print(f"WER (whitespace/seg):  {m['wer_whitespace']*100:.2f}%")
    print(f"Exact Line Accuracy:   {m['exact_line_accuracy']*100:.2f}%")
    print(f"Avg Inference Time:    {res['inference_time_ms']['mean']:.2f} ms/image ({res['device']})")


if __name__ == "__main__":
    main()
