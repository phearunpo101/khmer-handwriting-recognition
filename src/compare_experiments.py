"""
Aggregate and compare results across all KhmerWrite AI experiments.
Generates comparison table (CSV & Markdown) and comparative validation CER plot.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


EXPERIMENT_DIRS = [
    ("Exp A: Baseline (No Aug)", Path("experiments/baseline")),
    ("Exp B: Data Augmentation", Path("experiments/augmentation")),
    ("Exp C1: LR=5e-4 + Cosine", Path("experiments/hyperparameters/c1_lr5e4_cosine")),
    ("Exp C2: Hidden=384", Path("experiments/hyperparameters/c2_hidden384")),
    ("Exp C3: Batch=32, LR=1.5e-3", Path("experiments/hyperparameters/c3_batch32_lr15e4")),
]


def compare_experiments(output_dir: Path = Path("outputs/experiments_comparison")) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict] = []

    fig, ax = plt.subplots(figsize=(10, 5.5))
    plotted = 0

    for label, exp_dir in EXPERIMENT_DIRS:
        summary_path = exp_dir / "train_summary.json"
        log_path = exp_dir / "training_log.csv"
        if not summary_path.exists():
            print(f"Skipping missing experiment: {exp_dir}")
            continue

        with open(summary_path, "r", encoding="utf-8") as f:
            s = json.load(f)

        rows.append(
            {
                "Experiment": label,
                "Augment": "Yes" if s["augment"] else "No",
                "Hidden": s["hidden_size"],
                "Batch": s["batch_size"],
                "LR": s["learning_rate"],
                "Params": s["num_parameters"],
                "Best Epoch": s["best_epoch"],
                "Epochs": s["epochs_completed"],
                "Val CER (%)": round(s["best_val_cer"] * 100.0, 2),
                "Val Cluster WER (%)": round(s["best_val_wer_cluster"] * 100.0, 2),
                "Val Segment WER (%)": round(s["best_val_wer_whitespace"] * 100.0, 2),
                "Val Exact Acc (%)": round(s["best_val_exact_acc"] * 100.0, 2),
                "Train Time (s)": round(s["total_training_sec"], 1),
                "Checkpoint": str(exp_dir / "best_model.pt"),
            }
        )

        if log_path.exists():
            log_df = pd.read_csv(log_path)
            ax.plot(log_df["epoch"], log_df["val_cer"] * 100.0, label=f"{label} (best {s['best_val_cer']*100:.2f}%)", linewidth=1.8)
            plotted += 1

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("Val CER (%)", ascending=True).reset_index(drop=True)
        df.to_csv(output_dir / "experiment_comparison.csv", index=False, encoding="utf-8-sig")

        md_table = df.drop(columns=["Checkpoint"]).to_markdown(index=False)
        with open(output_dir / "experiment_comparison.md", "w", encoding="utf-8") as f:
            f.write("# KhmerWrite AI — Experimental Comparison Table\n\n")
            f.write(md_table + "\n")
        print(md_table)

    if plotted > 0:
        ax.set_title("Validation CER (%) Across Experiments")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation CER (%)")
        ax.legend(fontsize=8.5)
        ax.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(output_dir / "val_cer_comparison.png", dpi=150)
    plt.close(fig)
    return df


if __name__ == "__main__":
    compare_experiments()
