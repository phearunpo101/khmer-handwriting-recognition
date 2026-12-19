"""
Stage 5: Complete Training Pipeline for KhmerWrite AI (CRNN + CTC).

Features:
- Reproducible random seeds
- GPU acceleration with mixed precision (AMP) and float32 CTC loss for stability
- Configurable YAML hyperparameters with CLI overrides
- AdamW optimizer, LR scheduling (ReduceLROnPlateau / CosineAnnealingLR), gradient clipping
- Best-model checkpoint selection by validation CER + early stopping
- Structured CSV/JSON logs and training curve visualizations
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from src.dataset import KhmerHandwritingDataset, ctc_collate_fn, load_split_records
from src.decode import ctc_greedy_decode
from src.metrics import evaluate_predictions
from src.model import CRNN, save_checkpoint
from src.preprocessing import HandwritingAugmenter, ImagePreprocessor
from src.vocabulary import BLANK_IDX, KhmerVocabulary


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_augmenter(cfg: Dict[str, Any]) -> HandwritingAugmenter:
    aug_cfg = cfg.get("augmentation", {})
    return HandwritingAugmenter(
        rotation_deg=float(aug_cfg.get("rotation_deg", 2.5)),
        rotation_prob=float(aug_cfg.get("rotation_prob", 0.5)),
        shear_range=float(aug_cfg.get("shear_range", 0.08)),
        scale_x_range=tuple(aug_cfg.get("scale_x_range", [0.92, 1.08])),
        geometric_prob=float(aug_cfg.get("geometric_prob", 0.5)),
        brightness_delta=float(aug_cfg.get("brightness_delta", 20.0)),
        contrast_range=tuple(aug_cfg.get("contrast_range", [0.85, 1.15])),
        photometric_prob=float(aug_cfg.get("photometric_prob", 0.6)),
        blur_prob=float(aug_cfg.get("blur_prob", 0.25)),
        noise_prob=float(aug_cfg.get("noise_prob", 0.25)),
        morph_prob=float(aug_cfg.get("morph_prob", 0.20)),
    )


def train_one_epoch(
    model: CRNN,
    loader: DataLoader,
    criterion: nn.CTCLoss,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    grad_clip: float,
    use_amp: bool,
    epoch: int = 1,
    total_epochs: int = 1,
) -> float:
    model.train()
    total_loss = 0.0
    num_batches = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch:02d}/{total_epochs:02d} [Train]", leave=False)
    for batch in pbar:
        images = batch["images"].to(device, non_blocking=True)
        targets = batch["targets"].to(device, non_blocking=True)
        input_lengths = batch["input_lengths"].to(device, non_blocking=True)
        target_lengths = batch["target_lengths"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            log_probs = model(images)

        # Compute CTC loss in float32 for numerical stability
        loss = criterion(log_probs.float(), targets, input_lengths, target_lengths)

        if not torch.isfinite(loss):
            continue

        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        loss_val = float(loss.item())
        total_loss += loss_val
        num_batches += 1
        pbar.set_postfix(loss=f"{total_loss / num_batches:.4f}")

    return total_loss / max(num_batches, 1)


@torch.no_grad()
def validate(
    model: CRNN,
    loader: DataLoader,
    criterion: nn.CTCLoss,
    vocab: KhmerVocabulary,
    device: torch.device,
    use_amp: bool,
) -> Tuple[float, Dict[str, float]]:
    model.eval()
    total_loss = 0.0
    num_batches = 0
    all_preds: List[str] = []
    all_targets: List[str] = []

    for batch in loader:
        images = batch["images"].to(device, non_blocking=True)
        targets = batch["targets"].to(device, non_blocking=True)
        input_lengths = batch["input_lengths"].to(device, non_blocking=True)
        target_lengths = batch["target_lengths"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            log_probs = model(images)

        loss = criterion(log_probs.float(), targets, input_lengths, target_lengths)
        if torch.isfinite(loss):
            total_loss += float(loss.item())
            num_batches += 1

        preds = ctc_greedy_decode(
            log_probs.float(), vocab, input_lengths=batch["input_lengths"].tolist()
        )
        all_preds.extend(preds)
        all_targets.extend(batch["texts"])

    val_loss = total_loss / max(num_batches, 1)
    metrics = evaluate_predictions(all_preds, all_targets)
    return val_loss, metrics


def plot_training_curves(history: List[Dict[str, Any]], save_path: Path) -> None:
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    val_cer = [row["val_cer"] * 100.0 for row in history]
    val_wer_ws = [row["val_wer_whitespace"] * 100.0 for row in history]
    val_wer_cl = [row["val_wer_cluster"] * 100.0 for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, train_loss, label="Train CTC Loss", linewidth=1.8)
    axes[0].plot(epochs, val_loss, label="Val CTC Loss", linewidth=1.8)
    axes[0].set_title("Training & Validation CTC Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("CTC Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, val_cer, label="Val CER (%)", linewidth=1.8)
    axes[1].plot(epochs, val_wer_cl, label="Val Cluster WER (%)", linewidth=1.5, linestyle="--")
    axes[1].plot(epochs, val_wer_ws, label="Val Segment WER (%)", linewidth=1.5, linestyle=":")
    axes[1].set_title("Validation Error Rates (%)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Error Rate (%)")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def run_training(cfg: Dict[str, Any]) -> Dict[str, Any]:
    exp_cfg = cfg["experiment"]
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]

    seed = int(exp_cfg.get("seed", 42))
    set_seed(seed)

    output_dir = Path(exp_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "config_used.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"

    # Load vocabulary (or build from train split if missing)
    raw_dir = Path(data_cfg["raw_dir"])
    vocab_path = Path(data_cfg["vocab_path"])
    train_records = load_split_records(raw_dir, "train")
    val_records = load_split_records(raw_dir, "validation")

    if vocab_path.exists():
        vocab = KhmerVocabulary.load(vocab_path)
    else:
        vocab = KhmerVocabulary.from_texts([r["text"] for r in train_records])
        vocab.save(vocab_path)

    augment_enabled = bool(data_cfg.get("augment", False))
    augmenter = build_augmenter(cfg) if augment_enabled else None

    train_pre = ImagePreprocessor(
        img_height=int(data_cfg.get("img_height", 64)),
        max_width=int(data_cfg.get("max_width", 1280)),
        min_width=int(data_cfg.get("min_width", 32)),
        augment=augment_enabled,
        augmenter=augmenter,
    )
    val_pre = ImagePreprocessor(
        img_height=int(data_cfg.get("img_height", 64)),
        max_width=int(data_cfg.get("max_width", 1280)),
        min_width=int(data_cfg.get("min_width", 32)),
        augment=False,
    )

    train_ds = KhmerHandwritingDataset(train_records, vocab, train_pre)
    val_ds = KhmerHandwritingDataset(val_records, vocab, val_pre)

    num_workers = int(data_cfg.get("num_workers", 2))
    pin_memory = bool(data_cfg.get("pin_memory", True)) and device.type == "cuda"
    batch_size = int(train_cfg.get("batch_size", 16))

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        collate_fn=ctc_collate_fn,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        collate_fn=ctc_collate_fn,
        drop_last=False,
    )

    model = CRNN(
        num_classes=vocab.num_classes,
        in_channels=int(model_cfg.get("in_channels", 1)),
        hidden_size=int(model_cfg.get("hidden_size", 256)),
        num_lstm_layers=int(model_cfg.get("num_lstm_layers", 2)),
        dropout=float(model_cfg.get("dropout", 0.25)),
        cnn_dropout=float(model_cfg.get("cnn_dropout", 0.10)),
    ).to(device)

    criterion = nn.CTCLoss(blank=BLANK_IDX, reduction="mean", zero_infinity=True)
    lr = float(train_cfg.get("learning_rate", 1e-3))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    epochs = int(train_cfg.get("epochs", 60))
    scheduler_type = str(train_cfg.get("scheduler", "reduce_on_plateau")).lower()
    if scheduler_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=float(train_cfg.get("min_lr", 1e-5))
        )
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(train_cfg.get("lr_factor", 0.5)),
            patience=int(train_cfg.get("lr_patience", 5)),
            min_lr=float(train_cfg.get("min_lr", 1e-5)),
        )

    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    grad_clip = float(train_cfg.get("grad_clip", 5.0))
    early_stop_patience = int(train_cfg.get("early_stopping_patience", 12))

    print(
        f"\n=== Experiment: {exp_cfg['name']} | Device: {device} | AMP: {use_amp} | "
        f"Params: {model.count_parameters():,} | Train: {len(train_ds)} | Val: {len(val_ds)} ==="
    )

    history: List[Dict[str, Any]] = []
    best_val_cer = float("inf")
    best_epoch = 0
    best_metrics: Dict[str, Any] = {}
    epochs_no_improve = 0
    total_start = time.perf_counter()

    log_csv_path = output_dir / "training_log.csv"
    fieldnames = [
        "epoch",
        "lr",
        "train_loss",
        "val_loss",
        "val_cer",
        "val_wer_whitespace",
        "val_wer_cluster",
        "val_exact_acc",
        "epoch_sec",
    ]
    with open(log_csv_path, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    for epoch in range(1, epochs + 1):
        ep_start = time.perf_counter()
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, grad_clip, use_amp,
            epoch=epoch, total_epochs=epochs,
        )
        val_loss, val_metrics = validate(
            model, val_loader, criterion, vocab, device, use_amp
        )
        ep_sec = time.perf_counter() - ep_start
        current_lr = optimizer.param_groups[0]["lr"]

        if scheduler_type == "cosine":
            scheduler.step()
        else:
            scheduler.step(val_metrics["cer"])

        row = {
            "epoch": epoch,
            "lr": round(current_lr, 8),
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_cer": round(val_metrics["cer"], 5),
            "val_wer_whitespace": round(val_metrics["wer_whitespace"], 5),
            "val_wer_cluster": round(val_metrics["wer_cluster"], 5),
            "val_exact_acc": round(val_metrics["exact_line_accuracy"], 5),
            "epoch_sec": round(ep_sec, 2),
        }
        history.append(row)

        with open(log_csv_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writerow(row)

        improved = val_metrics["cer"] < best_val_cer
        if improved:
            best_val_cer = val_metrics["cer"]
            best_epoch = epoch
            best_metrics = {
                "best_epoch": epoch,
                "val_loss": val_loss,
                **val_metrics,
            }
            epochs_no_improve = 0
            save_checkpoint(
                output_dir / "best_model.pt",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                metrics=best_metrics,
                config=cfg,
                vocab_chars=vocab.chars,
            )
        else:
            epochs_no_improve += 1

        marker = " *BEST*" if improved else ""
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | lr={current_lr:.1e} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_CER={val_metrics['cer']*100:.2f}% | "
            f"val_WER(cl)={val_metrics['wer_cluster']*100:.2f}% | "
            f"exact={val_metrics['exact_line_accuracy']*100:.2f}% | "
            f"{ep_sec:.1f}s{marker}",
            flush=True,
        )

        if epochs_no_improve >= early_stop_patience:
            print(f"Early stopping triggered at epoch {epoch} (no improvement for {early_stop_patience} epochs).")
            break

    total_time = time.perf_counter() - total_start
    save_checkpoint(
        output_dir / "last_model.pt",
        model=model,
        optimizer=optimizer,
        epoch=history[-1]["epoch"],
        metrics=best_metrics,
        config=cfg,
        vocab_chars=vocab.chars,
    )
    plot_training_curves(history, output_dir / "training_curves.png")

    summary = {
        "experiment_name": exp_cfg["name"],
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "num_parameters": model.count_parameters(),
        "epochs_completed": len(history),
        "total_training_sec": round(total_time, 2),
        "best_epoch": best_epoch,
        "best_val_cer": round(best_metrics["cer"], 5),
        "best_val_wer_whitespace": round(best_metrics["wer_whitespace"], 5),
        "best_val_wer_cluster": round(best_metrics["wer_cluster"], 5),
        "best_val_exact_acc": round(best_metrics["exact_line_accuracy"], 5),
        "best_val_loss": round(best_metrics["val_loss"], 5),
        "augment": augment_enabled,
        "hidden_size": int(model_cfg.get("hidden_size", 256)),
        "batch_size": batch_size,
        "learning_rate": lr,
        "seed": seed,
    }
    with open(output_dir / "train_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(
        f"Finished '{exp_cfg['name']}' in {total_time:.1f}s | "
        f"Best Epoch: {best_epoch} | Best Val CER: {best_val_cer*100:.2f}%"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description="Train KhmerWrite AI CRNN + CTC model.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--hidden-size", type=int, default=None)
    parser.add_argument("--augment", action="store_true", default=None)
    parser.add_argument("--no-augment", action="store_true", default=False)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)

    if args.name is not None:
        cfg["experiment"]["name"] = args.name
    if args.output_dir is not None:
        cfg["experiment"]["output_dir"] = args.output_dir
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["training"]["learning_rate"] = args.lr
    if args.hidden_size is not None:
        cfg["model"]["hidden_size"] = args.hidden_size
    if args.augment:
        cfg["data"]["augment"] = True
    if args.no_augment:
        cfg["data"]["augment"] = False

    run_training(cfg)


if __name__ == "__main__":
    main()
