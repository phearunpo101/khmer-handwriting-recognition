"""
KhmerWrite AI - Single-Line Handwritten Khmer Text Recognition Script

Usage:
    python predict.py --image sample.png
    python predict.py --image sample.png --checkpoint models/best_model.pt
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

# Ensure UTF-8 output on Windows consoles for Khmer Unicode text
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from src.decode import ctc_greedy_decode
from src.model import CRNN, load_checkpoint
from src.preprocessing import ImagePreprocessor, pad_image_batch
from src.vocabulary import KhmerVocabulary


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        print("Warning: CUDA requested but not available; falling back to CPU.", file=sys.stderr)
        return torch.device("cpu")
    return torch.device(device_arg)


def recognize_image(
    image_path: str | Path,
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[str, float]:
    """Load trained CRNN model, preprocess image, and return (recognized_text, elapsed_ms)."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {ckpt_path}")

    try:
        model, ckpt = load_checkpoint(ckpt_path, device=device)
    except Exception as exc:
        raise RuntimeError(f"Failed to load model checkpoint '{ckpt_path}': {exc}") from exc

    vocab_chars = ckpt.get("vocab_chars")
    if not vocab_chars:
        raise RuntimeError("Checkpoint is missing 'vocab_chars' metadata.")
    vocab = KhmerVocabulary(vocab_chars)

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
    tensor, width, pad_fill = preprocessor.process_file(image_path)
    batch = pad_image_batch(
        [tensor],
        [width],
        [pad_fill],
        multiple_of=CRNN.WIDTH_DOWNSAMPLE_FACTOR,
    ).to(device)
    output_lengths = CRNN.compute_output_lengths(torch.tensor([width], dtype=torch.long))

    model.eval()
    start_t = time.perf_counter()
    with torch.no_grad():
        log_probs = model(batch)
        prediction = ctc_greedy_decode(log_probs, vocab, input_lengths=output_lengths.tolist())[0]
    elapsed_ms = (time.perf_counter() - start_t) * 1000.0
    return prediction, elapsed_ms


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Recognize handwritten Khmer text from a single text-line image."
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to the input handwritten Khmer text-line image.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="models/best_model.pt",
        help="Path to trained CRNN model checkpoint (default: models/best_model.pt).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Inference device (default: auto).",
    )
    parser.add_argument(
        "--show-time",
        action="store_true",
        help="Also print inference time in milliseconds.",
    )
    args = parser.parse_args()

    device = resolve_device(args.device)
    try:
        text, elapsed_ms = recognize_image(args.image, args.checkpoint, device)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Recognized Khmer text: {text}")
    if args.show_time:
        print(f"Inference time: {elapsed_ms:.2f} ms ({device})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
