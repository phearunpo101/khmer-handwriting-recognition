"""
PyTorch Dataset and variable-width batch collation for KhmerWrite AI.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset

from src.model import CRNN
from src.preprocessing import ImagePreprocessor, pad_image_batch
from src.vocabulary import KhmerVocabulary, normalize_khmer_text


def load_split_records(raw_dir: str | Path, split: str) -> List[Dict[str, str]]:
    """
    Load (image_path, text) records from `<raw_dir>/<split>/metadata.jsonl`.
    """
    split_dir = Path(raw_dir) / split
    meta_path = split_dir / "metadata.jsonl"
    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")

    records: List[Dict[str, str]] = []
    with open(meta_path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            fname = item.get("file_name") or item.get("image") or item.get("filename")
            text = normalize_khmer_text(item.get("text", ""))
            if not fname:
                continue
            img_path = split_dir / fname
            if not img_path.exists():
                continue
            records.append(
                {
                    "id": Path(fname).stem,
                    "file_name": fname,
                    "image_path": str(img_path),
                    "text": text,
                }
            )
    return records


class KhmerHandwritingDataset(Dataset):
    """PyTorch Dataset for handwritten Khmer text-line recognition."""

    def __init__(
        self,
        records: List[Dict[str, str]],
        vocab: KhmerVocabulary,
        preprocessor: ImagePreprocessor,
        filter_empty: bool = True,
    ):
        self.vocab = vocab
        self.preprocessor = preprocessor

        if filter_empty:
            self.records = [r for r in records if len(r["text"]) > 0]
        else:
            self.records = list(records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        tensor, width, pad_fill = self.preprocessor.process_file(rec["image_path"])
        target_indices = self.vocab.encode(rec["text"], skip_unknown=True)

        # Ensure output sequence length is strictly >= target length for CTC.
        # In rare cases where a very narrow image has a dense label, horizontally
        # widen the tensor slightly so CTC loss remains finite and valid.
        min_req_width = (len(target_indices) + 2) * CRNN.WIDTH_DOWNSAMPLE_FACTOR
        if width < min_req_width and min_req_width <= self.preprocessor.max_width:
            tensor = torch.nn.functional.interpolate(
                tensor.unsqueeze(0),
                size=(tensor.shape[1], min_req_width),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
            width = min_req_width

        return {
            "id": rec["id"],
            "file_name": rec["file_name"],
            "image": tensor,
            "width": width,
            "pad_fill": pad_fill,
            "target": torch.tensor(target_indices, dtype=torch.long),
            "target_length": len(target_indices),
            "text": rec["text"],
        }


def ctc_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Collate variable-width text-line samples into a padded batch compatible with
    PyTorch nn.CTCLoss.
    """
    tensors = [item["image"] for item in batch]
    widths = [item["width"] for item in batch]
    pad_fills = [item["pad_fill"] for item in batch]

    images = pad_image_batch(
        tensors,
        widths,
        pad_fills,
        multiple_of=CRNN.WIDTH_DOWNSAMPLE_FACTOR,
    )
    widths_tensor = torch.tensor(widths, dtype=torch.long)
    input_lengths = CRNN.compute_output_lengths(widths_tensor)

    targets_concat = torch.cat([item["target"] for item in batch], dim=0)
    target_lengths = torch.tensor(
        [item["target_length"] for item in batch], dtype=torch.long
    )

    return {
        "ids": [item["id"] for item in batch],
        "file_names": [item["file_name"] for item in batch],
        "images": images,
        "widths": widths_tensor,
        "input_lengths": input_lengths,
        "targets": targets_concat,
        "target_lengths": target_lengths,
        "texts": [item["text"] for item in batch],
    }
