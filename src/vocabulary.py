"""
Character vocabulary and Unicode NFC normalization utilities for KhmerWrite AI.
Index 0 is strictly reserved for the CTC blank token.
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Dict, Iterable, List, Sequence


BLANK_TOKEN = "<BLANK>"
BLANK_IDX = 0


def normalize_khmer_text(text: str) -> str:
    """
    Normalize Khmer Unicode text using NFC normalization and clean
    leading/trailing whitespace while preserving internal spaces.
    """
    if text is None:
        return ""
    text = unicodedata.normalize("NFC", str(text))
    # Remove zero-width non-printing artifacts only if leading/trailing;
    # keep internal ZWSP/ZWNJ if present in dataset or strip carriage returns.
    text = text.replace("\r", "").replace("\n", " ").strip()
    return text


class KhmerVocabulary:
    """Bidirectional mapping between Khmer Unicode characters and integer indices."""

    def __init__(self, chars: Sequence[str]):
        # Deduplicate while preserving deterministic sorted order
        unique_chars = sorted(set(chars))
        self.idx_to_char: Dict[int, str] = {BLANK_IDX: BLANK_TOKEN}
        self.char_to_idx: Dict[str, int] = {BLANK_TOKEN: BLANK_IDX}
        for i, ch in enumerate(unique_chars, start=1):
            self.idx_to_char[i] = ch
            self.char_to_idx[ch] = i

    @property
    def num_classes(self) -> int:
        """Total number of classes including CTC blank token."""
        return len(self.idx_to_char)

    @property
    def blank_idx(self) -> int:
        return BLANK_IDX

    @property
    def chars(self) -> List[str]:
        return [self.idx_to_char[i] for i in range(1, self.num_classes)]

    def encode(self, text: str, skip_unknown: bool = True) -> List[int]:
        """Encode a normalized Khmer string into a list of character indices."""
        text = normalize_khmer_text(text)
        indices: List[int] = []
        for ch in text:
            idx = self.char_to_idx.get(ch)
            if idx is not None:
                indices.append(idx)
            elif not skip_unknown:
                raise KeyError(f"Character {repr(ch)} (U+{ord(ch):04X}) not in vocabulary.")
        return indices

    def decode_indices(self, indices: Iterable[int]) -> str:
        """Convert non-blank character indices directly into a Khmer string."""
        chars = []
        for idx in indices:
            idx = int(idx)
            if idx == BLANK_IDX:
                continue
            ch = self.idx_to_char.get(idx)
            if ch is not None:
                chars.append(ch)
        return "".join(chars)

    @classmethod
    def from_texts(cls, texts: Iterable[str]) -> "KhmerVocabulary":
        """Build vocabulary from an iterable of raw transcriptions."""
        chars = set()
        for t in texts:
            norm = normalize_khmer_text(t)
            chars.update(norm)
        return cls(sorted(chars))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "blank_token": BLANK_TOKEN,
            "blank_idx": BLANK_IDX,
            "num_classes": self.num_classes,
            "chars": self.chars,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "KhmerVocabulary":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return cls(payload["chars"])

    def __len__(self) -> int:
        return self.num_classes
