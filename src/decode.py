"""
CTC decoding utilities for KhmerWrite AI.
Implements Greedy CTC decoding (best-path decoding).
"""

from __future__ import annotations

from typing import List, Optional, Sequence
import torch

from src.vocabulary import BLANK_IDX, KhmerVocabulary


def ctc_greedy_decode(
    log_probs: torch.Tensor,
    vocab: KhmerVocabulary,
    input_lengths: Optional[Sequence[int]] = None,
) -> List[str]:
    """
    Perform greedy (best-path) CTC decoding on log-probabilities.

    Args:
        log_probs: Tensor of shape (T, B, C) containing log-probabilities.
        vocab: KhmerVocabulary instance.
        input_lengths: Optional sequence of valid timestep lengths per batch item.

    Returns:
        List of decoded Khmer Unicode strings of length B.
    """
    # Argmax over class dimension -> (T, B)
    pred_indices = torch.argmax(log_probs, dim=-1).detach().cpu()
    max_t, batch_size = pred_indices.shape

    decoded_texts: List[str] = []
    for b in range(batch_size):
        valid_t = int(input_lengths[b]) if input_lengths is not None else max_t
        valid_t = min(valid_t, max_t)
        seq = pred_indices[:valid_t, b].tolist()

        # Collapse consecutive repeated indices and remove CTC blank token
        collapsed: List[int] = []
        prev = None
        for idx in seq:
            if idx != prev and idx != BLANK_IDX:
                collapsed.append(idx)
            prev = idx

        decoded_texts.append(vocab.decode_indices(collapsed))

    return decoded_texts
