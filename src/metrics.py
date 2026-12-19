"""
Evaluation metrics for Khmer Handwritten Text Recognition:
- Character Error Rate (CER)
- Word Error Rate (WER) with documented Khmer tokenization:
    1) Space/punctuation-delimited segment WER (standard whitespace/clause WER)
    2) Khmer orthographic cluster (syllable-unit) Error Rate (Cluster WER)
- Exact Line Accuracy
- Confusion / character substitution analysis
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Sequence, Tuple

from src.vocabulary import normalize_khmer_text


def levenshtein_distance(seq1: Sequence, seq2: Sequence) -> int:
    """Compute exact Levenshtein edit distance between two sequences."""
    n, m = len(seq1), len(seq2)
    if n == 0:
        return m
    if m == 0:
        return n

    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        s1_i = seq1[i - 1]
        for j in range(1, m + 1):
            cost = 0 if s1_i == seq2[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,        # deletion
                curr[j - 1] + 1,    # insertion
                prev[j - 1] + cost, # substitution
            )
        prev, curr = curr, prev
    return prev[m]


def levenshtein_ops(ref: Sequence, hyp: Sequence) -> Tuple[int, int, int, List[Tuple[str, str]]]:
    """
    Compute (substitutions, deletions, insertions) and list of (ref_char, hyp_char)
    substitutions via Levenshtein backtrace.
    """
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )

    subs = dels = ins = 0
    sub_pairs: List[Tuple[str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1]:
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            subs += 1
            sub_pairs.append((str(ref[i - 1]), str(hyp[j - 1])))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            dels += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return subs, dels, ins, sub_pairs


# Khmer Unicode orthographic cluster regex:
# Base consonant/independent vowel [U+1780-U+17B3], optionally followed by
# coeng (U+17D2) + subscript consonant (0..2 times), plus dependent vowels/signs
# [U+17B6-U+17D1, U+17D3, U+17DD]. Non-Khmer alphanumeric sequences or symbols
# are matched as single tokens.
_KHMER_CLUSTER_RE = re.compile(
    r"[\u1780-\u17B3](?:\u17D2[\u1780-\u17B3])*[\u17B6-\u17D1\u17D3\u17DD]*"
    r"|[\u17E0-\u17E9]+"
    r"|[A-Za-z0-9]+"
    r"|[^\s]"
)

_WHITESPACE_PUNCT_RE = re.compile(r"[\s\u200b]+|([\u17D4-\u17DA])")


def tokenize_khmer_whitespace(text: str) -> List[str]:
    """
    Tokenize Khmer text by whitespace, zero-width space (U+200B), and Khmer
    punctuation marks (។ ៕ ៖ ៗ ៘ ៙ ៚).
    """
    text = normalize_khmer_text(text)
    if not text:
        return []
    parts = _WHITESPACE_PUNCT_RE.split(text)
    return [p for p in parts if p and not p.isspace()]


def tokenize_khmer_clusters(text: str) -> List[str]:
    """
    Tokenize Khmer text into orthographic clusters (syllable-like units:
    base consonant + optional coeng/subscripts + dependent vowels/diacritics).
    This avoids relying on word spaces, which Khmer script does not use between words.
    """
    text = normalize_khmer_text(text)
    if not text:
        return []
    return _KHMER_CLUSTER_RE.findall(text)


def compute_cer(predictions: Sequence[str], targets: Sequence[str]) -> float:
    """Compute corpus-level Character Error Rate (CER)."""
    total_edits = 0
    total_chars = 0
    for pred, target in zip(predictions, targets):
        p = normalize_khmer_text(pred)
        t = normalize_khmer_text(target)
        total_edits += levenshtein_distance(list(t), list(p))
        total_chars += len(t)
    return total_edits / max(total_chars, 1)


def compute_wer(
    predictions: Sequence[str],
    targets: Sequence[str],
    mode: str = "whitespace",
) -> float:
    """
    Compute corpus-level Word Error Rate (WER).

    Args:
        mode:
            - "whitespace": splits on spaces, ZWSP, and Khmer punctuation.
            - "cluster": splits into Khmer orthographic clusters (syllable units).
    """
    tokenizer = tokenize_khmer_clusters if mode == "cluster" else tokenize_khmer_whitespace
    total_edits = 0
    total_tokens = 0
    for pred, target in zip(predictions, targets):
        p_toks = tokenizer(pred)
        t_toks = tokenizer(target)
        total_edits += levenshtein_distance(t_toks, p_toks)
        total_tokens += len(t_toks)
    return total_edits / max(total_tokens, 1)


def compute_exact_line_accuracy(predictions: Sequence[str], targets: Sequence[str]) -> float:
    """Compute fraction of lines with exact Unicode match after NFC normalization."""
    if not targets:
        return 0.0
    exact = sum(
        1
        for pred, target in zip(predictions, targets)
        if normalize_khmer_text(pred) == normalize_khmer_text(target)
    )
    return exact / len(targets)


def evaluate_predictions(predictions: Sequence[str], targets: Sequence[str]) -> Dict[str, float]:
    """Compute all core metrics in a single dictionary."""
    return {
        "cer": compute_cer(predictions, targets),
        "wer_whitespace": compute_wer(predictions, targets, mode="whitespace"),
        "wer_cluster": compute_wer(predictions, targets, mode="cluster"),
        "exact_line_accuracy": compute_exact_line_accuracy(predictions, targets),
        "num_samples": len(targets),
    }


def error_breakdown(
    predictions: Sequence[str],
    targets: Sequence[str],
    top_k: int = 20,
) -> Dict[str, object]:
    """Compute substitution/deletion/insertion counts and top character confusions."""
    total_subs = total_dels = total_ins = total_chars = 0
    confusion_counter: Counter = Counter()

    for pred, target in zip(predictions, targets):
        p = list(normalize_khmer_text(pred))
        t = list(normalize_khmer_text(target))
        subs, dels, ins, sub_pairs = levenshtein_ops(t, p)
        total_subs += subs
        total_dels += dels
        total_ins += ins
        total_chars += len(t)
        confusion_counter.update(sub_pairs)

    return {
        "total_ref_chars": total_chars,
        "substitutions": total_subs,
        "deletions": total_dels,
        "insertions": total_ins,
        "total_edits": total_subs + total_dels + total_ins,
        "cer": (total_subs + total_dels + total_ins) / max(total_chars, 1),
        "top_confusions": [
            {"ref": r, "pred": p, "count": c}
            for (r, p), c in confusion_counter.most_common(top_k)
        ],
    }
