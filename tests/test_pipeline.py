"""Unit tests for KhmerWrite AI core pipeline components."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.decode import ctc_greedy_decode
from src.metrics import (
    compute_cer,
    compute_exact_line_accuracy,
    compute_wer,
    error_breakdown,
    tokenize_khmer_clusters,
    tokenize_khmer_whitespace,
)
from src.model import CRNN, load_checkpoint, save_checkpoint
from src.preprocessing import HandwritingAugmenter, ImagePreprocessor, pad_image_batch
from src.vocabulary import BLANK_IDX, KhmerVocabulary, normalize_khmer_text


def test_vocabulary_roundtrip():
    samples = ["សួស្តី កម្ពុជា", "សាកលវិទ្យាល័យភូមិន្ទភ្នំពេញ"]
    vocab = KhmerVocabulary.from_texts(samples)
    assert vocab.blank_idx == 0
    assert vocab.idx_to_char[0] == "<BLANK>"

    for s in samples:
        encoded = vocab.encode(s)
        assert all(i > 0 for i in encoded)
        assert vocab.decode_indices(encoded) == normalize_khmer_text(s)

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "vocab.json"
        vocab.save(p)
        loaded = KhmerVocabulary.load(p)
        assert loaded.chars == vocab.chars


def test_preprocessing_and_augmentation():
    img = np.full((110, 800), 240, dtype=np.uint8)
    img[30:80, 50:750] = 30  # synthetic ink strokes

    pre = ImagePreprocessor(img_height=64, max_width=1280, augment=False)
    t, w, fill = pre.process_array(img)
    assert t.shape == (1, 64, w)
    assert 400 <= w <= 500
    assert -1.0 <= float(t.min()) <= float(t.max()) <= 1.0
    assert 0.5 < fill <= 1.0

    pre_aug = ImagePreprocessor(
        img_height=64, max_width=1280, augment=True, augmenter=HandwritingAugmenter()
    )
    t_aug, w_aug, _ = pre_aug.process_array(img)
    assert t_aug.shape[0] == 1 and t_aug.shape[1] == 64 and t_aug.shape[2] == w_aug


def test_crnn_forward_backward_ctc_and_checkpoint():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = KhmerVocabulary.from_texts(["សួស្តី", "កម្ពុជា"])
    model = CRNN(num_classes=vocab.num_classes, hidden_size=128).to(device)

    t1 = torch.randn(1, 64, 128)
    t2 = torch.randn(1, 64, 200)
    batch = pad_image_batch([t1, t2], [128, 200], [1.0, 1.0], multiple_of=4).to(device)
    widths = torch.tensor([128, 200], dtype=torch.long, device=device)
    in_lens = CRNN.compute_output_lengths(widths)

    log_probs = model(batch)
    assert log_probs.shape == (200 // 4, 2, vocab.num_classes)

    y1 = vocab.encode("សួស្តី")
    y2 = vocab.encode("កម្ពុជា")
    targets = torch.tensor(y1 + y2, dtype=torch.long, device=device)
    target_lens = torch.tensor([len(y1), len(y2)], dtype=torch.long, device=device)

    criterion = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
    loss = criterion(log_probs.float(), targets, in_lens, target_lens)
    assert torch.isfinite(loss)
    loss.backward()

    decoded = ctc_greedy_decode(log_probs, vocab, input_lengths=in_lens.tolist())
    assert len(decoded) == 2

    with tempfile.TemporaryDirectory() as td:
        ckpt_path = Path(td) / "test.pt"
        save_checkpoint(ckpt_path, model=model, epoch=1, vocab_chars=vocab.chars)
        loaded_model, ckpt = load_checkpoint(ckpt_path, device=device)
        assert loaded_model.count_parameters() == model.count_parameters()
        assert ckpt["vocab_chars"] == vocab.chars


def test_metrics_and_khmer_tokenization():
    ref = ["សួស្តី កម្ពុជា", "ភ្នំពេញ"]
    pred = ["សួស្តី កម្ពុជា", "ភ្នំពិញ"]
    assert compute_exact_line_accuracy(pred, ref) == 0.5
    assert 0.0 < compute_cer(pred, ref) < 0.2
    assert len(tokenize_khmer_clusters("ភ្នំពេញ")) == 3  # ភ្នំ, ពេ, ញ
    assert len(tokenize_khmer_whitespace("សួស្តី កម្ពុជា")) == 2
    assert 0.0 < compute_wer(pred, ref, mode="cluster") < 0.5
    bd = error_breakdown(pred, ref)
    assert bd["substitutions"] == 1
