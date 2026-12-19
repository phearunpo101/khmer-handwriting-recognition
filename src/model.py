"""
CRNN + CTC architecture implemented from scratch in PyTorch for KhmerWrite AI.

Architecture:
    Input Image (B, 1, 64, W)
        -> CNN Feature Extractor (VGG-style with BatchNorm & asymmetric pooling)
        -> Sequence Conversion (T = W // 4, B, 512)
        -> 2-layer Bidirectional LSTM
        -> Linear Character Classifier
        -> Log-Softmax -> CTC Loss
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Standard Conv2d + BatchNorm2d + ReLU block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Tuple[int, int] | int = 3,
        stride: Tuple[int, int] | int = 1,
        padding: Tuple[int, int] | int = 1,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class CRNN(nn.Module):
    """
    Convolutional Recurrent Neural Network (CRNN) for handwritten Khmer text-line recognition.

    Designed for input height = 64 pixels (to preserve stacked Khmer subscripts and diacritics)
    and variable width W. Width is downsampled by a factor of 4 (T = W // 4) so that dense
    Khmer Unicode sequences satisfy the CTC length constraint T >= L.
    """

    WIDTH_DOWNSAMPLE_FACTOR = 4

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 1,
        hidden_size: int = 256,
        num_lstm_layers: int = 2,
        dropout: float = 0.25,
        cnn_dropout: float = 0.1,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.hidden_size = hidden_size
        self.num_lstm_layers = num_lstm_layers
        self.dropout = dropout
        self.cnn_dropout = cnn_dropout

        # CNN Feature Extractor
        # Input: (B, 1, 64, W)
        self.cnn = nn.Sequential(
            # Stage 1: (B, 64, 32, W/2)
            ConvBlock(in_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),

            # Stage 2: (B, 128, 16, W/4)
            ConvBlock(64, 128, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),

            # Stage 3: (B, 256, 8, W/4) - asymmetric pooling preserves horizontal resolution
            ConvBlock(128, 256, kernel_size=3, stride=1, padding=1),
            ConvBlock(256, 256, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),

            # Stage 4: (B, 512, 4, W/4)
            ConvBlock(256, 512, kernel_size=3, stride=1, padding=1),
            nn.Dropout2d(p=cnn_dropout),
            ConvBlock(512, 512, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),

            # Stage 5: (B, 512, 2, W/4)
            ConvBlock(512, 512, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),

            # Stage 6: collapse remaining height 2 -> 1 => (B, 512, 1, W/4)
            ConvBlock(512, 512, kernel_size=(2, 1), stride=(1, 1), padding=(0, 0)),
        )

        # Fallback adaptive height pooling in case an alternate height is passed
        self.height_pool = nn.AdaptiveAvgPool2d((1, None))

        # Sequence Modeling: Bidirectional LSTM
        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=num_lstm_layers,
            bidirectional=True,
            dropout=dropout if num_lstm_layers > 1 else 0.0,
            batch_first=False,
        )
        self.rnn_dropout = nn.Dropout(p=dropout)

        # Character Classifier
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @classmethod
    def compute_output_lengths(cls, image_widths: torch.Tensor) -> torch.Tensor:
        """Compute valid CTC sequence lengths from unpadded image widths."""
        return torch.clamp(image_widths // cls.WIDTH_DOWNSAMPLE_FACTOR, min=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (B, 1, H, W).

        Returns:
            Log-probabilities of shape (T, B, num_classes).
        """
        features = self.cnn(x)  # (B, 512, H', W')
        if features.size(2) != 1:
            features = self.height_pool(features)

        # Map-to-sequence: (B, C, 1, W') -> (W', B, C)
        seq = features.squeeze(2).permute(2, 0, 1).contiguous()

        rnn_out, _ = self.rnn(seq)  # (T, B, 2 * hidden_size)
        rnn_out = self.rnn_dropout(rnn_out)

        logits = self.classifier(rnn_out)  # (T, B, num_classes)
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs

    def get_config(self) -> Dict[str, Any]:
        return {
            "num_classes": self.num_classes,
            "in_channels": self.in_channels,
            "hidden_size": self.hidden_size,
            "num_lstm_layers": self.num_lstm_layers,
            "dropout": self.dropout,
            "cnn_dropout": self.cnn_dropout,
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def save_checkpoint(
    path: str | Path,
    model: CRNN,
    optimizer: torch.optim.Optimizer | None = None,
    epoch: int = 0,
    metrics: Dict[str, Any] | None = None,
    config: Dict[str, Any] | None = None,
    vocab_chars: list[str] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "model_config": model.get_config(),
        "metrics": metrics or {},
        "config": config or {},
        "vocab_chars": vocab_chars,
    }
    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(checkpoint, path)


def load_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
) -> Tuple[CRNN, Dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = CRNN(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    return model, checkpoint
