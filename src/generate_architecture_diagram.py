"""
Generate a publication-quality System Architecture Diagram for KhmerWrite AI
(CNN + BiLSTM + CTC) saved to reports/system_architecture.png.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def draw_box(ax, x, y, w, h, title, subtitle, facecolor, edgecolor="#1b365d", title_color="#0f172a"):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.6,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h * 0.66,
        title,
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color=title_color,
    )
    ax.text(
        x + w / 2,
        y + h * 0.30,
        subtitle,
        ha="center",
        va="center",
        fontsize=8.3,
        color="#334155",
        linespacing=1.25,
    )


def draw_arrow(ax, x1, y1, x2, y2):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.45", color="#1e293b", lw=1.8),
    )


def generate_diagram(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 6.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    ax.text(
        7.0,
        5.82,
        "KhmerWrite AI: End-to-End Handwritten Khmer Text Recognition Architecture (CRNN + CTC)",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color="#0f172a",
    )

    # Top row: Input -> Preprocessing -> CNN Feature Extractor -> Map-to-Sequence
    draw_box(
        ax, 0.35, 3.35, 2.55, 1.85,
        "1. Input Text-Line Image",
        "Handwritten Khmer Line\nGrayscale (H x W)\nVariable Width",
        facecolor="#eff6ff", edgecolor="#2563eb",
    )
    draw_box(
        ax, 3.45, 3.35, 2.85, 1.85,
        "2. Preprocessing",
        "Aspect-Ratio Resize (H=64)\nNormalize to [-1, 1]\nRight-Pad (Border Median)\nTrain: Handwriting Augment",
        facecolor="#ecfeff", edgecolor="#0891b2",
    )
    draw_box(
        ax, 6.85, 3.35, 3.35, 1.85,
        "3. CNN Feature Extractor",
        "6-Stage VGG-Style CNN + BN + ReLU\nPool (2x2) x2, Asymmetric Pool (2x1) x3\nConv (2x1) collapses H: 64 -> 1\nOutput: (B, 512, 1, W/4)",
        facecolor="#f0fdf4", edgecolor="#16a34a",
    )
    draw_box(
        ax, 10.75, 3.35, 2.90, 1.85,
        "4. Map-to-Sequence",
        "Squeeze Height & Permute\nFeature Sequence:\n(T = W/4, B, 512)\nPreserves Horizontal Density",
        facecolor="#fefce8", edgecolor="#ca8a04",
    )

    draw_arrow(ax, 2.92, 4.28, 3.43, 4.28)
    draw_arrow(ax, 6.32, 4.28, 6.83, 4.28)
    draw_arrow(ax, 10.22, 4.28, 10.73, 4.28)

    # Connector from top right to bottom right
    ax.annotate(
        "",
        xy=(12.2, 2.58),
        xytext=(12.2, 3.33),
        arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.45", color="#1e293b", lw=1.8),
    )

    # Bottom row (right to left): BiLSTM -> Linear Classifier -> CTC Loss / Greedy Decoder -> Khmer Unicode Output
    draw_box(
        ax, 10.45, 0.70, 3.20, 1.85,
        "5. Sequence Modeling (BiLSTM)",
        "2-Layer Bidirectional LSTM\nHidden Size: 256 (or 384) / dir\nDropout: 0.25\nOutput: (T, B, 2*H)",
        facecolor="#faf5ff", edgecolor="#9333ea",
    )
    draw_box(
        ax, 6.85, 0.70, 3.05, 1.85,
        "6. Linear Classifier",
        "Fully Connected + Log-Softmax\nMaps 2*H -> Num Classes\n(Khmer Vocab + <BLANK>)\nOutput: (T, B, C)",
        facecolor="#fff7ed", edgecolor="#ea580c",
    )
    draw_box(
        ax, 3.45, 0.70, 2.85, 1.85,
        "7. CTC Loss & Decoder",
        "Train: nn.CTCLoss (float32)\nAlignment-Free Sequence Loss\nInfer: Greedy CTC Decoding\nCollapse Repeats & Drop Blank",
        facecolor="#fef2f2", edgecolor="#dc2626",
    )
    draw_box(
        ax, 0.35, 0.70, 2.55, 1.85,
        "8. Khmer Unicode Output",
        "Editable NFC-Normalized\nKhmer Unicode Text\nEvaluated via CER, WER,\n& Exact Line Accuracy",
        facecolor="#f0f9ff", edgecolor="#0284c7",
    )

    draw_arrow(ax, 10.43, 1.62, 9.92, 1.62)
    draw_arrow(ax, 6.83, 1.62, 6.32, 1.62)
    draw_arrow(ax, 3.43, 1.62, 2.92, 1.62)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved architecture diagram to {out_path}")


if __name__ == "__main__":
    generate_diagram(Path("reports/system_architecture.png"))
