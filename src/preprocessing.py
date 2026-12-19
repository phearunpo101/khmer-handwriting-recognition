"""
Image preprocessing, handwriting data augmentation, and batch padding utilities
for KhmerWrite AI.

Design priorities for Khmer handwriting:
- Preserve aspect ratio so stacked Khmer subscripts (coeng) and above/below
  diacritics are not distorted.
- Use target height = 64 px (sufficient vertical resolution for multi-tier
  Khmer orthographic clusters).
- Pad variable-width images on the right using each image's border background
  intensity to avoid artificial vertical edges.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image
import torch


def load_grayscale_image(image_path: str | Path) -> np.ndarray:
    """Load an image file as a 2D uint8 grayscale numpy array."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")
    try:
        with Image.open(path) as img:
            img = img.convert("L")
            arr = np.array(img, dtype=np.uint8)
    except Exception as exc:
        raise ValueError(f"Failed to load image '{path}': {exc}") from exc

    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Invalid grayscale image array from '{path}': shape={arr.shape}")
    return arr


def resize_with_aspect_ratio(
    image: np.ndarray,
    target_height: int = 64,
    max_width: int = 1280,
    min_width: int = 32,
) -> np.ndarray:
    """
    Resize a grayscale text-line image to `target_height` while preserving aspect ratio.
    Caps width at `max_width` to bound GPU memory usage.
    """
    h, w = image.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError(f"Invalid image dimensions: {(h, w)}")

    scale = target_height / float(h)
    new_w = int(round(w * scale))
    new_w = max(min_width, min(new_w, max_width))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(image, (new_w, target_height), interpolation=interp)
    return resized


def normalize_image(image: np.ndarray) -> torch.Tensor:
    """Convert uint8 grayscale (H, W) to float32 tensor (1, H, W) in [-1, 1]."""
    arr = image.astype(np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return torch.from_numpy(arr).unsqueeze(0)


def estimate_border_fill(image: np.ndarray) -> int:
    """Estimate paper background intensity from image border pixels."""
    top = image[0, :]
    bottom = image[-1, :]
    left = image[:, 0]
    right = image[:, -1]
    border = np.concatenate([top, bottom, left, right])
    return int(np.median(border))


class HandwritingAugmenter:
    """
    Controlled handwriting augmentations designed for Khmer text-line images.
    All geometric transforms use small magnitudes and border-background fill so
    that Khmer diacritics and subscript consonants are not clipped or erased.
    """

    def __init__(
        self,
        rotation_deg: float = 2.5,
        rotation_prob: float = 0.5,
        shear_range: float = 0.08,
        scale_x_range: Tuple[float, float] = (0.92, 1.08),
        geometric_prob: float = 0.5,
        brightness_delta: float = 20.0,
        contrast_range: Tuple[float, float] = (0.85, 1.15),
        photometric_prob: float = 0.6,
        blur_prob: float = 0.25,
        noise_prob: float = 0.25,
        morph_prob: float = 0.2,
    ):
        self.rotation_deg = rotation_deg
        self.rotation_prob = rotation_prob
        self.shear_range = shear_range
        self.scale_x_range = scale_x_range
        self.geometric_prob = geometric_prob
        self.brightness_delta = brightness_delta
        self.contrast_range = contrast_range
        self.photometric_prob = photometric_prob
        self.blur_prob = blur_prob
        self.noise_prob = noise_prob
        self.morph_prob = morph_prob

    def __call__(self, image: np.ndarray) -> np.ndarray:
        img = image.copy()
        h, w = img.shape[:2]
        bg = estimate_border_fill(img)

        # 1. Small rotation
        if random.random() < self.rotation_prob and self.rotation_deg > 0:
            angle = random.uniform(-self.rotation_deg, self.rotation_deg)
            mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
            img = cv2.warpAffine(
                img,
                mat,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=bg,
            )

        # 2. Slight horizontal stretch and slant (shear)
        if random.random() < self.geometric_prob:
            scale_x = random.uniform(*self.scale_x_range)
            shear = random.uniform(-self.shear_range, self.shear_range)
            new_w = max(32, int(round(w * scale_x)))
            mat = np.array(
                [[scale_x, shear, -shear * h * 0.5], [0.0, 1.0, 0.0]],
                dtype=np.float32,
            )
            img = cv2.warpAffine(
                img,
                mat,
                (new_w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=bg,
            )

        # 3. Slight morphological stroke-width variation (pen thickness)
        if random.random() < self.morph_prob:
            kernel = np.ones((2, 2), np.uint8)
            if random.random() < 0.5:
                img = cv2.erode(img, kernel, iterations=1)
            else:
                img = cv2.dilate(img, kernel, iterations=1)

        # 4. Brightness and contrast variation
        if random.random() < self.photometric_prob:
            alpha = random.uniform(*self.contrast_range)
            beta = random.uniform(-self.brightness_delta, self.brightness_delta)
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        # 5. Slight Gaussian blur
        if random.random() < self.blur_prob:
            sigma = random.uniform(0.3, 1.0)
            img = cv2.GaussianBlur(img, (3, 3), sigmaX=sigma)

        # 6. Slight Gaussian noise
        if random.random() < self.noise_prob:
            sigma = random.uniform(3.0, 10.0)
            noise = np.random.normal(0.0, sigma, img.shape).astype(np.float32)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        return img


class ImagePreprocessor:
    """End-to-end image preprocessing pipeline for training and inference."""

    def __init__(
        self,
        img_height: int = 64,
        max_width: int = 1280,
        min_width: int = 32,
        augment: bool = False,
        augmenter: HandwritingAugmenter | None = None,
    ):
        self.img_height = img_height
        self.max_width = max_width
        self.min_width = min_width
        self.augment = augment
        self.augmenter = augmenter if augmenter is not None else HandwritingAugmenter()

    def process_array(self, image: np.ndarray) -> Tuple[torch.Tensor, int, float]:
        """
        Process a grayscale numpy image array.

        Returns:
            tensor: (1, H, W) float32 tensor in [-1, 1]
            width: unpadded width W
            pad_fill: normalized border background intensity for right-padding
        """
        img = resize_with_aspect_ratio(
            image,
            target_height=self.img_height,
            max_width=self.max_width,
            min_width=self.min_width,
        )
        if self.augment:
            img = self.augmenter(img)
            # Re-enforce max_width cap after horizontal scale augmentation
            if img.shape[1] > self.max_width:
                img = cv2.resize(
                    img, (self.max_width, self.img_height), interpolation=cv2.INTER_AREA
                )

        bg_val = estimate_border_fill(img)
        pad_fill = ((bg_val / 255.0) - 0.5) / 0.5
        tensor = normalize_image(img)
        return tensor, int(img.shape[1]), float(pad_fill)

    def process_file(self, image_path: str | Path) -> Tuple[torch.Tensor, int, float]:
        arr = load_grayscale_image(image_path)
        return self.process_array(arr)


def pad_image_batch(
    tensors: List[torch.Tensor],
    widths: List[int],
    pad_fills: List[float],
    multiple_of: int = 4,
) -> torch.Tensor:
    """
    Right-pad a list of (1, H, W_i) tensors to a uniform batch width
    rounded up to a multiple of `multiple_of`.
    """
    batch_size = len(tensors)
    channels, height, _ = tensors[0].shape
    max_w = max(widths)
    if max_w % multiple_of != 0:
        max_w = ((max_w // multiple_of) + 1) * multiple_of

    batch = torch.empty((batch_size, channels, height, max_w), dtype=tensors[0].dtype)
    for i, (t, w, fill) in enumerate(zip(tensors, widths, pad_fills)):
        batch[i].fill_(fill)
        batch[i, :, :, :w] = t
    return batch
