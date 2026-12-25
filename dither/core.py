"""Dithering a greyscale image down to few levels: error diffusion and ordered thresholds.

Rounding each pixel to the nearest of two levels throws away the fractional part, which is why a
smooth gradient turns into flat bands. Floyd-Steinberg pushes that discarded error into neighbours,
so the local average survives even though each pixel is one of two values. Ordered dithering instead
compares against a repeating threshold matrix, which keeps a regular pattern and is cheaper.
"""
from __future__ import annotations

import numpy as np

_BAYER_4 = np.array([[0, 8, 2, 10],
                     [12, 4, 14, 6],
                     [3, 11, 1, 9],
                     [15, 7, 13, 5]], dtype=float)


def _image(data) -> np.ndarray:
    array = np.asarray(data, dtype=float)
    if array.ndim != 2:
        raise ValueError("expected a two-dimensional greyscale image")
    if array.size == 0:
        raise ValueError("image is empty")
    if array.min() < 0 or array.max() > 255:
        raise ValueError("intensities must be in 0..255")
    return array


def quantize(image, levels: int = 2) -> np.ndarray:
    """Nearest-level rounding with no error diffusion, as the baseline."""
    data = _image(image)
    if levels < 2:
        raise ValueError("need at least two levels")
    step = 255 / (levels - 1)
    return np.round(np.round(data / step) * step)


def floyd_steinberg(image, levels: int = 2) -> np.ndarray:
    """Serpentine Floyd-Steinberg error diffusion."""
    data = _image(image).copy()
    if levels < 2:
        raise ValueError("need at least two levels")
    step = 255 / (levels - 1)
    height, width = data.shape
    for row in range(height):
        left_to_right = row % 2 == 0
        columns = range(width) if left_to_right else range(width - 1, -1, -1)
        direction = 1 if left_to_right else -1
        for column in columns:
            old = data[row, column]
            new = round(old / step) * step
            new = min(255.0, max(0.0, new))
            data[row, column] = new
            error = old - new
            if 0 <= column + direction < width:
                data[row, column + direction] += error * 7 / 16
            if row + 1 < height:
                if 0 <= column - direction < width:
                    data[row + 1, column - direction] += error * 3 / 16
                data[row + 1, column] += error * 5 / 16
                if 0 <= column + direction < width:
                    data[row + 1, column + direction] += error * 1 / 16
    return np.clip(data, 0, 255)


def ordered(image, levels: int = 2, matrix_size: int = 4) -> np.ndarray:
    """Bayer-matrix ordered dithering, tiled across the image."""
    data = _image(image)
    if levels < 2:
        raise ValueError("need at least two levels")
    if matrix_size != 4:
        raise ValueError("only the 4x4 Bayer matrix is implemented")
    step = 255 / (levels - 1)
    thresholds = (_BAYER_4 + 0.5) / (matrix_size ** 2) - 0.5      # in (-0.5, 0.5)
    height, width = data.shape
    tiles = np.tile(thresholds, (height // matrix_size + 1, width // matrix_size + 1))[:height, :width]
    scaled = data / step + tiles
    return np.clip(np.round(scaled), 0, levels - 1) * step


def mse(reference, test) -> float:
    first = _image(reference)
    second = _image(test)
    if first.shape != second.shape:
        raise ValueError("images must have the same shape")
    return float(np.mean((first - second) ** 2))
