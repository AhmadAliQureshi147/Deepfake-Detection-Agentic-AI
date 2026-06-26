"""Laplacian variance without cv2.Laplacian.

OpenCV 4.13+ can raise (-213) for CV_32F -> CV_64F Laplacian on some builds
(headless / SIMD). We use a discrete Laplacian in NumPy instead.
"""

from __future__ import annotations

import numpy as np


def laplacian_variance_gray(gray: np.ndarray) -> float:
    """Variance of discrete Laplacian. `gray` is 2D uint8 or float."""
    if gray.size == 0:
        return 0.0
    g = np.asarray(gray, dtype=np.float64)
    return _laplacian_variance_numpy(g)


def _laplacian_variance_numpy(gray_f: np.ndarray) -> float:
    padded = np.pad(gray_f, 1, mode="edge")
    lap = (
        padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        - 4.0 * padded[1:-1, 1:-1]
    )
    return float(lap.var())
