"""Regression tests for three-class DenseCRF inference."""

from __future__ import annotations

import numpy as np
import pytest

import densecrf


def _inputs() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20260811)
    unary = rng.standard_normal((3, 9, 11)).astype(np.float32)
    image = rng.integers(0, 256, size=(9, 11, 3), dtype=np.uint8)
    return unary, image


def test_cpu_supports_three_labels() -> None:
    unary, image = _inputs()

    probabilities, labels = densecrf.inference(unary, image, iterations=2, use_gpu=False)

    assert probabilities.shape == (3, 9, 11)
    assert labels.shape == (9, 11)
    assert np.allclose(probabilities.sum(axis=0), 1.0, atol=1e-4)
    assert set(np.unique(labels)).issubset({0, 1, 2})


@pytest.mark.skipif(not densecrf._gpu_available(), reason="GPU backend unavailable")
def test_gpu_supports_three_labels_and_agrees_with_cpu() -> None:
    unary, image = _inputs()

    _, cpu_labels = densecrf.inference(unary, image, iterations=2, use_gpu=False)
    _, gpu_labels = densecrf.inference(unary, image, iterations=2, use_gpu=True)

    assert np.mean(cpu_labels == gpu_labels) > 0.95
