import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "aco_page_smith"))
import page_cut as pc  # noqa: E402


def test_visible_time_per_layout():
    m = pc.visible("3x4+1", pulse=False)
    assert m[1].all() and m[0, :625].all() and not m[0, 625:].any() and m[9, 1875:].all()
    assert pc.visible("6x2", pulse=False).sum() == 12 * 1250
    assert not pc.visible("12x1")[:, : pc.PULSE].any()
    with pytest.raises(ValueError):
        pc.visible("4x3")


def test_finish_centres_and_zero_fills():
    x = np.random.default_rng(0).normal(3.0, 0.1, (12, 2500))
    m = pc.visible("3x4")
    y = pc.finish(x, m)
    assert (y[~m] == 0).all() and abs(np.median(y[4, m[4]])) < 1e-6


def test_digitizer_output_matches_cut_truth():
    x = np.random.default_rng(1).normal(0, 0.2, (12, 2500)).astype(np.float32)
    m = pc.visible("3x4+1")
    s = np.repeat(np.where(m, x, np.nan), 2, axis=1)
    np.testing.assert_allclose(pc.from_digitizer(s), pc.finish(x, m), atol=1e-6)


def test_augment_is_reproducible():
    x = np.random.default_rng(2).normal(0, 0.2, (12, 2500))
    a, b = (pc.augment(x, np.random.default_rng(5)) for _ in range(2))
    assert a.dtype == np.float32 and a.shape == (12, 2500) and np.array_equal(a, b) and np.isfinite(a).all()
