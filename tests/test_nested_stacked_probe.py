"""The outer test fold cannot affect its own fitted probes or stacker."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("sklearn")
pytest.importorskip("scipy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import nested_stacked_probe as nested


def test_outer_fold_labels_cannot_change_its_predictions(monkeypatch):
    monkeypatch.setattr(nested, "C_GRID", (0.1, 1.0))
    rng = np.random.default_rng(42)
    y = np.tile([0.0, 1.0], 25)
    folds = np.repeat(np.arange(5), 10)
    clinical = np.column_stack([rng.normal(size=50), rng.integers(0, 2, size=50)])
    features = rng.normal(size=(50, 6))
    original, _ = nested.nested_predictions(features, clinical, y, folds, seed=42)
    altered = y.copy()
    altered[folds == 0] = 1 - altered[folds == 0]
    changed, _ = nested.nested_predictions(features, clinical, altered, folds, seed=42)
    for arm in ("AS", "A", "ST"):
        np.testing.assert_allclose(original[arm][folds == 0], changed[arm][folds == 0], rtol=0, atol=0)
