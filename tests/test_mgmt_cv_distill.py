"""With alpha = 0, scripts/mgmt_cv_distill.py's loop must equal scripts/mgmt_cv.py:train_checkpoints."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
kd = pytest.importorskip("mgmt_cv_distill")
import mgmt_cv  # noqa: E402
import mgmt_finetune as ft  # noqa: E402


@pytest.mark.parametrize("depth", ["head", "last"])
def test_alpha_zero_reproduces_train_checkpoints(depth, monkeypatch):
    if not ft.WEIGHTS["ssl"].exists():
        pytest.skip("SSL weights not present")
    import contextlib
    # CPU autocast rejects float16 even when disabled (torch 2.1); AMP is off in both loops, so autocast is a no-op.
    monkeypatch.setattr(torch, "autocast", lambda *a, **k: contextlib.nullcontext())
    torch.use_deterministic_algorithms(True, warn_only=True)
    rng = np.random.default_rng(0)
    x = torch.from_numpy(rng.normal(size=(18, 2, 32, 32, 24)).astype(np.float32))
    y = np.array([0, 1] * 9)
    cohort = np.array(["utsw"] * 18)
    tr, va = np.arange(14), np.arange(14, 18)
    cpu = torch.device("cpu")
    a = mgmt_cv.train_checkpoints(x, y, cohort, tr, va, "ssl", depth, 7, [1, 2], cpu)
    p = np.full(len(tr), np.nan, np.float32)
    p[:5] = 0.8  # targets present but alpha = 0: must have no effect
    b = kd.train_checkpoints_kd(x, y, cohort, tr, va, "ssl", depth, 7, [1, 2], cpu, p, 0.0, 2.0)
    for e in (1, 2):
        assert np.allclose(a[e], b[e], atol=1e-6)
    c = kd.train_checkpoints_kd(x, y, cohort, tr, va, "ssl", depth, 7, [1, 2], cpu, p, 0.5, 2.0)
    assert not np.allclose(a[2], c[2])  # the KL term is live when alpha > 0


def test_class_mean_targets_keep_unpaired_and_class_means():
    import numpy as np
    import mgmt_cv_distill as kd
    p = np.array([0.9, 0.7, np.nan, 0.2, 0.4], np.float32)
    y = np.array([1, 1, 1, 0, 0])
    out = kd.class_mean(p, y)
    assert np.isnan(out[2])
    assert np.allclose(out[[0, 1]], 0.8) and np.allclose(out[[3, 4]], 0.3)
