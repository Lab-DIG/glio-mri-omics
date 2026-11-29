"""Checks for scripts/train_mri_distillation.py (tmonet_mri_distillation_plan.md section 7)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
tm = pytest.importorskip("train_mri_distillation")


def batch(n=12, paired=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    logit = torch.randn(n, generator=g, requires_grad=True)
    feature = torch.randn(n, 8, generator=g, requires_grad=True)
    y = (torch.rand(n, generator=g) > 0.5).float()
    w = torch.ones(n)
    p = torch.full((n,), float("nan"))
    p[:paired] = torch.rand(paired, generator=g)
    emb = torch.full((n, 8), float("nan"))
    emb[:paired] = torch.randn(paired, 8, generator=g)
    return logit, feature, y, w, p, emb


def test_zero_weights_equal_supervised_loss():
    logit, feature, y, w, p, emb = batch()
    total, _ = tm.loss_terms(logit, feature, y, w, p, emb, 0.0, 0.0, 2.0)
    bce = (torch.nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="none") * w).mean()
    assert torch.allclose(total, bce)


def test_unpaired_patients_do_not_affect_distillation_terms():
    logit, feature, y, w, p, emb = batch()
    a, _ = tm.loss_terms(logit, feature, y, w, p, emb, 0.5, 0.1, 2.0)
    # Unpaired targets are NaN; any value placed there would be a bug, so the masked loss must ignore the NaNs.
    feature2 = feature.detach().clone()
    feature2[6:] += 100.0  # unpaired rows' feature-head output must not enter the feature loss
    b, _ = tm.loss_terms(logit, feature2, y, w, p, emb, 0.5, 0.1, 2.0)
    assert torch.allclose(a, b)
    assert torch.isfinite(a)


def test_teacher_targets_receive_no_gradient():
    logit, feature, y, w, p, emb = batch()
    assert not p.requires_grad and not emb.requires_grad
    total, _ = tm.loss_terms(logit, feature, y, w, p, emb, 0.5, 0.1, 2.0)
    total.backward()
    assert p.grad is None and emb.grad is None
    assert logit.grad is not None


def test_kl_is_zero_when_student_matches_teacher():
    p = torch.tensor([0.2, 0.7, 0.9])
    z = torch.logit(p)
    assert float(tm.soft_kl(z, p, 2.0)) < 1e-6


def test_shuffle_stays_within_class():
    ids = [f"P{i}" for i in range(10)]
    t = tm.Targets(None, ids)
    t.p = {"k": np.arange(10, dtype=np.float32) / 10}
    t.emb = None
    t.rows = np.arange(10)
    y = np.array([0, 1] * 5)
    idx = np.arange(10)
    p0, _ = t.get("k", idx)
    p1, _ = t.get("k", idx, np.random.default_rng(1), y)
    for c in (0, 1):
        assert sorted(p0[y == c]) == sorted(p1[y == c])


def test_missing_target_for_paired_training_patient_raises():
    t = tm.Targets(None, ["A", "B"])
    t.p = {"k": np.array([0.3, np.nan], np.float32)}
    t.emb = None
    t.rows = np.array([0, 1])
    with pytest.raises(SystemExit):
        t.get("k", np.array([0, 1]))


def test_folds_match_mgmt_cv():
    if not tm.REFERENCE_OOF.exists():
        pytest.skip("reference CV output not present")
    from sklearn.model_selection import StratifiedKFold
    rows = tm.development_rows()
    y = np.array([r["mgmt"] for r in rows])
    cohort = np.array([r["cohort"] for r in rows])
    strata = np.array([f"{c}:{t}" for c, t in zip(cohort, y)])
    ref = [list(StratifiedKFold(5, shuffle=True, random_state=42 + r).split(np.zeros(len(y)), strata)) for r in range(5)]
    ours = tm.outer_folds(y, cohort)
    for a, b in zip(ref, ours):
        for (ta, va), (tb, vb) in zip(a, b):
            assert np.array_equal(va, vb) and np.array_equal(ta, tb)


def test_zero_alpha_fit_ignores_targets():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 6)).astype(np.float32)
    y = np.array([0, 1] * 20)
    cohort = np.array(["utsw"] * 40)
    tr, ev = np.arange(30), np.arange(30, 40)
    p_none = np.full(30, np.nan, np.float32)
    p_some = p_none.copy()
    p_some[:10] = 0.9
    a = tm.fit_predict(x, y, cohort, tr, ev, p_none, None, 0.0, 0.0, 2.0, 50, 0, torch.device("cpu"))[50]
    b = tm.fit_predict(x, y, cohort, tr, ev, p_some, None, 0.0, 0.0, 2.0, 50, 0, torch.device("cpu"))[50]
    assert np.allclose(a, b)
