"""teacher.py and its use in compare_arms.py: masked heads and fold isolation."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")
pytest.importorskip("matplotlib")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_arms as ca
import teacher


def test_masked_multitask_loss_ignores_missing_labels():
    rng = np.random.default_rng(0)
    logits = torch.tensor(rng.normal(size=(20, 4)), dtype=torch.float32)
    T = torch.tensor(rng.integers(0, 2, (20, 4)).astype(np.float32))
    T[:6, 3] = float("nan")  # e.g. MGMT unknown
    w = torch.tensor(teacher.HEAD_WEIGHTS)
    reference = teacher.masked_bce(logits, T, w)
    changed = logits.clone()
    changed[:6, 3] = 50.0  # predictions for masked labels must not matter
    assert torch.allclose(reference, teacher.masked_bce(changed, T, w))
    padded_T = torch.cat([T, torch.full((5, 4), float("nan"))])
    padded_logits = torch.cat([logits, torch.zeros(5, 4)])
    assert torch.allclose(reference, teacher.masked_bce(padded_logits, padded_T, w))


class _StubTrained:
    """Fold model k returns logit k for every patient, so the chosen model is visible."""

    heads = ["gbm", "idh"]

    def __init__(self, ids, folds):
        self.folds = dict(zip(ids, folds))

    def logits(self, key, age, sex):
        value = 99.0 if key == "final" else float(key)
        return {h: np.full(len(age), value) for h in self.heads}


def _stub_teacher(ids, folds):
    t = ca.UTSWTeacher.__new__(ca.UTSWTeacher)
    t.trained, t.name, t.heads = _StubTrained(ids, folds), "stub", ("gbm", "idh")
    return t


def test_cascade_uses_each_patients_own_fold_teacher():
    ids = [f"P{i}" for i in range(10)]
    folds = np.arange(10) % ca.FOLDS
    data = {"ids": ids, "age": np.full(10, 50.0), "sex": np.zeros(10)}
    t = _stub_teacher(ids, folds)
    out = t.cascade(data, probs={}, folds=folds)
    assert np.array_equal(out["gbm"], folds.astype(float))  # fold-k patient <- fold-k teacher
    assert np.all(t.cascade(data, probs={})["gbm"] == 99.0)  # external cohorts <- final teacher
    soft = t.soft(data, folds)
    assert set(soft["idh"]) == {*range(ca.FOLDS), "final"}


def test_teacher_with_different_folds_is_rejected():
    ids = [f"P{i}" for i in range(10)]
    folds = np.arange(10) % ca.FOLDS
    t = _stub_teacher(ids, (folds + 1) % ca.FOLDS)
    with pytest.raises(ValueError):
        t.soft({"ids": ids, "age": np.full(10, 50.0), "sex": np.zeros(10)}, folds)


def test_student_fold_k_trains_on_fold_k_soft_targets(monkeypatch):
    seen = []

    class Recorder:
        def __init__(self, C, lam):
            pass

        def fit(self, X, y, t=None, seed=0):
            seen.append(np.unique(t))
            return self

        def logit(self, X):
            return np.zeros(len(X))

    monkeypatch.setattr(ca, "Probe", Recorder)
    folds = np.arange(20) % ca.FOLDS
    soft = {k: np.full(20, float(k)) for k in range(ca.FOLDS)}
    ca.out_of_fold(np.zeros((20, 3)), np.zeros(20), folds, 1.0, 0.5, soft, 0)
    assert [s.tolist() for s in seen] == [[float(k)] for k in range(ca.FOLDS)]
