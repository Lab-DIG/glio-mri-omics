"""Re-experiment safeguards: freeze hashes, sealed predictions, label-free harmonization, fold isolation."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("sklearn")
pytest.importorskip("matplotlib")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import nested_stacked_probe as nsp
import reexperiment as rx
import score_external as se


def test_freeze_refuses_when_any_hashed_file_changes(tmp_path):
    (tmp_path / "a.txt").write_text("plan v1")
    (tmp_path / "b.csv").write_text("labels")
    run = tmp_path / "run"
    run.mkdir()
    hashes = {p: se.sha256(tmp_path / p) for p in ("a.txt", "b.csv")}
    (run / "freeze.json").write_text(json.dumps({"hashes": hashes}))
    assert se.verify_freeze(run, root=tmp_path)["hashes"] == hashes
    (tmp_path / "b.csv").write_text("labels edited after freeze")
    with pytest.raises(SystemExit):
        se.verify_freeze(run, root=tmp_path)
    (tmp_path / "b.csv").unlink()
    with pytest.raises(SystemExit):
        se.verify_freeze(run, root=tmp_path)


def test_outcomes_unreadable_before_predictions_are_sealed(tmp_path):
    labels = tmp_path / "labels.csv"
    labels.write_text("patient_id,age,sex,idh,mgmt,gbm,codel\nP1,50,1,0,1,1,\nP2,40,0,1,0,0,\n")
    seal = tmp_path / "sealed.json"
    with pytest.raises(RuntimeError):
        se.read_outcomes(labels, ["P1", "P2"], seal)
    seal.write_text("{}")
    _, targets = se.read_outcomes(labels, ["P1", "P2"], seal)
    assert targets["mgmt"].tolist() == [1.0, 0.0]
    assert np.isnan(targets["codel"]).all()


def test_covariates_reader_returns_only_age_and_sex(tmp_path):
    labels = tmp_path / "labels.csv"
    labels.write_text("patient_id,age,sex,idh,mgmt,gbm\nP1,50,1,0,1,1\nP2,40,0,1,0,0\n")
    assert se.read_covariates(labels, ["P2", "P1"]).tolist() == [[40.0, 0.0], [50.0, 1.0]]


def test_harmonization_is_label_free_and_matches_reference_moments():
    rng = np.random.default_rng(0)
    X = rng.normal(3.0, 2.0, size=(200, 5))
    ref_mean, ref_std = np.arange(5.0), np.full(5, 0.5)
    H = se.harmonize(X, ref_mean, ref_std)
    assert np.allclose(H.mean(0), ref_mean) and np.allclose(H.std(0), ref_std)
    assert list(se.harmonize.__code__.co_varnames[:3]) == ["X", "reference_mean", "reference_std"]


def test_inner_teachers_never_train_on_outer_or_inner_validation_rows():
    rng = np.random.default_rng(1)
    idh = rng.integers(0, 2, 100).astype(float)
    idh[:3] = np.nan
    folds = np.arange(100) % rx.OUTER_FOLDS
    splits = rx.inner_splits(folds, idh, seed=42)
    for k in range(rx.OUTER_FOLDS):
        outer_train = set(np.flatnonzero(folds != k))
        validation = [set(v) for _, v in splits[k]]
        assert set().union(*validation) == outer_train  # inner folds partition the outer training set
        for j in range(rx.INNER_FOLDS):
            rows = set(rx.inner_teacher_rows(splits, k, j))
            assert rows <= outer_train and not rows & validation[j] and not rows & set(np.flatnonzero(folds == k))


def test_ucsf_prevalence_matched_mgmt_definition(tmp_path):
    meta = tmp_path / "ucsf.csv"
    meta.write_text("ID,MGMT index\nUCSF-PDGM-004,0\nUCSF-PDGM-005,8\nUCSF-PDGM-007,9\nUCSF-PDGM-008,17\n"
                    "UCSF-PDGM-009,unknown\nUCSF-PDGM-0429_FU003d,17\n")
    ids = [f"UCSF-PDGM:UCSF-PDGM-{n:04d}" for n in (4, 5, 7, 8, 9)]
    y = se.ucsf_mgmt_index_definition(meta, ids, cutoff=9)
    assert y[:4].tolist() == [0.0, 0.0, 1.0, 1.0] and np.isnan(y[4])


def test_holm_adjustment():
    assert np.allclose(rx.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert np.allclose(se.holm([0.01, 0.04, 0.03]), rx.holm([0.01, 0.04, 0.03]))


def test_fit_base_model_matches_nested_stacked_probe():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(120, 6))
    y = (X[:, 0] + rng.normal(size=120) > 0).astype(float)
    inner, outer, choice = nsp.fit_base(X[:90], y[:90], X[90:], seed=7)
    fitted = rx.fit_base_model(X[:90], y[:90], seed=7)
    assert fitted["C"] == choice["C"] and np.isclose(fitted["tau"], choice["temperature"])
    assert np.allclose(fitted["oof"], inner) and np.allclose(rx.base_logit(fitted, X[90:]), outer)
