"""compare_arms.py: masked losses, cascade and leakage guard."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")
pytest.importorskip("matplotlib")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_arms as ca


def _problem(seed=0, n=40, d=6):
    rng = np.random.default_rng(seed)
    X = torch.tensor(rng.normal(size=(n, d)))
    y = torch.tensor(rng.integers(0, 2, n).astype(float))
    t = torch.tensor(rng.normal(size=n))
    w = torch.tensor(rng.normal(size=d))
    return X, y, t, w, torch.tensor(0.3)


@pytest.mark.parametrize("lam", [0.0, 0.5])
def test_missing_labels_do_not_change_the_loss(lam):
    X, y, t, w, b = _problem()
    reference = ca.probe_loss(w, b, X, y, C=1.0, t=t, lam=lam)

    # Extra patients with missing label and missing teacher target add nothing.
    extra = torch.tensor(np.random.default_rng(1).normal(size=(15, X.shape[1])))
    nan = torch.full((15,), float("nan"), dtype=torch.float64)
    padded = ca.probe_loss(w, b, torch.cat([X, extra]), torch.cat([y, nan]), C=1.0, t=torch.cat([t, nan]), lam=lam)
    assert torch.allclose(reference, padded)

    # Whatever features a masked patient has, the loss is unchanged.
    y_masked, t_masked = y.clone(), t.clone()
    y_masked[:5] = float("nan")
    t_masked[:5] = float("nan")
    first = ca.probe_loss(w, b, X, y_masked, C=1.0, t=t_masked, lam=lam)
    X_changed = X.clone()
    X_changed[:5] = 1e3
    second = ca.probe_loss(w, b, X_changed, y_masked, C=1.0, t=t_masked, lam=lam)
    assert torch.isfinite(first) and torch.allclose(first, second)


def test_missing_label_still_receives_distillation_only_when_teacher_known():
    X, y, t, w, b = _problem()
    y_masked = y.clone()
    y_masked[:5] = float("nan")  # label missing, teacher target present
    without_kl = ca.probe_loss(w, b, X, y_masked, C=1.0, t=t, lam=0.0)
    with_kl = ca.probe_loss(w, b, X, y_masked, C=1.0, t=t, lam=0.5)
    assert with_kl > without_kl


def test_kl_is_zero_when_student_matches_teacher():
    z = torch.tensor([-2.0, 0.0, 3.0], dtype=torch.float64)
    assert float(ca.masked_kl(z, z.clone(), 2.0)) == pytest.approx(0.0, abs=1e-10)


def test_cascade_equals_teacher_on_one_hot_inputs(tmp_path):
    rng = np.random.default_rng(0)
    path = tmp_path / "tcga.csv"
    lines = ["patient_id,age,sex,idh,mgmt,gbm"]
    for i in range(200):
        idh, mgmt = rng.integers(0, 2), rng.integers(0, 2)
        lines.append(f"P{i},{rng.uniform(20, 80):.1f},{rng.integers(0, 2)},{idh},{mgmt},{int(idh == 0 and rng.random() < 0.8)}")
    path.write_text("\n".join(lines) + "\n")
    teacher = ca.ReducedTeacher().fit(path, seed=0)
    idh, mgmt, age, sex = np.array([0.0, 1.0]), np.array([1.0, 0.0]), np.array([50.0, 30.0]), np.array([1.0, 0.0])
    expected = teacher.model.decision_function(teacher.design(idh, mgmt, age, sex))
    assert np.allclose(teacher.logit(idh, mgmt, age, sex), expected)
    assert np.isnan(teacher.logit(np.array([np.nan]), np.array([1.0]), np.array([50.0]), np.array([1.0])))[0]


def test_arm_inputs_and_missing_age_sex_rejected():
    data = {"X": np.ones((3, 4)), "age": np.array([40.0, 50.0, 60.0]), "sex": np.array([0.0, 1.0, 1.0])}
    assert ca.arm_features("A", data).shape == (3, 4)
    assert np.array_equal(ca.arm_features("AS", data), np.column_stack([data["age"], data["sex"]]))
    assert ca.arm_features("MA", data).shape == (3, 6)
    data["age"][1] = np.nan
    with pytest.raises(ValueError):
        ca.arm_features("MA", data)


def test_age_strata_skips_small_strata_and_pairs_against_age_sex():
    rng = np.random.default_rng(0)
    n = 300
    age = rng.uniform(20, 80, n)
    idh = (rng.random(n) < 1 / (1 + np.exp((age - 45) / 6))).astype(float)  # IDH-mutant mostly young
    labels = {"utsw_cv": {f"P{i}": {"age": str(age[i]), "idh": str(idh[i])} for i in range(n)}}
    predictions = []
    for i in range(n):
        for encoder, arm, z in (("none", "AS", -age[i]), ("enc", "A", -age[i] + rng.normal(0, 1))):
            predictions.append({"cohort": "utsw_cv", "patient_id": f"P{i}", "encoder": encoder, "arm": arm,
                                "target": "idh", "logit": z})
    rows = ca.age_strata(predictions, labels, np.random.default_rng(1))
    by_stratum = {r["stratum"] for r in rows if r["metric"] == "auroc" and np.isfinite(r["value"])}
    old = [r for r in rows if r["stratum"] == "age>=50"]
    n_pos_old = int(idh[age >= 50].sum())
    if n_pos_old < ca.MIN_PER_CLASS:
        assert old and all(r["note"].startswith("skipped") for r in old)
    else:
        assert "age>=50" in by_stratum
    # A model that only knows age cannot beat age+sex inside a stratum.
    for r in rows:
        if r["metric"] == "delta_auroc" and np.isfinite(r["value"]):
            assert r["value"] <= 0.02


def test_brats_encoders_refused_on_external_cohorts():
    with pytest.raises(ValueError):
        ca.check_no_brats_leakage(["utsw_brat_adapted_epoch5"], ["utsw", "ucsf"])
    with pytest.raises(ValueError):
        ca.check_no_brats_leakage(["brat_pretrained_frozen_visual_baseline"], ["upenn"])
    ca.check_no_brats_leakage(["utsw_resnet18_vicreg_epoch5"], ["utsw", "ucsf", "upenn"])
