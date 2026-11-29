"""Checks for the v2 additions (extra training-only cohorts, per-key partial teachers; tmonet_mri_distill_v2 plan)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
tm = pytest.importorskip("train_mri_distillation")
et = pytest.importorskip("export_tmonet_targets")


def toy_rows(n_dev=60, n_extra=8):
    rng = np.random.default_rng(0)
    rows = [{"patient_id": f"{'UTSW' if i % 2 else 'UPENN'}:{i}", "cohort": "utsw" if i % 2 else "upenn",
             "mgmt": int(rng.integers(2)), "idh": "1" if i % 7 == 0 else "0"} for i in range(n_dev)]
    rows += [{"patient_id": f"TCGA-GBM:TCGA-XX-{i:04d}", "cohort": "tcga_gbm", "mgmt": int(i % 2),
              "idh": "1" if i == 0 else "0"} for i in range(n_extra)]
    return rows, n_dev


def test_extra_cohort_always_trains_never_held_out():
    rows, n_dev = toy_rows()
    extra = set(range(n_dev, len(rows)))
    keys = list(et.split_keys(rows, n_dev))
    assert len(keys) == tm.REPEATS * tm.FOLDS * (1 + 2 * tm.INNER)
    for key, tr, held in keys:
        assert extra <= set(tr.tolist()), key
        assert not extra & set(held.tolist()), key
        assert not set(tr.tolist()) & set(held.tolist()), key


def test_extra_cohort_leaves_development_folds_unchanged():
    rows, n_dev = toy_rows()
    with_extra = {k: (tr[tr < n_dev], held) for k, tr, held in et.split_keys(rows, n_dev)}
    without = {k: (tr, held) for k, tr, held in et.split_keys(rows[:n_dev])}
    assert with_extra.keys() == without.keys()
    for k in without:
        assert np.array_equal(with_extra[k][0], without[k][0]) and np.array_equal(with_extra[k][1], without[k][1])


def test_with_extra_drops_idh_mutant_extras_only_when_asked():
    idh_mut = np.array([False] * 5 + [True, False])
    extra = np.array([5, 6])
    assert tm.with_extra(np.array([0, 1]), extra).tolist() == [0, 1, 5, 6]
    assert tm.with_extra(np.array([0, 1]), extra, idh_mut).tolist() == [0, 1, 6]


def test_crossfit_groups_are_deterministic_balanced_and_complete():
    y = np.array([0, 1] * 30)
    members = list(range(0, 60, 1))
    a = et.crossfit_groups("r0_k0_i-1", members, y)
    b = et.crossfit_groups("r0_k0_i-1", members, y)
    assert a == b and set(a) == set(members)
    for c in (0, 1):
        sizes = np.bincount([a[i] for i in members if y[i] == c], minlength=et.CROSSFIT)
        assert sizes.max() - sizes.min() <= 1


def test_v1_defaults_unchanged():
    assert tm.OUT.name == "tmonet_mri_distill_v1" and tm.GRID.name == "tmonet_mri_distill_grid.json"
    assert et.PACKAGE.name == "TMO-NET" and et.out_dir() == tm.OUT / "targets"


@pytest.mark.skipif(not (et.ROOT / "outputs/tmonet_mri_distill_v2/targets/tmonet_partial_pooled_crossfit.npz").exists(),
                    reason="v2 cross-fit targets not built")
def test_built_crossfit_targets_keep_train_and_heldout_masks_disjoint():
    """Bookkeeping of the built file: training targets only for training patients, held-out predictions only for held-out."""
    d = np.load(et.ROOT / "outputs/tmonet_mri_distill_v2/targets/tmonet_partial_pooled_crossfit.npz")
    import json
    meta = json.loads(str(d["meta"]))
    assert meta["independent"] and meta["targets_out_of_sample"] and meta["crossfit_groups"] == et.CROSSFIT
    for k in d.files:
        if k.startswith("heldout_p__"):
            p = d["p__" + k[len("heldout_p__"):]]
            assert not (np.isfinite(p) & np.isfinite(d[k])).any()


@pytest.mark.parametrize("crossfit", [False, True])
def test_partial_teacher_fits_exclude_heldout_and_own_group(tmp_path, monkeypatch, crossfit):
    """Runs refit_partial_targets on a toy universe with the trainer stubbed out and records every fit's patients:
    no fit contains a held-out TCGA patient of its key, and (cross-fit) no training target comes from a fit that
    contained that patient."""
    import contextlib
    import io
    import types
    rows, n_dev = toy_rows(n_dev=60, n_extra=8)
    for i in range(0, n_dev, 3):  # every third development patient is a paired TCGA-LGG patient
        rows[i] = {**rows[i], "patient_id": f"TCGA-LGG:TCGA-LG-{i:04d}", "cohort": "tcga_lgg"}
    mri_ids = [r["patient_id"] for r in rows]
    paired = [i for i, pid in enumerate(mri_ids) if pid.startswith(et.PAIRED_PREFIXES)]
    tcga_of = {i: mri_ids[i].split(":", 1)[1][:12] for i in paired}
    labels = {t: {"mgmt": str(rows[i]["mgmt"]), "cohort": "GBM" if mri_ids[i].startswith("TCGA-GBM") else "LGG"}
              for i, t in tcga_of.items()}
    labels.update({f"TCGA-UN-{j:04d}": {"mgmt": str(j % 2), "cohort": "GBM"} for j in range(20)})  # unpaired pool
    (tmp_path / "code").mkdir()
    for f in ("finetune.py", "tmonet_model.py"):
        (tmp_path / "code" / f).write_text("")
    monkeypatch.setattr(et, "PACKAGE", tmp_path)
    monkeypatch.setattr(et, "package_training_code", lambda: (None, None))
    omics = types.SimpleNamespace(index=set(labels))
    monkeypatch.setattr(et, "read_omics", lambda g, m: (omics, omics))
    monkeypatch.setattr(et, "tcga_labels", lambda: labels)
    monkeypatch.setattr(et, "ft_split", lambda: contextlib.nullcontext(io.StringIO("patient_id,cohort,split\n")))
    seen = {}

    def lower(tmm, g, m, patients):
        seen["patients"] = patients
        return None, np.arange(len(patients), dtype=np.float32)[:, None], np.zeros((len(patients), 256), np.float32)
    fits = []
    monkeypatch.setattr(et, "lower_activations", lower)
    monkeypatch.setattr(et, "fit_partial", lambda tmm, ft, enc, H, y, *a: fits.append({seen["patients"][int(h)] for h in H[:, 0]}) or [len(fits) - 1])
    produced = {}  # (key, n) -> fit index that produced training target n

    def logits(models, H):
        return np.full(len(H), 1e-3 * models[0])  # logit encodes the producing fit (float32-safe)
    monkeypatch.setattr(et, "partial_logits", logits)
    args = types.SimpleNamespace(gex=Path("g"), methy=Path("m"), teacher="t", extra_cohorts=["tcga_gbm"])
    et.refit_partial_targets(args, rows, n_dev, paired, tcga_of, mri_ids, tmp_path, crossfit)
    d = np.load(tmp_path / "t.npz")
    keys = list(et.split_keys(rows, n_dev))
    per_key = et.CROSSFIT if crossfit else 1
    assert len(fits) == len(keys) * per_key
    for n_key, (key, tr, held) in enumerate(keys):
        held_tcga = {tcga_of[i] for i in held if i in tcga_of}
        key_fits = fits[n_key * per_key:(n_key + 1) * per_key]
        assert held_tcga and all(not (f & held_tcga) for f in key_fits), key
        p = d[f"p__{key}"]
        for n, i in enumerate(paired):
            if i in set(tr.tolist()):
                fit = int(round(float(np.log(p[n] / (1 - p[n]))) / 1e-3))  # decode the producing fit
                if crossfit:
                    assert tcga_of[i] not in fits[fit], (key, tcga_of[i])
                else:
                    assert fits[fit] == key_fits[0]
