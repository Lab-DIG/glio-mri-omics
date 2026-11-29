"""Guard the image-only baseline against split leakage and invalid objectives."""
import csv
import hashlib
import sys
from pathlib import Path

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("monai")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from imaging import ssl_baselines as ssl


def make_inventory(tmp_path, cohort="UTSW-Glioma"):
    rows = []
    for patient in ("BT0001", "BT0002"):
        for modality in (*ssl.MODALITIES, "segmentation"):
            path = tmp_path / patient / (modality + ".nii.gz")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            rows.append({"cohort": cohort, "patient_id": cohort + ":" + patient,
                         "exam_id": cohort + ":subject-record:" + patient,
                         "modality": modality, "image_path": str(path.relative_to(tmp_path)),
                         "image_sha256": hashlib.sha256(b"").hexdigest(),
                         "qc_status": "expert_pass_validated", "prior_debug_exposure": "false"})
    inventory = tmp_path / "inventory.csv"
    with inventory.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return inventory


def make_split(tmp_path, rows):
    path = tmp_path / "split.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("patient_id", "exam_id", "split"))
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_split_join_rejects_external_leakage_and_unknown_cohort(tmp_path, monkeypatch):
    monkeypatch.setattr(ssl, "ROOT", tmp_path)
    inventory = make_inventory(tmp_path)
    patient = "UTSW-Glioma:BT0001"
    exam = "UTSW-Glioma:subject-record:BT0001"
    split = make_split(tmp_path, [{"patient_id": patient, "exam_id": exam, "split": "train"}])
    assert ssl.select_cases(inventory, split)[0]["patient_id"] == patient
    ssl.verify_case_hashes(ssl.select_cases(inventory, split))
    (tmp_path / "BT0001" / "t1.nii.gz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed MRI hash"):
        ssl.verify_case_hashes(ssl.select_cases(inventory, split))
    rows = ssl.read_csv(inventory)
    for row in rows:
        if row["patient_id"] == patient:
            row["qc_status"] = "expert_decision_pending"
    with inventory.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="lacks expert QC pass"):
        ssl.select_cases(inventory, split)
    for row in rows:
        if row["patient_id"] == patient:
            row["qc_status"] = "automated_pass;expert_unreviewed"
    with inventory.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    assert ssl.select_cases(inventory, split, allow_automated_qc=True)[0]["patient_id"] == patient
    split = make_split(tmp_path, [{"patient_id": patient, "exam_id": exam, "split": "external"}])
    for row in rows:
        if row["patient_id"] == patient:
            row["qc_status"] = "expert_pass_validated"
            row["prior_debug_exposure"] = "true"
    with inventory.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="Debug-exposed"):
        ssl.select_cases(inventory, split)
    with pytest.raises(ValueError, match="Unapproved cohort"):
        ssl.select_cases(make_inventory(tmp_path, "TCGA-GBM"), split)


def test_vicreg_penalizes_collapsed_features_and_requires_two_patients():
    collapsed = torch.zeros(4, 8)
    total, components = ssl.vicreg_loss(collapsed, collapsed)
    assert torch.isfinite(total)
    assert components["variance"] > 0.9
    with pytest.raises(ValueError, match="batch >= 2"):
        ssl.vicreg_loss(collapsed[:1], collapsed[:1])


def test_models_backpropagate_with_four_channels():
    torch.set_num_threads(2)
    x = torch.randn(2, 4, 32, 32, 32)
    vicreg = ssl.ResNet18VICReg()
    z1, z2 = vicreg(ssl.augment_intensity(x)), vicreg(ssl.augment_intensity(x))
    loss, _ = ssl.vicreg_loss(z1, z2)
    loss.backward()
    assert any(p.grad is not None for p in vicreg.encoder.parameters())
    autoencoder = ssl.ConvAutoencoder3D()
    reconstructed = autoencoder(x)
    assert reconstructed.shape == x.shape
    ssl.reconstruction_loss(reconstructed, x).backward()
    assert any(p.grad is not None for p in autoencoder.encoder.parameters())
