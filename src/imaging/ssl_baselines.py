"""Image-only 3D MRI baselines and split-guarded data loading."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets import resnet18
from torch.utils.data import Dataset

from imaging.volumes import load_case


ROOT = Path(__file__).resolve().parents[2]
MODALITIES = ("t1", "t1ce", "t2", "flair")
COHORTS = {"UPENN-GBM", "UTSW-Glioma", "UCSF-PDGM", "TCGA-LGG"}


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("Empty CSV: " + str(path))
    return rows


def resolve_local(path):
    resolved = (ROOT / path).resolve()
    resolved.relative_to(ROOT)
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_case_hashes(cases):
    for case in cases:
        for modality in MODALITIES:
            recorded = case["hashes"].get(modality)
            if not recorded or file_sha256(case["paths"][modality]) != recorded:
                raise ValueError("Missing or changed MRI hash: " + case["exam_id"] + "/" + modality)


def select_cases(inventory_path, split_path, allow_automated_qc=False):
    """Join an explicit patient split to the imaging-only file inventory."""
    inventory = read_csv(inventory_path)
    split_rows = read_csv(split_path)
    by_exam = defaultdict(list)
    for row in inventory:
        by_exam[row["exam_id"]].append(row)
    cases = {}
    for exam_id, rows in by_exam.items():
        first = rows[0]
        if first["cohort"] not in COHORTS:
            raise ValueError("Unapproved cohort in imaging inventory")
        indexed = {r["modality"]: r for r in rows}
        if len(rows) != 5 or set(indexed) != set(MODALITIES) | {"segmentation"}:
            raise ValueError("Expected one selected four-sequence set and one mask: " + exam_id)
        if any(r["patient_id"] != first["patient_id"] or r["cohort"] != first["cohort"] for r in rows):
            raise ValueError("Conflicting case identifiers: " + exam_id)
        paths = {key: str(resolve_local(indexed[key]["image_path"])) for key in MODALITIES}
        cases[exam_id] = {
            "patient_id": first["patient_id"], "exam_id": exam_id,
            "cohort": first["cohort"], "paths": paths,
            "hashes": {key: indexed[key].get("image_sha256") for key in MODALITIES},
            "qc_status": first["qc_status"],
            "prior_debug_exposure": first["prior_debug_exposure"],
        }
    seen_exams, patient_splits, selected = set(), {}, []
    for row in split_rows:
        patient, exam, split = row.get("patient_id"), row.get("exam_id"), row.get("split")
        if split not in ("train", "validation", "external"):
            raise ValueError("Split must be train, validation or external")
        if exam not in cases or patient != cases[exam]["patient_id"]:
            raise ValueError("Split identifier does not match imaging inventory: " + str(exam))
        if exam in seen_exams or (patient in patient_splits and patient_splits[patient] != split):
            raise ValueError("Repeated exam or patient split leakage: " + str(exam))
        quality = cases[exam]["qc_status"]
        synthetic = (quality == "synthetic" and all("/outputs/debug/ssl_synthetic/" in path
                     for path in cases[exam]["paths"].values()))
        automated = allow_automated_qc and quality in (
            "automated_pass;expert_unreviewed",
            "automated_pass_mri;mask_empty;expert_unreviewed")
        if not synthetic and not automated and not any(marker in quality for marker in ("expert_pass_validated", "expert_pass_reported")):
            raise ValueError("Patient lacks expert QC pass: " + patient)
        if split == "external" and cases[exam]["prior_debug_exposure"] == "true":
            raise ValueError("Debug-exposed patient cannot be untouched external evaluation: " + patient)
        seen_exams.add(exam)
        patient_splits[patient] = split
        selected.append({**cases[exam], "split": split})
    if not any(case["split"] == "train" for case in selected):
        raise ValueError("At least one training patient is required")
    return sorted(selected, key=lambda case: case["exam_id"])


def preprocess(paths, spatial_size):
    """RAS, geometry-checked, per-channel nonzero z-score, resize, clamp."""
    data, _, _ = load_case(paths)
    channels = []
    for channel in data:
        support = channel != 0
        if support.sum() < 100:
            raise ValueError("Too few nonzero MRI voxels")
        values = channel[support]
        mean = float(values.mean())
        std = float(values.std())
        if not np.isfinite(std) or std < 1e-6:
            raise ValueError("Near-constant MRI channel")
        normalized = np.zeros_like(channel, dtype=np.float32)
        normalized[support] = np.clip((values - mean) / std, -5.0, 5.0) / 5.0
        channels.append(normalized)
    image = torch.from_numpy(np.stack(channels)).unsqueeze(0)
    image = F.interpolate(image, size=spatial_size, mode="trilinear", align_corners=False)
    support = F.interpolate(torch.from_numpy((data != 0).astype(np.float32)).unsqueeze(0),
                            size=spatial_size, mode="nearest")
    image = image * support
    if not torch.isfinite(image).all():
        raise ValueError("Nonfinite preprocessed image")
    return image.squeeze(0).contiguous()


class MRIDataset(Dataset):
    def __init__(self, cases, spatial_size):
        self.cases = list(cases)
        self.spatial_size = tuple(spatial_size)

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, index):
        return preprocess(self.cases[index]["paths"], self.spatial_size)


def augment_intensity(x, noise_std=0.02):
    """Mild independent views without moving anatomy or deleting tumor voxels."""
    support = (x != 0).float()
    gain = 0.9 + 0.2 * torch.rand((x.shape[0], x.shape[1], 1, 1, 1), device=x.device)
    bias = (torch.rand_like(gain) - 0.5) * 0.04
    return ((x * gain + bias + torch.randn_like(x) * noise_std) * support).clamp(-1, 1)


class ResNet18VICReg(nn.Module):
    def __init__(self, projector_dim=256):
        super().__init__()
        self.encoder = resnet18(spatial_dims=3, n_input_channels=4, num_classes=2)
        self.encoder.fc = nn.Identity()
        self.projector = nn.Sequential(
            nn.Linear(512, 1024), nn.BatchNorm1d(1024), nn.ReLU(inplace=True),
            nn.Linear(1024, 1024), nn.BatchNorm1d(1024), nn.ReLU(inplace=True),
            nn.Linear(1024, projector_dim),
        )

    def encode(self, x):
        net = self.encoder
        x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        x = net.layer4(net.layer3(net.layer2(net.layer1(x))))
        return x.mean(dim=(2, 3, 4)), x

    def forward(self, x):
        global_feature, _ = self.encode(x)
        return self.projector(global_feature)


def vicreg_loss(z1, z2, invariance_weight=25.0, variance_weight=25.0, covariance_weight=1.0):
    if z1.shape != z2.shape or z1.ndim != 2 or z1.shape[0] < 2:
        raise ValueError("VICReg requires paired [batch, dim] features with batch >= 2")
    invariance = F.mse_loss(z1, z2)
    centered = [z - z.mean(dim=0) for z in (z1, z2)]
    variance = sum(F.relu(1 - torch.sqrt((z.var(dim=0, unbiased=True)) + 1e-4)).mean()
                   for z in (z1, z2)) / 2
    covariance = 0.0
    for z in centered:
        cov = z.T @ z / (z.shape[0] - 1)
        covariance = covariance + (cov.square().sum() - cov.diagonal().square().sum()) / z.shape[1]
    covariance = covariance / 2
    total = invariance_weight * invariance + variance_weight * variance + covariance_weight * covariance
    return total, {"invariance": float(invariance.detach()),
                   "variance": float(variance.detach()), "covariance": float(covariance.detach())}


class ConvAutoencoder3D(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = []
        channels = (4, 32, 64, 128, 256)
        for input_channels, output_channels in zip(channels[:-1], channels[1:]):
            blocks.extend((nn.Conv3d(input_channels, output_channels, 3, stride=2, padding=1),
                           nn.GroupNorm(min(8, output_channels), output_channels), nn.SiLU()))
        self.encoder = nn.Sequential(*blocks)
        decoder = []
        for input_channels, output_channels in ((256, 128), (128, 64), (64, 32), (32, 4)):
            decoder.extend((nn.ConvTranspose3d(input_channels, output_channels, 4, stride=2, padding=1),
                            nn.GroupNorm(min(8, output_channels), output_channels) if output_channels != 4 else nn.Identity(),
                            nn.SiLU() if output_channels != 4 else nn.Tanh()))
        self.decoder = nn.Sequential(*decoder)

    def encode(self, x):
        feature_map = self.encoder(x)
        return feature_map.mean(dim=(2, 3, 4)), feature_map

    def forward(self, x):
        return self.decoder(self.encoder(x))


def reconstruction_loss(predicted, target):
    if predicted.shape != target.shape:
        raise ValueError("Autoencoder output and MRI target shapes differ")
    support = (target != 0).float()
    foreground = ((predicted - target).abs() * support).sum() / support.sum().clamp_min(1)
    background = ((predicted - target).abs() * (1 - support)).mean()
    return foreground + 0.1 * background


def make_model(name):
    if name == "resnet18_vicreg":
        return ResNet18VICReg()
    if name == "conv_autoencoder":
        return ConvAutoencoder3D()
    raise ValueError("Unknown SSL baseline: " + str(name))
