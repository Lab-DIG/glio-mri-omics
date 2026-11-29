"""T1ce + FLAIR self-supervised backbones for the MGMT phase (ssl.md; reports/mgmt_plan.md version 2).

Two-sequence counterparts of the four-sequence baselines in ssl_baselines.py,
which is left unchanged: same preprocessing (RAS, per-channel non-zero z-score,
clamp, trilinear resize, support mask), same VICReg loss and augmentation, but a
2-channel ResNet18. NeuroVFM needs no architectural change (it encodes one series
at a time); only the series it sees changes.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets import resnet18
from torch.utils.data import Dataset

from imaging.volumes import volume

SEQUENCES = ("t1ce", "flair")


def preprocess_pair(paths, spatial_size):
    """[2, *spatial_size] tensor from the T1ce and FLAIR volumes (same rules as ssl_baselines.preprocess)."""
    images, arrays = [], []
    for sequence in SEQUENCES:
        image, data = volume(paths[sequence])
        images.append(image)
        arrays.append(data)
    if images[0].shape != images[1].shape or not np.allclose(images[0].affine, images[1].affine, atol=1e-4, rtol=0):
        raise ValueError("T1ce/FLAIR geometry mismatch")
    data = np.stack(arrays)
    channels = []
    for channel in data:
        support = channel != 0
        if support.sum() < 100:
            raise ValueError("Too few nonzero MRI voxels")
        values = channel[support]
        mean, std = float(values.mean()), float(values.std())
        if not np.isfinite(std) or std < 1e-6:
            raise ValueError("Near-constant MRI channel")
        normalized = np.zeros_like(channel, dtype=np.float32)
        normalized[support] = np.clip((values - mean) / std, -5.0, 5.0) / 5.0
        channels.append(normalized)
    image = torch.from_numpy(np.stack(channels)).unsqueeze(0)
    image = F.interpolate(image, size=spatial_size, mode="trilinear", align_corners=False)
    support = F.interpolate(torch.from_numpy((data != 0).astype(np.float32)).unsqueeze(0), size=spatial_size,
                            mode="nearest")
    image = image * support
    if not torch.isfinite(image).all():
        raise ValueError("Nonfinite preprocessed image")
    return image.squeeze(0).contiguous()


class PairDataset(Dataset):
    def __init__(self, cases, spatial_size):
        self.cases, self.spatial_size = list(cases), tuple(spatial_size)

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, index):
        return preprocess_pair(self.cases[index]["paths"], self.spatial_size)


class ResNet18VICRegPair(nn.Module):
    """ssl_baselines.ResNet18VICReg with a 2-channel (T1ce, FLAIR) input."""

    def __init__(self, projector_dim=256):
        super().__init__()
        self.encoder = resnet18(spatial_dims=3, n_input_channels=len(SEQUENCES), num_classes=2)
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
