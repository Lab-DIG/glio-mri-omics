"""Checkpoint-compatible, image-only NeuroVFM masked feature adaptation.

The released encoder contains no predictor or EMA teacher. This module loads
every encoder tensor strictly and initializes those training components anew.
"""
import copy
import hashlib
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from nibabel.processing import resample_to_output
from torch import nn
from torch.nn import functional as F


PATCH = (4, 16, 16)
MODALITIES = ("t1", "t1ce", "t2", "flair")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def positional_encoding(coords, dim=30):
    """Matches positional_encodings.PositionalEncoding3D for three axes."""
    if dim % 6:
        raise ValueError("Position dimension must be divisible by six")
    half = dim // 6
    inv = 1.0 / (10000 ** (torch.arange(half, device=coords.device, dtype=torch.float32) / half))
    pieces = []
    for axis in range(3):
        angle = coords[:, axis:axis + 1].float() * inv
        pieces.append(torch.stack((angle.sin(), angle.cos()), dim=-1).flatten(1))
    return torch.cat(pieces, dim=-1)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(768, 2304)
        self.proj = nn.Linear(768, 768, bias=False)

    def forward(self, x):
        n = x.shape[0]
        q, k, v = self.qkv(x).reshape(n, 3, 12, 64).permute(1, 2, 0, 3).unbind(0)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(0, 1).reshape(n, 768))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(768, 3072)
        self.fc2 = nn.Linear(3072, 768)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.mixer = Attention()
        self.norm1 = nn.LayerNorm(768, eps=1e-6)
        self.norm2 = nn.LayerNorm(768, eps=1e-6)
        self.mlp = MLP()

    def forward(self, x, residual):
        residual = x if residual is None else residual + x
        x = self.mixer(self.norm1(residual))
        residual = residual + x
        x = self.mlp(self.norm2(residual))
        return x, residual


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(Block() for _ in range(12))
        self.norm = nn.LayerNorm(768, eps=1e-6)
        self.token_embed = nn.Module()
        self.token_embed.proj = nn.Linear(1024, 738)

    def forward(self, tokens, coords, trainable_blocks=12):
        x = torch.cat((self.token_embed.proj(tokens), positional_encoding(coords).to(tokens.dtype)), dim=-1)
        residual = None
        freeze_until = 12 - trainable_blocks
        for i, block in enumerate(self.blocks):
            if i < freeze_until:
                with torch.no_grad():
                    x, residual = block(x, residual)
            else:
                x, residual = block(x, residual)
        return self.norm(x + residual)


def load_encoder(weights):
    model = Encoder()
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model


def preprocess(path, spacing=(2.0, 2.0, 4.0), max_shape=(32, 128, 128)):
    """RPI, resample, center crop, MRI percentile scale, NeuroVFM tokens."""
    image = nib.load(str(path))
    if len(image.shape) != 3:
        raise ValueError(f"Expected 3D MRI: {path}")
    image = nib.as_closest_canonical(image)
    image = resample_to_output(image, voxel_sizes=spacing, order=1)
    array = np.asarray(image.dataobj, dtype=np.float32)
    if not np.isfinite(array).all() or np.count_nonzero(array) < 100:
        raise ValueError(f"Invalid or empty MRI: {path}")
    # nibabel canonical axes are RAS; reverse P and I, then put 4 mm axis first.
    array = np.transpose(array[:, ::-1, ::-1], (2, 1, 0)).copy()
    shape = tuple(min(int(s), int(m)) // p * p for s, m, p in zip(array.shape, max_shape, PATCH))
    if any(s < p for s, p in zip(shape, PATCH)):
        raise ValueError(f"MRI too small for patching: {path}")
    start = tuple((a - s) // 2 for a, s in zip(array.shape, shape))
    array = array[tuple(slice(b, b + s) for b, s in zip(start, shape))]
    low, high = np.percentile(array, (0.5, 99.5))
    if high <= low:
        raise ValueError(f"Constant MRI: {path}")
    array = np.clip(array, low, high)
    array = (array - array.min()) / max(float(array.max() - array.min()), 1e-8)
    foreground = array > np.percentile(array, 10)
    volume = torch.from_numpy(array.copy())
    mask = torch.from_numpy(foreground.copy())
    d, h, w = (shape[0] // 4, shape[1] // 16, shape[2] // 16)
    tokens = volume.reshape(d, 4, h, 16, w, 16).permute(0, 2, 4, 1, 3, 5).reshape(-1, 1024)
    mask_tokens = mask.reshape(d, 4, h, 16, w, 16).permute(0, 2, 4, 1, 3, 5).reshape(-1, 1024)
    # Keep tissue-edge patches; upstream's all-voxel filter discards nearly all
    # tokens after the lower-resolution adaptation used for GPU feasibility.
    keep = mask_tokens.float().mean(dim=1) >= 0.5
    coords = torch.stack(torch.meshgrid(torch.arange(d), torch.arange(h), torch.arange(w), indexing="ij"), -1).reshape(-1, 3)
    tokens = (tokens[keep] - 0.3141) / 0.2623
    coords = coords[keep]
    if len(tokens) < 8:
        raise ValueError(f"Too few foreground patches: {path}")
    return tokens.float(), coords.long()


class MaskedJEPA(nn.Module):
    def __init__(self, encoder, trainable_blocks=2):
        super().__init__()
        self.student = encoder
        self.teacher = copy.deepcopy(encoder)
        self.trainable_blocks = trainable_blocks
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        for p in self.student.token_embed.parameters():
            p.requires_grad_(trainable_blocks == 12)
        for i, block in enumerate(self.student.blocks):
            for p in block.parameters():
                p.requires_grad_(i >= 12 - trainable_blocks)
        self.predictor = nn.Sequential(nn.Linear(798, 768), nn.GELU(), nn.Linear(768, 768))

    def forward(self, tokens, coords, mask_ratio=0.25):
        n = tokens.shape[0]
        n_target = max(1, min(n - 4, round(n * mask_ratio)))
        permutation = torch.randperm(n, device=tokens.device)
        target_idx, context_idx = permutation[:n_target], permutation[n_target:]
        with torch.no_grad():
            target = F.layer_norm(self.teacher(tokens, coords), (768,))[target_idx]
        context = self.student(tokens[context_idx], coords[context_idx], self.trainable_blocks)
        context_summary = context.mean(0, keepdim=True).expand(n_target, -1)
        predictor_input = torch.cat((context_summary, positional_encoding(coords[target_idx])), dim=1)
        prediction = self.predictor(predictor_input)
        return F.smooth_l1_loss(prediction, target), context.mean(0)

    @torch.no_grad()
    def update_teacher(self, momentum):
        for student, teacher in zip(self.student.parameters(), self.teacher.parameters()):
            teacher.lerp_(student, 1 - momentum)
