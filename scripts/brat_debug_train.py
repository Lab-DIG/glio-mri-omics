#!/usr/bin/env python3
"""Debug self-supervised brat adaptation on 2–4 technical cases.

The frozen pretrained encoder supplies clean-view token targets. The student
sees fixed intensity-augmented views, and only its last DenseNet block is
updated. This is a training-loop check, not a validated model experiment.
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from brat_smoke import DEFAULT_WEIGHTS, ROOT, digest, load_vision, prepare


def tokens(features):
    features = F.leaky_relu(features.mean(dim=2, keepdim=True))
    return features.flatten(start_dim=2).transpose(1, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/debug/brat_overfit")
    args = parser.parse_args()
    if not 2 <= len(args.cases) <= 4:
        parser.error("Use 2–4 cases for the overfit check")
    if not 1 <= args.steps <= 100:
        parser.error("steps must be between 1 and 100")
    case_paths = [p.resolve() for p in args.cases]
    if len(set(case_paths)) != len(case_paths):
        parser.error("Duplicate cases are not allowed")
    cases = [json.loads(path.read_text()) for path in case_paths]
    allowed = {"UPENN-GBM", "UTSW-Glioma", "UCSF-PDGM"}
    for case in cases:
        paths = case.get("paths", {})
        if any(tuple(Path(paths[k]).parts[:2]) not in
               {("data", cohort) for cohort in allowed}
               for k in ("t1ce", "t1", "t2", "flair")):
            parser.error("Training cases must use only UPENN, UTSW or UCSF MRI paths")
    torch.manual_seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    start = time.perf_counter()
    model = load_vision(args.weights.resolve()).eval()
    layers = list(model.features.children())
    split = list(model.features._modules).index("denseblock4")
    # Split before denseblock4; all earlier layers remain frozen and their
    # feature maps can be cached for this fixed two-view overfit check.
    early = nn.Sequential(*layers[:split]).eval()
    tail = nn.Sequential(*layers[split:]).eval()
    for param in early.parameters():
        param.requires_grad_(False)
    optimizer = torch.optim.AdamW(tail.parameters(), lr=1e-4, weight_decay=0)
    references, students = [], []
    with torch.no_grad():
        for case in cases:
            image = prepare(case)
            support = (image.abs().sum(dim=0, keepdim=True) > 0).float()
            augmented = image * 1.1 + 0.02 * torch.randn_like(image) * support
            clean_early = early(image.unsqueeze(0))
            references.append(F.normalize(tokens(tail(clean_early)), dim=-1).detach())
            students.append(early(augmented.unsqueeze(0)).detach())
    losses = []
    for _ in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        values = []
        for source, target in zip(students, references):
            predicted = F.normalize(tokens(tail(source)), dim=-1)
            values.append((1 - (predicted * target).sum(dim=-1)).mean())
        loss = torch.stack(values).mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite self-supervised loss")
        losses.append(float(loss.detach()))
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        final = torch.stack([
            (1 - (F.normalize(tokens(tail(source)), dim=-1) * target).sum(dim=-1)).mean()
            for source, target in zip(students, references)
        ]).mean().item()
    report = {
        "status": "debug_overfit_completed", "experimental": True,
        "objective": "clean-view frozen pretrained token target versus fixed intensity-augmented student view; mean cosine distance",
        "trainable_scope": "DenseNet-169 denseblock4 and norm5 only; earlier layers and batch-norm statistics frozen",
        "cases": [str(p) for p in case_paths], "seed": 42, "steps": args.steps,
        "learning_rate": 1e-4, "loss_before_updates": losses[0],
        "loss_after_updates": final, "step_losses": losses,
        "checkpoint_sha256": digest(args.weights.resolve()),
        "preprocessing": "brat_smoke.prepare / upstream brat four-channel protocol",
        "elapsed_seconds": time.perf_counter() - start,
        "expert_review_status": "pending; no pilot model selection or quality claim",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save({"visual_encoder_state_dict": model.state_dict(), "report": report},
               args.output / "debug_visual_encoder.pt")
    (args.output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
