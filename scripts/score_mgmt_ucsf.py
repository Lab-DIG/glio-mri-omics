#!/usr/bin/env python3
"""Score the frozen MGMT version-1 method on UCSF once, with every baseline (reports/mgmt_plan.md).

    python scripts/score_mgmt_ucsf.py

Order, enforced in code:
1. The MGMT freeze (outputs/mgmt_v1/freeze.json) and the earlier re-experiment
   freeze (outputs/reexperiment_v1/freeze.json) must both verify unchanged.
2. outputs/mgmt_v1/external_ucsf must not exist (one-time test).
3. New-method predictions are made from UCSF embeddings only and sealed.
4. Baselines are scored by scripts/score_external.py --cohort ucsf (its own
   one-time run, with its own sealed predictions) unless that run already exists.
5. Only then are UCSF outcomes read; metrics, paired comparisons and the
   pre-registered success decision are written.
"""
import argparse
import csv
import json
import pickle
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_arms import ROOT, paired_delta, sha256  # noqa: E402
from mgmt_multisite import load_cohort, treat  # noqa: E402
from reexperiment import base_logit  # noqa: E402
from score_external import (UCSF_METADATA, holm, primary_result, read_outcomes,  # noqa: E402
                            ucsf_mgmt_index_definition, verify_freeze)

MGMT_RUN = ROOT / "outputs/mgmt_v1"
OLD_RUN = ROOT / "outputs/reexperiment_v1"
LABELS = ROOT / "data/manifests/labels_ucsf.csv"


def old_predictions(path):
    """Raw-variant baseline logits from the earlier one-time UCSF run: {(encoder, arm, target): {pid: logit}}."""
    out = {}
    with Path(path).open(newline="") as handle:
        for r in csv.DictReader(handle):
            if r["variant"] == "raw":
                out.setdefault((r["encoder"], r["arm"], r["target"]), {})[r["patient_id"]] = float(r["logit"])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    freeze = verify_freeze(MGMT_RUN)
    verify_freeze(OLD_RUN)
    out = MGMT_RUN / "external_ucsf"
    if out.exists():
        raise SystemExit(f"{out} exists: UCSF has already been scored for MGMT version 1")
    with (MGMT_RUN / "frozen/model.pkl").open("rb") as handle:
        frozen = pickle.load(handle)
    encoder, treatment = frozen["encoder"], frozen["treatment"]

    # Step 3: new-method predictions from embeddings only (load_cohort's label column is not used here).
    ids, X, _ = load_cohort(encoder, "ucsf")
    z_new = base_logit(frozen["model"], treat(X, treatment))
    out.mkdir(parents=True)
    with (out / "predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["patient_id", "encoder", "treatment", "logit"])
        writer.writerows((p, encoder, treatment, float(v)) for p, v in zip(ids, z_new))
    seal = {"sealed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "predictions_sha256": sha256(out / "predictions.csv"), "patients": len(ids),
            "freeze_sha256": sha256(MGMT_RUN / "freeze.json")}
    (out / "sealed.json").write_text(json.dumps(seal, indent=2) + "\n")

    # Step 4: baselines (their own one-time run).
    old_out = OLD_RUN / "external_ucsf"
    if not old_out.exists():
        subprocess.run([sys.executable, str(ROOT / "scripts/score_external.py"), "--cohort", "ucsf"], check=True)
    old = old_predictions(old_out / "predictions.csv")

    # Step 5: outcomes, only now.
    _, targets = read_outcomes(LABELS, ids, out / "sealed.json")
    y = {"mgmt": targets["mgmt"], "mgmt_index9": ucsf_mgmt_index_definition(UCSF_METADATA, ids)}
    idh_wt = targets["idh"] == 0
    align = lambda key: np.array([old[key][p] for p in ids])
    baselines = {"age_sex": align(("none", "AS", "mgmt")), f"old_{encoder}_A": align((encoder, "A", "mgmt"))}
    for e in ("neurovfm_pretrained_model_v1", "neurovfm_adapted_5epoch_model_v1", "utsw_conv_autoencoder_epoch5",
              "utsw_resnet18_vicreg_epoch5", "resnet18_vicreg_untrained_seed42"):
        baselines.setdefault(f"old_{e}_A", align((e, "A", "mgmt")))

    rng = lambda k: np.random.default_rng(args.seed + k)
    results = {"selected": {"encoder": encoder, "treatment": treatment}, "n_patients": len(ids)}
    for k, (target, yt) in enumerate(y.items()):
        results[f"new_{target}"] = primary_result(yt, z_new, rng(k))
        results[f"new_{target}_idh_wildtype"] = primary_result(np.where(idh_wt, yt, np.nan), z_new, rng(10 + k))
        results[f"baselines_{target}"] = {name: primary_result(yt, z, rng(20 + k)) for name, z in baselines.items()}
    comparisons = {}
    for k, name in enumerate(("age_sex", f"old_{encoder}_A")):
        delta, low, high, n, n_pos, p = paired_delta(y["mgmt"], baselines[name], z_new, rng(40 + k))
        comparisons[name] = {"delta_auroc": delta, "ci_low": low, "ci_high": high, "n": n, "n_positive": n_pos, "p": p}
    for (name, row), adj in zip(comparisons.items(), holm([c["p"] for c in comparisons.values()])):
        row["p_holm"] = float(adj)
    results["paired_vs_baselines_mgmt"] = comparisons
    primary = results["new_mgmt"]
    results["success"] = bool(primary["ci_low"] > 0.5 and all(c["delta_auroc"] > 0 and c["ci_low"] > 0 and
                                                              c["p_holm"] < 0.05 for c in comparisons.values()))
    results["success_rule"] = freeze["success"]
    (out / "results.json").write_text(json.dumps(results, indent=2, default=float) + "\n")
    print(f"[MGMT v1] {encoder} ({treatment}) UCSF MGMT AUROC {primary['auroc']:.3f} "
          f"[{primary['ci_low']:.3f}, {primary['ci_high']:.3f}] n={primary['n']} -> "
          f"{'SUCCESS' if results['success'] else 'NOT MET'}", flush=True)
    for name, c in comparisons.items():
        print(f"  vs {name}: delta {c['delta_auroc']:+.3f} [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}] p_holm {c['p_holm']:.3f}")


if __name__ == "__main__":
    sys.exit(main())
