"""Development data only: repeat the final-fit inner-CV epoch selection to test thread determinism."""
import json, sys
import numpy as np, torch
sys.path.insert(0, "/home/badboy-005/Desktop/calm-glio/scripts")
import train_mri_distillation as tm
threads = int(sys.argv[1]); torch.set_num_threads(threads)
rows = tm.development_rows()
y = np.array([r["mgmt"] for r in rows]); cohort = np.array([r["cohort"] for r in rows])
out = {"threads": torch.get_num_threads()}
for b in sys.argv[2:]:
    x = tm.embeddings(b, [r["patient_id"] for r in rows])
    inner = {e: np.full(len(y), np.nan) for e in tm.EPOCH_CHOICES}
    for itr, iva in tm.inner_folds(np.arange(len(y)), y, cohort, 0, 0):
        p = tm.fit_predict(x, y, cohort, itr, iva, np.full(len(itr), np.nan, np.float32), None, 0.0, 0.0, 2.0,
                           max(tm.EPOCH_CHOICES), 0, torch.device("cpu"))
        for e, v in p.items(): inner[e][iva] = v
    s = {e: tm.primary(y, v, cohort) for e, v in inner.items()}
    out[b] = {"scores": s, "epochs": max(s, key=lambda e: (s[e], -e))}
print(json.dumps(out))
