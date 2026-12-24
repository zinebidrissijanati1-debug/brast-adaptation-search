"""R2.8: sensitivity of the multi-objective selection to weights, normalisation and candidate pool.
Usage: python analysis/selection_sensitivity.py  [pilot_json v2root out_csv]"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import paths

import sys, json, itertools, numpy as np, pandas as pd
from scipy.stats import rankdata
P = json.load(open(sys.argv[1] if len(sys.argv) > 3 else paths.PILOT)); r = sys.argv[2] if len(sys.argv) > 3 else str(paths.V2)
C = ['BUSBRA', 'BUSI_WHU', 'BUSI']
B = {c: json.load(open(f"{r}/perfold_search/stageB_{c}.json")) for c in C}
raw = {c: np.array([[x['fold_summary']['accuracy_mean'], x['fold_summary']['sensitivity_malignant_mean'],
                     x['fold_summary']['ece_mean'], x['params']] for x in B[c]]) for c in C}
ext = {c: np.array(P[c]['ext']) for c in C}
HIGHER = np.array([True, True, False, False])          # accuracy, sensitivity up; ECE, cost down
W0 = np.array([1.0, 0.6, 0.4, 0.15])

def normalise(X, how):
    out = np.empty_like(X, dtype=float)
    for j in range(X.shape[1]):
        v = X[:, j].astype(float)
        if how == 'min-max':
            n = (v - v.min()) / (v.max() - v.min()) if v.max() > v.min() else np.full_like(v, .5)
        elif how == 'z-score':
            n = (v - v.mean()) / v.std() if v.std() > 0 else np.zeros_like(v)
        elif how == 'rank':
            n = (rankdata(v) - 1) / (len(v) - 1)
        out[:, j] = n if HIGHER[j] else (n.max() + n.min() - n if how != 'rank' else 1 - n)
    return out

def pick(c, w, how, keep=None):
    idx = np.arange(6) if keep is None else np.array(keep)
    s = normalise(raw[c][idx], how) @ w
    return idx[int(np.argmax(s))]

NORMS = ['min-max', 'z-score', 'rank']
print("published weights (1.0, 0.6, 0.4, 0.15):")
for how in NORMS:
    sel = {c: pick(c, W0, how) for c in C}
    print(f"  {how:8s} selects candidate {[int(sel[c]) for c in C]} -> mean external AUROC {np.mean([ext[c][sel[c]] for c in C]):.4f}")

print("\none-at-a-time weight changes (x0.5, x1.5, set to 0), min-max:")
names = ['accuracy', 'sensitivity', 'calibration', 'efficiency']
changes = []
for j, f in itertools.product(range(4), [0.5, 1.5, 0.0]):
    w = W0.copy(); w[j] *= f
    sel = [pick(c, w, 'min-max') for c in C]
    changed = [c for c, s in zip(C, sel) if s != 0]
    changes.append(len(changed))
    print(f"  {names[j]:11s} x{f:<3}: selection changes in {len(changed)}/3 folds {changed if changed else ''}"
          f" -> mean external AUROC {np.mean([ext[c][s] for c, s in zip(C, sel)]):.4f}")

rng = np.random.default_rng(0); Wd = rng.dirichlet(np.ones(4), 20000)
rows = []
print("\nweights drawn uniformly over the simplex (20,000 draws):")
for how in NORMS:
    sels = np.array([[pick(c, w, how) for c in C] for w in Wd])
    m = np.array([np.mean([ext[c][s] for c, s in zip(C, row)]) for row in sels])
    share_pub = (sels == 0).all(1).mean()
    distinct = [len(np.unique(sels[:, k])) for k in range(3)]
    print(f"  {how:8s}: distinct candidates selectable per fold {distinct}; published choice in all folds for {share_pub:.0%} of weights;"
          f" mean external AUROC min {m.min():.4f} / median {np.median(m):.4f} / max {m.max():.4f}")
    rows.append(dict(normalisation=how, distinct_BUSBRA=distinct[0], distinct_BUSI_WHU=distinct[1], distinct_BUSI=distinct[2],
                     share_same_as_published=share_pub, ext_min=m.min(), ext_median=np.median(m), ext_max=m.max()))
print(f"\nreference: pool mean {np.mean([ext[c].mean() for c in C]):.4f}, oracle {np.mean([ext[c].max() for c in C]):.4f}, "
      f"published choice {np.mean([ext[c][0] for c in C]):.4f}; plain ConvNeXt-Tiny (lr 1e-4, 5 seeds) 0.8555")

print("\ncandidate-pool stability (published weights, min-max): drop one other finalist, re-normalise, re-select")
lo = []
for c in C:
    ch = [k for k in range(1, 6) if pick(c, W0, 'min-max', keep=[i for i in range(6) if i != k]) != 0]
    lo.append(len(ch)); print(f"  {c:8s}: selection changes when dropping candidate(s) {ch} ({len(ch)}/5 pools)")
_o = sys.argv[3] if len(sys.argv) > 3 else str(paths.OUT / 'mo_sensitivity.csv'); paths.OUT.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(_o, index=False)
print(f"\nsummary: one-at-a-time changes altered >=1 fold in {sum(x > 0 for x in changes)}/12 variants; "
      f"leave-one-out pools changed the selection in {sum(lo)}/15 cases")
