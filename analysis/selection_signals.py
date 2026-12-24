"""Selection signals of the leakage-free search: in-distribution (Stage B) and cross-cohort AUROC
against external AUROC of the six finalists, and the external AUROC of each selection rule.
Usage: python analysis/selection_signals.py  [pilot_json v2root]"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import paths
import sys, json, numpy as np
from scipy.stats import spearmanr
P = json.load(open(sys.argv[1] if len(sys.argv) > 2 else paths.PILOT)); r = sys.argv[2] if len(sys.argv) > 2 else str(paths.V2)
C = ['BUSBRA', 'BUSI_WHU', 'BUSI']
B = {c: json.load(open(f"{r}/perfold_search/stageB_{c}.json")) for c in C}
def short(cfg): return f"{cfg['backbone']}/sc{cfg['n_scales']}/{cfg['adapter']}/frz{cfg['freeze_frac']}"
for c in C:
    print(c, [short(x['cfg']) for x in B[c]], "MO sorted:", all(B[c][i]['mo_normalized'] >= B[c][i+1]['mo_normalized'] for i in range(5)))
ext = {c: np.array(P[c]['ext']) for c in C}
print("pool mean", np.mean([ext[c].mean() for c in C]).round(4), "| oracle", np.mean([ext[c].max() for c in C]).round(4),
      "| MO pick (j0)", np.mean([ext[c][0] for c in C]).round(4))
iid = {c: np.array([x['fold_summary']['auroc_mean'] for x in B[c]]) for c in C}
xc = {c: np.array(P[c]['xc']).mean(1) for c in C}
print("IID pick (max Stage-B AUROC)", np.mean([ext[c][iid[c].argmax()] for c in C]).round(4),
      "| XC pick", np.mean([ext[c][xc[c].argmax()] for c in C]).round(4))
print("rho IID", [round(spearmanr(iid[c], ext[c])[0], 2) for c in C], "| rho XC", [round(spearmanr(xc[c], ext[c])[0], 2) for c in C])
print("resnet18_x1", np.mean([np.mean(list(P[c]['resnet18'].values())) for c in C]).round(4),
      "| convnext(3e-4)_x1", np.mean([np.mean(list(P[c]['convnext_plain_lr3e-4'].values())) for c in C]).round(4))
