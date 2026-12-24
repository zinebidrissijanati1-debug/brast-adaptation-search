"""Pre-specified analysis of the pathology-aware input test (analysis_plan.json).
Usage: python analysis/pathology_input_analysis.py  [pathology_input_test_dir perfold_search_dir]"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import paths

import sys, json, numpy as np, pandas as pd
from scipy import stats
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
D, LR = sys.argv[1:3] if len(sys.argv) > 2 else [str(paths.PA), str(paths.PF)]
SEEDS, COH = [42, 1337, 2024, 7, 2718], ["BUSBRA", "BUSI_WHU", "BUSI"]
ARMS = ["control", "pa_input", "pa_input_acq"]
N_BOOT, BOOT_SEED = 2000, 20261220
pd.set_option("display.width", 220)

plan = json.load(open(f"{D}/analysis_plan.json"))
print("plan fixed:", plan["written_before_first_training"], "| primary:", plan["primary_comparison"][:60], "...")

def softmax1(lg):
    lg = lg.astype(np.float64); e = np.exp(lg - lg.max(1, keepdims=True)); return (e / e.sum(1, keepdims=True))[:, 1]
def ece(p1, y, n_bins=15):
    conf = np.maximum(p1, 1 - p1); acc = ((p1 >= 0.5).astype(int) == y).astype(float)
    b = np.linspace(0, 1, n_bins + 1); e = 0.0
    for i in range(n_bins):
        m = (conf > b[i]) & (conf <= b[i + 1])
        if m.any(): e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return e
def metrics(p1, y):
    pr = (p1 >= 0.5).astype(int); t80 = np.quantile(p1[y == 0], 0.80); t90 = np.quantile(p1[y == 1], 0.10)
    return dict(auroc=roc_auc_score(y, p1), acc=(pr == y).mean(), sens=(pr[y == 1] == 1).mean(),
                spec=(pr[y == 0] == 0).mean(), ece=ece(p1, y),
                sens_at_spec80=(p1[y == 1] > t80).mean(), spec_at_sens90=(p1[y == 0] < t90).mean())

# ---- load; check alignment and that control == saved baseline -------------
prob, y, idx, maxdiff = {a: {} for a in ARMS}, {}, {}, 0.0
for a in ARMS:
    for c in COH:
        arr = []
        for s in SEEDS:
            z = np.load(f"{D}/pred_{a}_{s}_{c}.npz")
            if c not in idx: idx[c], y[c] = z["index"], z["label"]
            assert np.array_equal(z["index"], idx[c]) and np.array_equal(z["label"], y[c]), (a, s, c)
            arr.append(softmax1(z["logit"]))
            if a == "control":
                o = np.load(f"{LR}/pred_convnext_tiny__pretrained__lr_0_0001_{s}_{c}.npz")
                assert np.array_equal(o["index"], z["index"]) and np.array_equal(o["label"], z["label"])
                maxdiff = max(maxdiff, float(np.abs(o["logit"].astype(float) - z["logit"].astype(float)).max()))
        prob[a][c] = np.stack(arr)
print(f"alignment OK; control vs saved baseline: max |logit difference| over 15 runs = {maxdiff:.2e}")

cell = pd.DataFrame([dict(metrics(prob[a][c][i], y[c]), arm=a, seed=s, cohort=c)
                     for a in ARMS for i, s in enumerate(SEEDS) for c in COH])
R = pd.read_csv(f"{D}/results.csv")
chk = R.merge(cell, left_on=["arm", "seed", "held_out"], right_on=["arm", "seed", "cohort"])
print("results.csv AUROC matches recomputed:", np.allclose(chk.auroc_x, chk.auroc_y, atol=1e-6), len(chk))
MET = ["auroc", "acc", "sens", "spec", "ece", "sens_at_spec80", "spec_at_sens90"]
single = cell.groupby("arm")[MET].mean().loc[ARMS]
single["auroc_seed_sd"] = cell.groupby(["arm", "seed"]).auroc.mean().groupby("arm").std(ddof=1)
coh = cell.pivot_table(index="arm", columns="cohort", values="auroc").loc[ARMS, COH]
ens = pd.DataFrame([dict(metrics(prob[a][c].mean(0), y[c]), arm=a, cohort=c) for a in ARMS for c in COH])
ens_coh = ens.pivot_table(index="arm", columns="cohort", values="auroc").loc[ARMS, COH]
ens_mean = ens.groupby("arm")[MET].mean().loc[ARMS]
print("\n=== single models (mean of 15 runs) ===")
print(pd.concat([coh, single], axis=1).round(4).to_string())
print("\n=== 5-seed ensembles ===")
print(pd.concat([ens_coh, ens_mean], axis=1).round(4).to_string())

# ---- two-level bootstrap, identical to final_statistics.py ----------------
rng = np.random.default_rng(BOOT_SEED)
pos = {c: np.where(y[c] == 1)[0] for c in COH}; neg = {c: np.where(y[c] == 0)[0] for c in COH}
sets = [(a, i) for a in ARMS for i in range(5)] + [(a, "ens") for a in ARMS]
mat = {c: np.stack([prob[a][c].mean(0) if i == "ens" else prob[a][c][i] for a, i in sets]) for c in COH}
auc_b = np.empty((N_BOOT, len(sets), len(COH)))
for b in range(N_BOOT):
    for ci, c in enumerate(COH):
        ip = rng.choice(pos[c], len(pos[c])); ineg = rng.choice(neg[c], len(neg[c]))
        r = rankdata(np.concatenate([mat[c][:, ip], mat[c][:, ineg]], axis=1), axis=1)
        n1, n0 = len(ip), len(ineg)
        auc_b[b, :, ci] = (r[:, :n1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
sdraw = rng.integers(0, 5, size=(N_BOOT, len(ARMS), 5))
def single_boot(a, cohorts=(0, 1, 2)):
    j = ARMS.index(a)
    x = np.stack([auc_b[np.arange(N_BOOT), j * 5 + sdraw[:, j, m], :] for m in range(5)], 1)  # B x 5 x 3
    return x[:, :, list(cohorts)].mean(axis=(1, 2))
def ens_boot(a, cohorts=(0, 1, 2)):
    return auc_b[:, 5 * len(ARMS) + ARMS.index(a), :][:, list(cohorts)].mean(1)
def ci_p(d):
    lo, hi = np.percentile(d, [2.5, 97.5]); return lo, hi, max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / N_BOOT)
def paired(a, b, met, tab):
    A = tab[tab.arm == a].set_index(["seed", "cohort"])[met]; Bv = tab[tab.arm == b].set_index(["seed", "cohort"])[met].loc[A.index]
    d = (A - Bv).values; return d.mean(), stats.ttest_rel(A.values, Bv.values).pvalue, int((d > 0).sum())

COMPS = [("pa_input", "control", "P1 (primary)"), ("pa_input_acq", "control", "P2 (secondary)"),
         ("pa_input_acq", "pa_input", "E1 (exploratory)")]
rows = []
for a, b_, tag in COMPS:
    d_obs = single.loc[a, "auroc"] - single.loc[b_, "auroc"]
    lo, hi, p = ci_p(single_boot(a) - single_boot(b_))
    _, tp, wins = paired(a, b_, "auroc", cell)
    e_obs = ens_mean.loc[a, "auroc"] - ens_mean.loc[b_, "auroc"]
    elo, ehi, ep = ci_p(ens_boot(a) - ens_boot(b_))
    row = dict(id=tag, comp=f"{a} - {b_}", d=d_obs, lo=lo, hi=hi, p=p, t_p=tp, wins15=wins, ens_d=e_obs, ens_lo=elo, ens_hi=ehi, ens_p=ep)
    for k, c in enumerate(COH):
        dc = coh.loc[a, c] - coh.loc[b_, c]; l2, h2, p2 = ci_p(single_boot(a, (k,)) - single_boot(b_, (k,)))
        row[c] = f"{dc:+.4f} [{l2:+.4f},{h2:+.4f}] p={p2:.3f}"
    for met in ["ece", "acc", "sens", "spec", "sens_at_spec80", "spec_at_sens90"]:
        dm, pm, _ = paired(a, b_, met, cell); row[f"{met}_d"] = dm; row[f"{met}_p"] = pm
    rows.append(row)
T = pd.DataFrame(rows)
fam = T.index[:2]; order = T.loc[fam, "p"].sort_values().index; run, holm = 0.0, {}
for r_, i in enumerate(order):
    run = max(run, min(1.0, (len(fam) - r_) * T.loc[i, "p"])); holm[i] = run
T["holm_p"] = pd.Series(holm)
print("\n=== AUROC differences, mean of 3 cohorts: single models [two-level bootstrap] | ensembles [image bootstrap] ===")
for _, r in T.iterrows():
    hp = f" Holm p={r.holm_p:.3f}" if pd.notna(r.holm_p) else ""
    print(f"  {r.id:17s} {r.comp:26s} {r.d:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}] p={r.p:.3f}{hp} | seed-cell t p={r.t_p:.3f}, wins {r.wins15}/15"
          f" | ensemble {r.ens_d:+.4f} [{r.ens_lo:+.4f}, {r.ens_hi:+.4f}] p={r.ens_p:.3f}")
print("\nper cohort (single models, two-level bootstrap, not corrected):")
print(T[["id"] + COH].to_string(index=False))
print("\nother metrics (difference, paired t over 15 seed-cohort cells):")
print(T[["id"] + [f"{m}_{s}" for m in ["ece", "acc", "sens", "spec", "sens_at_spec80", "spec_at_sens90"] for s in ("d", "p")]].round(4).to_string(index=False))

# ---- exploratory: did the models use lesion orientation? --------------------
bx = pd.read_csv(f"{D}/lesion_boxes.csv").set_index("index")
print("\nexploratory: Spearman rho between the 5-seed mean malignancy probability and lesion height/width")
for c in COH:
    hw = bx.loc[idx[c], "lesion_h_over_w"].to_numpy(); ok = bx.loc[idx[c], "has_lesion"].astype(bool).to_numpy()
    out = {a: spearmanr(prob[a][c].mean(0)[ok], hw[ok])[0] for a in ARMS}
    within = {a: np.mean([spearmanr(prob[a][c].mean(0)[ok & (y[c] == k)], hw[ok & (y[c] == k)])[0] for k in (0, 1)]) for a in ARMS}
    print(f"  {c:8s} all images: " + "  ".join(f"{a} {out[a]:+.3f}" for a in ARMS)
          + " | within class (mean of benign, malignant): " + "  ".join(f"{a} {within[a]:+.3f}" for a in ARMS))
