# =============================================================================
#  FINAL STATISTICS for the revised manuscript
#
#  Recomputes every number in the revised results tables from the saved
#  per-image leave-one-dataset-out (LODO) predictions:
#    - single models (5 seeds x 3 held-out cohorts) and 5-seed ensembles
#    - two-level bootstrap (seeds resampled per model, test images resampled
#      jointly, stratified by class, cohorts fixed), Holm-adjusted over the
#      three primary hypotheses  (Reviewer 2: dependency-aware statistics)
#    - seed-level paired t-tests (the original protocol), for continuity
#    - leave-one-seed-out 4-model ensembles, paired
#    - threshold-free operating points: sensitivity at 80% specificity and
#      specificity at 90% sensitivity
#  Writes CSV files and two LaTeX tables. CPU only, about 1 minute.
#
#  Run from the repository: python analysis/main_statistics.py
#  (or: python analysis/main_statistics.py <perfold_search dir> [out_dir])
# =============================================================================
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import paths
import os, sys, time
import numpy as np, pandas as pd
from scipy import stats
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score


PRED_DIR = str(paths.PF)                                       # repository copy of perfold_search
OUT_DIR  = str(paths.OUT / "main_statistics")
if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]):          # command line
    PRED_DIR = sys.argv[1]
    OUT_DIR  = sys.argv[2] if len(sys.argv) > 2 else os.path.join(PRED_DIR, "final_statistics")
os.makedirs(OUT_DIR, exist_ok=True)

SEEDS   = [42, 1337, 2024, 7, 2718]
COHORTS = ["BUSBRA", "BUSI_WHU", "BUSI"]
LABEL   = {"BUSBRA": "BUS-BRA", "BUSI_WHU": "BUSI-WHU", "BUSI": "BUSI"}
N_BOOT, BOOT_SEED = 2000, 20261220

#            key : (file slug, display name, learning rate shown in tables)
MODELS = {"C":  ("convnext_tiny__pretrained__lr_0_0001",   "ConvNeXt-Tiny (plain)",       r"$1{\times}10^{-4}$"),
          "P":  ("proposed__per_fold_search",              "Searched (multi-objective)",  "searched"),
          "A":  ("ablation__per_fold_acc_only",            "Searched (accuracy-only)",    "searched"),
          "R3": ("resnet_18__pretrained",                  "ResNet-18",                   r"$3{\times}10^{-4}$"),
          "R1": ("resnet_18__pretrained__lr_0_0001",       "ResNet-18",                   r"$1{\times}10^{-4}$"),
          "E3": ("efficientnet_b0__pretrained",            "EfficientNet-B0",             r"$3{\times}10^{-4}$"),
          "E1": ("efficientnet_b0__pretrained__lr_0_0001", "EfficientNet-B0",             r"$1{\times}10^{-4}$")}
KEYS = list(MODELS)
COMPS = [("P", "R3", "H1", "Searched (MO) $-$ ResNet-18"),
         ("C", "P",  "H2", "ConvNeXt-Tiny $-$ Searched (MO)"),
         ("C", "R3", "H3", "ConvNeXt-Tiny $-$ ResNet-18"),
         ("C", "R1", "S1", "ConvNeXt-Tiny $-$ ResNet-18 (both $10^{-4}$)"),
         ("C", "A",  "S2", "ConvNeXt-Tiny $-$ Searched (accuracy-only)"),
         ("C", "E3", "S3", "ConvNeXt-Tiny $-$ EfficientNet-B0"),
         ("R1", "R3", "S4", r"ResNet-18: $10^{-4}$ $-$ $3{\times}10^{-4}$"),
         ("E1", "E3", "S5", r"EfficientNet-B0: $10^{-4}$ $-$ $3{\times}10^{-4}$")]

# ----------------------------------------------------------------- metrics --
def softmax1(lg):
    lg = lg.astype(np.float64); e = np.exp(lg - lg.max(1, keepdims=True))
    return (e / e.sum(1, keepdims=True))[:, 1]

def ece(p1, y, n_bins=15):                 # identical to the training notebook
    conf = np.maximum(p1, 1 - p1); acc = ((p1 >= 0.5).astype(int) == y).astype(float)
    b = np.linspace(0, 1, n_bins + 1); e = 0.0
    for i in range(n_bins):
        m = (conf > b[i]) & (conf <= b[i + 1])
        if m.any(): e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return e

def metrics(p1, y):
    pr = (p1 >= 0.5).astype(int)
    t80 = np.quantile(p1[y == 0], 0.80); t90 = np.quantile(p1[y == 1], 0.10)
    return dict(auroc=roc_auc_score(y, p1), acc=(pr == y).mean(),
                sens=(pr[y == 1] == 1).mean(), spec=(pr[y == 0] == 0).mean(), ece=ece(p1, y),
                sens_at_spec80=(p1[y == 1] > t80).mean(), spec_at_sens90=(p1[y == 0] < t90).mean())

# -------------------------------------------------------------------- load --
prob, y, idx = {}, {}, {}
for k, (slug, _, _) in MODELS.items():
    prob[k] = {}
    for c in COHORTS:
        arr = []
        for s in SEEDS:
            z = np.load(os.path.join(PRED_DIR, f"pred_{slug}_{s}_{c}.npz"))
            if c not in idx: idx[c], y[c] = z["index"], z["label"]
            assert np.array_equal(z["index"], idx[c]) and np.array_equal(z["label"], y[c]), (k, s, c)
            arr.append(softmax1(z["logit"]))
        prob[k][c] = np.stack(arr)
print(f"loaded {len(KEYS)} models x {len(SEEDS)} seeds x {len(COHORTS)} cohorts; "
      f"image order identical in every file")
MET = ["auroc", "acc", "sens", "spec", "ece", "sens_at_spec80", "spec_at_sens90"]

# ------------------------------------------------- single models, ensembles --
cell = pd.DataFrame([dict(metrics(prob[k][c][i], y[c]), model=k, seed=s, cohort=c)
                     for k in KEYS for i, s in enumerate(SEEDS) for c in COHORTS])
single = cell.groupby("model")[MET].mean().loc[KEYS]
single["auroc_seed_sd"] = cell.groupby(["model", "seed"]).auroc.mean().groupby("model").std(ddof=1)
single_coh = cell.pivot_table(index="model", columns="cohort", values="auroc").loc[KEYS, COHORTS]
ens = pd.DataFrame([dict(metrics(prob[k][c].mean(0), y[c]), model=k, cohort=c) for k in KEYS for c in COHORTS])
ens_mean = ens.groupby("model")[MET].mean().loc[KEYS]
ens_coh = ens.pivot_table(index="model", columns="cohort", values="auroc").loc[KEYS, COHORTS]
loo = pd.DataFrame([dict(metrics(prob[k][c][[i for i in range(5) if i != j]].mean(0), y[c]),
                         model=k, seed=SEEDS[j], cohort=c)
                    for k in KEYS for j in range(5) for c in COHORTS])

def paired(a, b, met, tab):
    A = tab[tab.model == a].set_index(["seed", "cohort"])[met]
    Bv = tab[tab.model == b].set_index(["seed", "cohort"])[met].loc[A.index]
    d = (A - Bv).values
    return d.mean(), stats.ttest_rel(A.values, Bv.values).pvalue, int((d > 0).sum())

# ------------------------------------------------------ two-level bootstrap --
rng = np.random.default_rng(BOOT_SEED); t0 = time.time()
pos = {c: np.where(y[c] == 1)[0] for c in COHORTS}; neg = {c: np.where(y[c] == 0)[0] for c in COHORTS}
sets = [(k, i) for k in KEYS for i in range(5)] + [(k, "ens") for k in KEYS]
mat = {c: np.stack([prob[k][c].mean(0) if i == "ens" else prob[k][c][i] for k, i in sets]) for c in COHORTS}
auc_b = np.empty((N_BOOT, len(sets), len(COHORTS)))
for b in range(N_BOOT):
    for ci, c in enumerate(COHORTS):
        ip = rng.choice(pos[c], len(pos[c])); ineg = rng.choice(neg[c], len(neg[c]))
        r = rankdata(np.concatenate([mat[c][:, ip], mat[c][:, ineg]], axis=1), axis=1)
        n1, n0 = len(ip), len(ineg)
        auc_b[b, :, ci] = (r[:, :n1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
sdraw = rng.integers(0, 5, size=(N_BOOT, len(KEYS), 5))
def single_boot(k):
    j = KEYS.index(k)
    return np.stack([auc_b[np.arange(N_BOOT), j * 5 + sdraw[:, j, m], :] for m in range(5)], 1).mean(axis=(1, 2))
def ens_boot(k):
    return auc_b[:, 5 * len(KEYS) + KEYS.index(k), :].mean(1)
def ci_p(d):
    lo, hi = np.percentile(d, [2.5, 97.5])
    return lo, hi, max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / N_BOOT)
print(f"bootstrap: {N_BOOT} replicates in {time.time() - t0:.0f}s")

rows = []
for a, b_, hid, lab in COMPS:
    d_obs = single.loc[a, "auroc"] - single.loc[b_, "auroc"]
    lo, hi, p = ci_p(single_boot(a) - single_boot(b_))
    _, t_p, wins = paired(a, b_, "auroc", cell)
    e_obs = ens_mean.loc[a, "auroc"] - ens_mean.loc[b_, "auroc"]
    elo, ehi, ep = ci_p(ens_boot(a) - ens_boot(b_))
    _, loo_p, loo_w = paired(a, b_, "auroc", loo)
    row = dict(id=hid, comparison=lab, auroc_diff=d_obs, ci_lo=lo, ci_hi=hi, boot_p=p, ttest_p=t_p, wins_of_15=wins,
               ens_auroc_diff=e_obs, ens_ci_lo=elo, ens_ci_hi=ehi, ens_boot_p=ep, ens_loo_ttest_p=loo_p, ens_loo_wins=loo_w)
    for c in COHORTS:
        row[f"diff_{c}"] = single_coh.loc[a, c] - single_coh.loc[b_, c]
    for met in ["acc", "ece", "sens_at_spec80", "spec_at_sens90"]:
        dm, pm, _ = paired(a, b_, met, cell); row[f"{met}_diff"] = dm; row[f"{met}_ttest_p"] = pm
    rows.append(row)
T = pd.DataFrame(rows)
prim = T.index[T.id.str.startswith("H")]; adj, run = {}, 0.0
for r_, i in enumerate(T.loc[prim, "boot_p"].sort_values().index):
    run = max(run, min(1.0, (len(prim) - r_) * T.loc[i, "boot_p"])); adj[i] = run
T["holm_p"] = pd.Series(adj)

# ------------------------------------------------------------------ report --
pd.set_option("display.width", 220)
LR_TXT = {r"$1{\times}10^{-4}$": "lr 1e-4", r"$3{\times}10^{-4}$": "lr 3e-4", "searched": "searched"}
nm = {k: v[1] + " [" + LR_TXT[v[2]] + "]" for k, v in MODELS.items()}
print("\n=== SINGLE MODELS: external AUROC by held-out cohort, means over 15 runs ===")
print(pd.concat([single_coh, single], axis=1).rename(index=nm).round(4).to_string())
print("\n=== 5-SEED ENSEMBLES ===")
print(pd.concat([ens_coh, ens_mean], axis=1).rename(index=nm).round(4).to_string())
print("\n=== AUROC DIFFERENCES: single model [two-level bootstrap 95% CI] | 5-seed ensemble [image bootstrap CI] ===")
for _, r in T.iterrows():
    hp = f"Holm p={r.holm_p:.3f}" if r.id.startswith("H") else ""
    print(f"  {r.id} {r.comparison.replace('$', ''):46s} {r.auroc_diff:+.4f} [{r.ci_lo:+.4f},{r.ci_hi:+.4f}] "
          f"p={r.boot_p:.4f} {hp:14s} t-test p={r.ttest_p:.4f} | ens {r.ens_auroc_diff:+.4f} "
          f"[{r.ens_ci_lo:+.4f},{r.ens_ci_hi:+.4f}] p={r.ens_boot_p:.4f}")

cell.to_csv(os.path.join(OUT_DIR, "final_cells_single_model.csv"), index=False)
pd.concat([single_coh, single], axis=1).rename(index=nm).to_csv(os.path.join(OUT_DIR, "final_single_model_summary.csv"))
pd.concat([ens_coh, ens_mean], axis=1).rename(index=nm).to_csv(os.path.join(OUT_DIR, "final_ensemble_summary.csv"))
T.to_csv(os.path.join(OUT_DIR, "final_comparisons.csv"), index=False)

# ------------------------------------------------------------ LaTeX tables --
f3 = lambda v: f"{v:.3f}"
sg = lambda v: ("0.000" if abs(v) < 0.0005 else f"+{v:.3f}" if v > 0 else f"$-${abs(v):.3f}")
order = ["C", "P", "A", "R3", "R1", "E3", "E1"]
best = {c: single_coh[c].max() for c in COHORTS}
L = [r"\begin{table}[ht]", r"\centering",
     r"\caption{External performance under leave-one-dataset-out validation (each cohort held out in turn). "
     r"Single models: mean of five seeds; AUROC per held-out cohort and averaged over cohorts (SD across seeds); "
     r"accuracy at threshold 0.5, expected calibration error (ECE) and sensitivity at 80\% specificity, averaged over cohorts. "
     r"Right: ensembles of the five seeds. Searched configurations were selected inside each training partition, "
     r"without access to the held-out cohort (base learning rate $3{\times}10^{-4}$; backbone multiplier chosen by the search). "
     r"Best value per column in bold.}",
     r"\label{tab:lodo_final}", r"\resizebox{\textwidth}{!}{%",
     r"\begin{tabular}{llcccccccccc}", r"\toprule",
     r" & & \multicolumn{4}{c}{External AUROC} & & & & \multicolumn{3}{c}{Five-seed ensemble} \\",
     r"\cmidrule(lr){3-6}\cmidrule(lr){10-12}",
     r"Model & Learning rate & BUS-BRA & BUSI-WHU & BUSI & Mean (SD) & Accuracy & ECE & Sens.@80\% spec. & AUROC & Accuracy & ECE \\",
     r"\midrule"]
cols_max = {"auroc": single.auroc.max(), "acc": single.acc.max(), "sens_at_spec80": single.sens_at_spec80.max()}
cols_min = {"ece": single.ece.min()}
bold = lambda s, cond: (r"\textbf{" + s + "}") if cond else s
for k in order:
    s_ = single.loc[k]; e_ = ens_mean.loc[k]
    cells_ = [bold(f3(single_coh.loc[k, c]), np.isclose(single_coh.loc[k, c], best[c])) for c in COHORTS]
    L.append(f"{MODELS[k][1]} & {MODELS[k][2]} & " + " & ".join(cells_) + " & "
             + bold(f"{f3(s_.auroc)} ({f3(s_.auroc_seed_sd)})", np.isclose(s_.auroc, cols_max['auroc'])) + " & "
             + bold(f3(s_.acc), np.isclose(s_.acc, cols_max['acc'])) + " & "
             + bold(f3(s_.ece), np.isclose(s_.ece, cols_min['ece'])) + " & "
             + bold(f3(s_.sens_at_spec80), np.isclose(s_.sens_at_spec80, cols_max['sens_at_spec80'])) + " & "
             + bold(f3(e_.auroc), np.isclose(e_.auroc, ens_mean.auroc.max())) + " & "
             + bold(f3(e_.acc), np.isclose(e_.acc, ens_mean.acc.max())) + " & "
             + bold(f3(e_.ece), np.isclose(e_.ece, ens_mean.ece.min())) + r" \\")
L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
L += [r"\begin{table}[ht]", r"\centering",
      r"\caption{Differences in external AUROC. Single models: two-level bootstrap over seeds and test images "
      rf"({N_BOOT} replicates, cohorts fixed, class-stratified), with Holm adjustment over the three primary hypotheses (H1--H3). "
      r"Per-cohort columns show where each difference arises. Ensembles: image-level bootstrap.}",
      r"\label{tab:lodo_comparisons}", r"\resizebox{\textwidth}{!}{%",
      r"\begin{tabular}{llccccccc}", r"\toprule",
      r" & & \multicolumn{3}{c}{Single models (mean of five seeds)} & \multicolumn{3}{c}{$\Delta$ by held-out cohort} & Five-seed ensembles \\",
      r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
      r" & Comparison & $\Delta$AUROC & 95\% CI & $p$ & BUS-BRA & BUSI-WHU & BUSI & $\Delta$AUROC [95\% CI] \\",
      r"\midrule"]
for _, r in T.iterrows():
    fmt_p = lambda p: "$<$0.001" if p < 0.001 else f"{p:.3f}"
    p_txt = (fmt_p(r.holm_p) + r"$^\dagger$") if r.id.startswith("H") else fmt_p(r.boot_p)
    L.append(f"{r.id} & {r.comparison} & {sg(r.auroc_diff)} & [{sg(r.ci_lo)}, {sg(r.ci_hi)}] & {p_txt} & "
             + " & ".join(sg(r[f'diff_{c}']) for c in COHORTS)
             + f" & {sg(r.ens_auroc_diff)} [{sg(r.ens_ci_lo)}, {sg(r.ens_ci_hi)}]" + r" \\")
    if r.id == "H3": L.append(r"\midrule")
L += [r"\bottomrule", r"\multicolumn{9}{l}{\footnotesize $^\dagger$Holm-adjusted over H1--H3; other rows unadjusted (sensitivity analyses).}",
      r"\end{tabular}}", r"\end{table}"]
with open(os.path.join(OUT_DIR, "tables_final.tex"), "w") as fh:
    fh.write("\n".join(L) + "\n")
print(f"\n[saved] 4 CSV files + tables_final.tex in {OUT_DIR}")
