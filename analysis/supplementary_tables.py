"""Builds every Supplementary table (LaTeX) from the data files. Usage: python analysis/supplementary_tables.py  [out_dir]"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import paths

import sys, json, itertools, numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
from sklearn.metrics import roc_auc_score
from final_common import load_all, COH, SEEDS
out = sys.argv[1] if len(sys.argv) > 1 else str(paths.OUT / 'supplementary'); import os; os.makedirs(out, exist_ok=True)
V2 = str(paths.V2); LR = str(paths.PF); FS = str(paths.PRELIM)
P = json.load(open(paths.PILOT))
LBL = {'BUSBRA': 'BUS-BRA', 'BUSI_WHU': 'BUSI-WHU', 'BUSI': 'BUSI'}
BB = {'convnext_tiny': 'ConvNeXt-T', 'efficientnet_b0': 'EffNet-B0', 'efficientnet_b1': 'EffNet-B1', 'resnet18': 'ResNet-18',
      'resnet34': 'ResNet-34', 'resnet50': 'ResNet-50', 'densenet121': 'DenseNet-121', 'mobilenetv3_large_100': 'MobileNetV3-L'}
f3 = lambda v: f"{v:.3f}"
def sg(v): return "0.000" if abs(v) < 5e-4 else (f"+{v:.3f}" if v > 0 else f"$-${abs(v):.3f}")
def wr(name, lines): open(f"{out}/{name}", "w").write("\n".join(lines) + "\n")

# ---------------------------------------------------------------- S1 preliminary study
ind = pd.read_csv(f"{FS}/table_in_distribution.csv").set_index('model')
lo = pd.read_csv(f"{FS}/table_lodo.csv").groupby('model').accuracy.mean()
order = ['Proposed (multi-objective NAS)', 'Ablation (accuracy-only NAS)', 'ResNet-18 (scratch)', 'EfficientNet-B0 (scratch)',
         'ResNet-18 (pretrained)', 'EfficientNet-B0 (pretrained)']
names = ['Searched from scratch (multi-objective)', 'Searched from scratch (accuracy-only)', 'ResNet-18 (from scratch)',
         'EfficientNet-B0 (from scratch)', 'ResNet-18 (pretrained)', 'EfficientNet-B0 (pretrained)']
st2 = json.load(open(f"{FS}/stage2_selection.json")); st1 = json.load(open(f"{FS}/stage1_screening.json"))
rho, p = spearmanr([c['proxy_score'] for c in st2], [c['fold_summary']['accuracy_mean'] for c in st2])
rho_par, p_par = spearmanr([c['combined_rank_score'] for c in st1], [c['params'] for c in st1])
L = [r"\begin{table}[htbp]\centering", r"\caption{Preliminary study (single seed): architectures searched and trained from scratch, screened by training-free proxies, against hand-designed baselines. Internal: pooled patient-aware five-fold cross-validation accuracy; external: mean leave-one-dataset-out accuracy over the three held-out cohorts. Differences below about 0.02 are within run-to-run variation and are not interpreted.}\label{tab:s_prelim}",
     r"\small\begin{tabular}{lcc}\toprule Model & Internal accuracy & External accuracy \\ \midrule"]
for o, n in zip(order, names):
    L.append(f"{n} & {ind.loc[o, 'accuracy_mean']:.3f} & {lo[o]:.3f} \\\\")
L += [r"\bottomrule\end{tabular}\end{table}"]
wr("s1_prelim.tex", L)
prelim_stats = dict(rho=rho, p=p, n=len(st2), rho_par=rho_par, p_par=p_par, n_par=len(st1))
print("S1:", {n: (round(ind.loc[o, 'accuracy_mean'], 3), round(lo[o], 3)) for o, n in zip(order, names)}, prelim_stats)

# ---------------------------------------------------------------- S2 Stage-B finalists + pilot
B = {c: json.load(open(f"{V2}/perfold_search/stageB_{c}.json")) for c in COH}
L = [r"\begin{longtable}{lllcccccccc}", r"\caption{Finalists of each leakage-free search (Stage B, patient-aware three-fold cross-validation inside the training partition), in order of the multi-objective score; the first row of each block was selected. Configuration: backbone / feature scales / adapter / frozen fraction / head / dropout / backbone learning-rate multiplier. Param.: trainable parameters (millions). External and cross-cohort AUROC: one run per finalist (Methods).}\label{tab:s_stageb}\\",
     r"\toprule Held out & Configuration & Param. & Acc. & AUROC & Sens. & ECE & Score & \begin{tabular}[c]{@{}c@{}}External\\AUROC\end{tabular} & \begin{tabular}[c]{@{}c@{}}Cross-cohort\\AUROC\end{tabular} \\ \midrule\endhead"]
L[0] = r"\begin{longtable}{llcccccccc}"
for c in COH:
    for j, r in enumerate(B[c]):
        g = r['cfg']; fs = r['fold_summary']
        cfgs = f"{BB[g['backbone']]} / {g['n_scales']} / {g['adapter'].replace('_', '+')} / {g['freeze_frac']} / {g['head_hidden']} / {g['dropout']} / {g['backbone_lr_mult']}"
        L.append(f"{LBL[c] if j == 0 else ''} & {cfgs} & {r['params']/1e6:.1f} & {fs['accuracy_mean']:.3f} & {fs['auroc_mean']:.3f} & {fs['sensitivity_malignant_mean']:.3f} & {fs['ece_mean']:.3f} & {r['mo_normalized']:.3f} & {P[c]['ext'][j]:.3f} & {np.mean(P[c]['xc'][j]):.3f} \\\\")
    L.append(r"\addlinespace")
L += [r"\bottomrule\end{longtable}"]
wr("s2_stageb.tex", L)

# ---------------------------------------------------------------- S3 internal vs external
d = pd.read_csv(f"{V2}/perfold_search/table_per_cohort_robustness_perfold.csv")
lodo = pd.read_csv(f"{V2}/perfold_search/table_lodo_perfold_multiseed.csv").rename(columns={'held_out_dataset': 'cohort'})
m = d.merge(lodo[['model', 'seed', 'cohort', 'auroc']], on=['model', 'seed', 'cohort'])
m['internal_auroc'] = m.auroc + m.auroc_drop
NM = {'Proposed (per-fold search)': 'Searched (multi-objective)', 'Ablation (per-fold acc-only)': 'Searched (accuracy-only)',
      'ResNet-18 (pretrained)': 'ResNet-18', 'EfficientNet-B0 (pretrained)': 'EfficientNet-B0'}
L = [r"\begin{table}[htbp]\centering", r"\caption{Internal versus external AUROC (mean of five seeds). Internal: out-of-fold predictions of pooled patient-aware five-fold cross-validation restricted to the cohort; for the searched rows, those of the configuration selected for that fold. External: leave-one-dataset-out. The baselines in this table are the runs of the original submission, for which internal out-of-fold predictions exist. Bottom: paired differences, searched (multi-objective) minus ResNet-18, over the 15 cohort--seed cells (paired $t$-test).}\label{tab:s_degradation}",
     r"\small\resizebox{\textwidth}{!}{\begin{tabular}{lccccccccc}\toprule", r" & \multicolumn{3}{c}{Internal AUROC} & \multicolumn{3}{c}{External AUROC} & \multicolumn{3}{c}{Drop (internal $-$ external)} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
     r"Model & " + " & ".join([LBL[c] for c in COH] * 3) + r" \\ \midrule"]
for k, n in NM.items():
    s_ = m[m.model == k].groupby('cohort')
    L.append(n + " & " + " & ".join(f3(s_.internal_auroc.mean()[c]) for c in COH) + " & " + " & ".join(f3(s_.auroc.mean()[c]) for c in COH)
             + " & " + " & ".join(f3(s_.auroc_drop.mean()[c]) for c in COH) + r" \\")
A = m[m.model == 'Proposed (per-fold search)'].set_index(['seed', 'cohort']); R = m[m.model == 'ResNet-18 (pretrained)'].set_index(['seed', 'cohort']).loc[A.index]
from scipy import stats
diffs = {}
for col in ['internal_auroc', 'auroc', 'auroc_drop']:
    dd = (A[col] - R[col]).values; diffs[col] = (dd.mean(), stats.ttest_rel(A[col], R[col]).pvalue)
L += [r"\midrule", r"\multicolumn{10}{l}{Searched minus ResNet-18 (mean over cohorts): internal " + sg(diffs['internal_auroc'][0]) + f" ($p={diffs['internal_auroc'][1]:.3f}$); external " + sg(diffs['auroc'][0]) + f" ($p={diffs['auroc'][1]:.2f}$); drop " + sg(diffs['auroc_drop'][0]) + f" ($p={diffs['auroc_drop'][1]:.2f}$)" + r"} \\",
      r"\bottomrule\end{tabular}}\end{table}"]
wr("s3_degradation.tex", L); print("S3 diffs:", diffs)

# ---------------------------------------------------------------- S4 selection-criterion sensitivity
raw = {c: np.array([[x['fold_summary']['accuracy_mean'], x['fold_summary']['sensitivity_malignant_mean'], x['fold_summary']['ece_mean'], x['params']] for x in B[c]]) for c in COH}
ext = {c: np.array(P[c]['ext']) for c in COH}; HIGH = np.array([True, True, False, False]); W0 = np.array([1.0, .6, .4, .15])
def normalise(X, how):
    o = np.empty_like(X, dtype=float)
    for j in range(4):
        v = X[:, j].astype(float)
        if how == 'min-max': n = (v - v.min()) / (v.max() - v.min())
        elif how == 'z-score': n = (v - v.mean()) / v.std()
        else: n = (rankdata(v) - 1) / (len(v) - 1)
        o[:, j] = n if HIGH[j] else (n.max() + n.min() - n if how != 'rank' else 1 - n)
    return o
def pick(c, w, how, keep=None):
    idx = np.arange(6) if keep is None else np.array(keep); return idx[int(np.argmax(normalise(raw[c][idx], how) @ w))]
rows = []
for how in ['min-max', 'z-score', 'rank']:
    sel = [pick(c, W0, how) for c in COH]
    rows.append((f"Published weights, {how} normalisation", sum(s_ != 0 for s_ in sel), np.mean([ext[c][s_] for c, s_ in zip(COH, sel)])))
nm = ['accuracy', 'sensitivity', 'calibration', 'cost']
for j, f_ in itertools.product(range(4), [0.5, 1.5, 0.0]):
    w = W0.copy(); w[j] *= f_; sel = [pick(c, w, 'min-max') for c in COH]
    lab = {0.5: 'halved', 1.5: 'increased by half', 0.0: 'removed'}[f_]
    rows.append((f"{nm[j].capitalize()} weight {lab}", sum(s_ != 0 for s_ in sel), np.mean([ext[c][s_] for c, s_ in zip(COH, sel)])))
rng = np.random.default_rng(0); Wd = rng.dirichlet(np.ones(4), 20000)
drows = []
for how in ['min-max', 'z-score', 'rank']:
    sels = np.array([[pick(c, w, how) for c in COH] for w in Wd]); mm = np.array([np.mean([ext[c][s_] for c, s_ in zip(COH, r_)]) for r_ in sels])
    drows.append((how, [len(np.unique(sels[:, k])) for k in range(3)], (sels == 0).all(1).mean(), mm.min(), np.median(mm), mm.max()))
loo = {c: [k for k in range(1, 6) if pick(c, W0, 'min-max', keep=[i for i in range(6) if i != k]) != 0] for c in COH}
L = [r"\begin{table}[htbp]\centering", r"\caption{Sensitivity of the multi-objective selection. Top: folds (of three) in which the selected finalist changes, and the mean external AUROC of the finalists then selected (one run each; published choice 0.844, random finalist 0.835, best finalist 0.853, plain ConvNeXt-Tiny 0.855). Middle: 20,000 weight vectors drawn uniformly over all weightings. Bottom: removing one non-selected finalist from the pool before normalising.}\label{tab:s_mo}",
     r"\small\begin{tabular}{lcc}\toprule Variant & Folds changed & Mean external AUROC \\ \midrule"]
for n_, ch, e_ in rows: L.append(f"{n_} & {ch} & {e_:.3f} \\\\")
L += [r"\midrule", r"Random weights (normalisation) & \begin{tabular}[c]{@{}c@{}}Finalists selectable\\per fold\end{tabular} & \begin{tabular}[c]{@{}c@{}}Published choice kept; mean external\\AUROC min / median / max\end{tabular} \\ \midrule"]
for how, dist, share, mn, md, mx in drows: L.append(f"{how} & {dist[0]} / {dist[1]} / {dist[2]} & {share:.0%} kept; {mn:.3f} / {md:.3f} / {mx:.3f} \\\\".replace('%', r'\%'))
L += [r"\midrule", r"Leave one finalist out (min--max) & \multicolumn{2}{l}{" + "; ".join(f"{LBL[c]}: {len(v)} of 5 pools change" for c, v in loo.items()) + r"} \\",
      r"\bottomrule\end{tabular}\end{table}"]
wr("s4_mo.tex", L)

# ---------------------------------------------------------------- S6 duplicates
dup = json.load(open(f"{FS}/duplicate_audit.json")); cl = pd.read_csv(f"{FS}/table_duplicate_clusters.csv")
eff = {}
for slug, n_ in [('resnet_18__pretrained', 'ResNet-18'), ('proposed__adapter_search', 'Searched (original selection)')]:
    a_, b_, c_, d_ = [], [], [], []
    for s in SEEDS:
        z = np.load(f"{V2}/oof_{slug}_{s}.npz"); o = np.argsort(z['index']); lg = z['logit'][o]; y = z['label'][o]
        p_ = np.exp(lg[:, 1]) / np.exp(lg).sum(1); keep = np.ones(len(y), bool)
        for _, g in cl.groupby('cluster'): keep[g['index'].values[1:]] = False
        a_.append(((p_ >= .5) == y).mean()); b_.append(((p_[keep] >= .5) == y[keep]).mean()); c_.append(roc_auc_score(y, p_)); d_.append(roc_auc_score(y[keep], p_[keep]))
    eff[n_] = (np.mean(a_), np.mean(b_), np.mean(c_), np.mean(d_), int((~keep).sum()))
L = [r"\begin{table}[htbp]\centering", r"\caption{Near-duplicate audit over all 5,946,076 image pairs (32$\times$32 standardised crops, normalised cross-correlation). Top: pairs above each threshold. Bottom: pooled internal (five-fold) metrics before and after removing all but one member of each cluster at 0.95 (mean of five seeds).}\label{tab:s_dup}",
     r"\small\begin{tabular}{lcc}\toprule Threshold & Pairs & Cross-cohort pairs \\ \midrule"]
for t_, v in dup['summary'].items(): L.append(f"{float(t_):.2f} & {v['pairs']} & {v['cross_cohort']} \\\\")
L += [r"\midrule", r"\multicolumn{3}{l}{Clusters at 0.95: " + f"{dup['n_clusters']} clusters, {dup['n_images']} images, all in BUSI" + r"} \\", r"\midrule",
      r"Model & Accuracy (all $\rightarrow$ deduplicated) & AUROC (all $\rightarrow$ deduplicated) \\ \midrule"]
for n_, (a1, a2, c1, c2, nrem) in eff.items(): L.append(f"{n_} & {a1:.4f} $\\rightarrow$ {a2:.4f} & {c1:.4f} $\\rightarrow$ {c2:.4f} \\\\")
L += [r"\bottomrule\end{tabular}\end{table}"]
wr("s6_dup.tex", L); print("S6:", eff)

# ---------------------------------------------------------------- S7 cohort properties
F = pd.read_csv(paths.FINGERPRINT); props = [c for c in F.columns if c not in ('cohort', 'label')]
med = F.groupby('cohort')[props].median().loc[COH]
au = pd.DataFrame({c: {p_: roc_auc_score(F[F.cohort == c].label, F[F.cohort == c][p_]) for p_ in props} for c in COH})
PN = {'mean': 'Grey-level mean', 'std': 'Contrast (grey-level SD)', 'skew': 'Skewness', 'dark_frac': 'Dark fraction (<15)', 'bright_frac': 'Bright fraction (>240)',
      'entropy': 'Histogram entropy', 'sharpness_lapvar': 'Sharpness (Laplacian variance)', 'gradient_mean': 'Mean gradient magnitude',
      'speckle_localstd': 'Local SD (7$\\times$7)', 'local_snr': 'Local signal-to-noise', 'speckle_grain': 'Speckle grain (pixels)',
      'hf_energy': 'High-frequency energy', 'spectral_slope': 'Spectral slope'}
L = [r"\begin{table}[htbp]\centering", r"\caption{Image properties of the lesion crops. Left: median per cohort. Right: AUROC of each property for malignancy within each cohort (0.5 = no association). From these 13 properties, five-fold cross-validated gradient boosting identified the source cohort with balanced accuracy 0.793 (logistic regression 0.627; chance 0.333); the most informative properties were sharpness, dark fraction and contrast.}\label{tab:s_props}",
     r"\small\resizebox{\textwidth}{!}{\begin{tabular}{lcccccc}\toprule & \multicolumn{3}{c}{Median} & \multicolumn{3}{c}{AUROC for malignancy} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7}",
     r"Property & " + " & ".join(LBL[c] for c in COH) + " & " + " & ".join(LBL[c] for c in COH) + r" \\ \midrule"]
for p_ in props:
    def fm(v): return f"{v:,.0f}" if abs(v) >= 100 else (f"{v:.3f}" if abs(v) < 1 else f"{v:.2f}")
    L.append(PN[p_].replace('<', '$<$').replace('>', '$>$') + " & " + " & ".join(fm(med.loc[c, p_]) for c in COH) + " & " + " & ".join(f"{au.loc[p_, c]:.2f}" for c in COH) + r" \\")
L += [r"\bottomrule\end{tabular}}\end{table}"]
wr("s7_props.tex", L)

# ---------------------------------------------------------------- S11 learning rate
prob, y, _ = load_all(V2, LR)
L = [r"\begin{table}[htbp]\centering", r"\caption{Learning rate. Top: pilot of plain ConvNeXt-Tiny at the search's default rate ($3{\times}10^{-4}$), external AUROC per run; three of nine runs collapsed to predicting every image benign (sensitivity 0, specificity 1). Bottom: mean external AUROC (five seeds) of each fixed backbone at both rates (ConvNeXt-Tiny at $10^{-4}$ only).}\label{tab:s_lr}",
     r"\small\begin{tabular}{lccc}\toprule Held-out cohort & Seed 42 & Seed 1337 & Seed 2024 \\ \midrule"]
for c in COH:
    v = P[c]['convnext_plain_lr3e-4']
    cells = [f"{v[s]:.3f}" + ("$^{*}$" if (c, s) in {('BUSI_WHU', '2024'), ('BUSI', '42'), ('BUSI', '2024')} else "") for s in ['42', '1337', '2024']]
    L.append(f"{LBL[c]} & " + " & ".join(cells) + r" \\")
L += [r"\midrule Backbone & $3{\times}10^{-4}$ & $10^{-4}$ & Difference [95\% CI] \\ \midrule"]
mean = lambda k: np.mean([roc_auc_score(y[c], prob[k][c][s]) for c in COH for s in range(5)])
L.append(f"ResNet-18 & {mean('R3'):.3f} & {mean('R1'):.3f} & $-$0.004 [$-$0.014, +0.007] \\\\")
L.append(f"EfficientNet-B0 & {mean('E3'):.3f} & {mean('E1'):.3f} & 0.000 [$-$0.009, +0.009] \\\\")
L.append(f"ConvNeXt-Tiny & collapsed in 3/9 & {mean('C'):.3f} & --- \\\\")
L += [r"\bottomrule\multicolumn{4}{l}{\footnotesize $^{*}$Collapsed run (constant benign prediction).}\end{tabular}\end{table}"]
wr("s11_lr.tex", L)

# ---------------------------------------------------------------- S12 mixtures
def ens_auc(members): return np.mean([roc_auc_score(y[c], np.mean([prob[k][c][i] for k, i in members], 0)) for c in COH])
rowsm = [("ConvNeXt-Tiny $\\times$5", [ens_auc([('C', i) for i in range(5)])])]
for X, nmx in [('P', 'searched (multi-objective)'), ('A', 'searched (accuracy-only)'), ('R3', 'ResNet-18'), ('E3', 'EfficientNet-B0')]:
    for kc in [4, 3]:
        v = [ens_auc([('C', i) for i in cs] + [(X, j) for j in xs]) for cs in itertools.combinations(range(5), kc) for xs in itertools.combinations(range(5), 5 - kc)]
        rowsm.append((f"ConvNeXt-Tiny $\\times${kc} + {nmx} $\\times${5-kc}", v))
L = [r"\begin{table}[htbp]\centering", r"\caption{Five-member ensembles mixing ConvNeXt-Tiny seeds with other models: mean external AUROC over the three held-out cohorts, averaged over all ways of choosing the seeds (range in brackets).}\label{tab:s_mix}",
     r"\small\begin{tabular}{lc}\toprule Ensemble & External AUROC \\ \midrule"]
for n_, v in rowsm: L.append(f"{n_} & {np.mean(v):.3f}" + (f" [{min(v):.3f}, {max(v):.3f}]" if len(v) > 1 else "") + r" \\")
L += [r"\bottomrule\end{tabular}\end{table}"]
wr("s12_mix.tex", L)
json.dump(prelim_stats, open(f"{out}/prelim_stats.json", "w"))
print("done")
