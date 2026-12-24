"""New and updated supplementary material for the final revision.
Usage: python analysis/revision_supplement.py  [v2root perfold_search_dir revision_experiments_dir pathology_input_test_dir out_dir]
Run figures_main.py first: the confusion-matrix rows of the two input variants are added to its table."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import paths

import sys, os, json, re, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from scipy.stats import rankdata, spearmanr
from final_common import load_all, COH, SEEDS
v2, lr, rx, pa, out = (sys.argv[1:6] if len(sys.argv) > 5 else
                       [str(paths.V2), str(paths.PF), str(paths.RX), str(paths.PA), str(paths.OUT / 'supplementary')])
os.makedirs(out, exist_ok=True)
LBL = {'BUSBRA': 'BUS-BRA', 'BUSI_WHU': 'BUSI-WHU', 'BUSI': 'BUSI'}
def sm(lg): lg = lg.astype(np.float64); e = np.exp(lg - lg.max(1, keepdims=True)); return (e / e.sum(1, keepdims=True))[:, 1]
def f3(v): return f"{v:.3f}"
def sg(v, d=3):
    s = f"{abs(v):.{d}f}"
    return s if float(s) == 0 else (f"+{s}" if v > 0 else f"$-${s}")

prob, y, idx = load_all(v2, lr)
for arm, key in (("pa_input", "PA"), ("pa_input_acq", "PQ")):
    prob[key] = {}
    for c in COH:
        arr = []
        for s in SEEDS:
            z = np.load(f"{pa}/pred_{arm}_{s}_{c}.npz"); assert np.array_equal(z["index"], idx[c]) and np.array_equal(z["label"], y[c])
            arr.append(sm(z["logit"]))
        prob[key][c] = np.stack(arr)

# ---------------- Fig S1: ROC of all nine models
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#666666', 'xtick.color': '#666666', 'ytick.color': '#666666', 'pdf.fonttype': 42})
M = [('C', 'ConvNeXt-Tiny (plain, 1e-4)', '#257de0', '-'), ('PA', 'ConvNeXt-Tiny, pathology-aware input', '#0b3d91', (0, (4, 2))),
     ('PQ', 'ConvNeXt-Tiny, pathology-aware + scanner aug.', '#0b3d91', (0, (1, 1.2))),
     ('P', 'Searched (multi-objective)', '#f47230', '-'), ('A', 'Searched (accuracy-only)', '#f47230', (0, (4, 2))),
     ('R3', 'ResNet-18 (3e-4)', '#00b894', '-'), ('R1', 'ResNet-18 (1e-4)', '#00b894', (0, (4, 2))),
     ('E3', 'EfficientNet-B0 (3e-4)', '#6a4ce2', '-'), ('E1', 'EfficientNet-B0 (1e-4)', '#6a4ce2', (0, (4, 2)))]
g = np.linspace(0, 1, 201)
fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.55), constrained_layout=True)
for ax, c in zip(axes, COH):
    ax.plot([0, 1], [0, 1], color='#bdbdbd', lw=0.8, ls=(0, (2, 2)))
    for k, n, col, ls in M:
        t = []
        for s in range(5):
            fpr, tpr, _ = roc_curve(y[c], prob[k][c][s]); v = np.interp(g, fpr, tpr); v[0] = 0; t.append(v)
        a = np.mean([roc_auc_score(y[c], prob[k][c][s]) for s in range(5)])
        ax.plot(g, np.mean(t, 0), color=col, lw=1.2, ls=ls, label=n)
    ax.set_title(f"{LBL[c]} held out", loc='left', fontsize=8.5); ax.set_xlabel('1 − specificity'); ax.set_aspect('equal')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.grid(color='#e6e6e6', lw=0.5); ax.set_axisbelow(True)
axes[0].set_ylabel('Sensitivity')
h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, l_, loc='outside lower center', ncol=3, frameon=False, fontsize=6.6, handlelength=2.6, columnspacing=1.6)
fig.savefig(f"{out}/fig_s1_roc_all.pdf"); fig.savefig(f"{out}/fig_s1_roc_all.png", dpi=170); plt.close(fig)

# ---------------- confusion rows for the two input variants, inserted into S5
NM = {'PA': r'ConvNeXt-Tiny, pathology-aware input (lr $10^{-4}$)', 'PQ': r'ConvNeXt-Tiny, pathology-aware input + scanner-style augmentation (lr $10^{-4}$)'}
rows = []
for k in ('PA', 'PQ'):
    for c in COH:
        t = y[c]; cm = []
        for s in range(5):
            pr = (prob[k][c][s] >= 0.5).astype(int)
            cm.append([((pr == 0) & (t == 0)).sum(), ((pr == 1) & (t == 0)).sum(), ((pr == 0) & (t == 1)).sum(), ((pr == 1) & (t == 1)).sum()])
        cm = np.array(cm); pe = (prob[k][c].mean(0) >= 0.5).astype(int)
        ce = [((pe == 0) & (t == 0)).sum(), ((pe == 1) & (t == 0)).sum(), ((pe == 0) & (t == 1)).sum(), ((pe == 1) & (t == 1)).sum()]
        rows.append(f"{NM[k] if c == 'BUSBRA' else ''} & {LBL[c]} ({int((t == 0).sum())}/{int((t == 1).sum())}) & "
                    + " & ".join(f"{cm[:, q].mean():.1f} ({cm[:, q].std(ddof=1):.1f})" for q in range(4)) + " & "
                    + " & ".join(str(int(v)) for v in ce) + r" \\")
    rows.append(r"\addlinespace")
_s5 = f"{out}/s5_confusion.tex"
if not os.path.isfile(_s5):
    import shutil; shutil.copy(str(paths.OUT / "figures" / "table_s_confusion.tex"), _s5)
s5 = open(_s5).read()
if "pathology-aware input" not in s5:
    s5 = s5.replace(r"\bottomrule" + "\n" + r"\end{longtable}", "\n".join(rows) + "\n" + r"\bottomrule" + "\n" + r"\end{longtable}")
    s5 = s5.replace("counts for the five-seed ensemble.", "counts for the five-seed ensemble. The last two models are the input variants of the pre-specified experiment (Methods).")
    open(f"{out}/s5_confusion.tex", "w").write(s5)
assert "pathology-aware input" in open(f"{out}/s5_confusion.tex").read()

# ---------------- S8: lesion-box errors
R = pd.read_csv(f"{rx}/roi_sensitivity.csv")
cond = R.condition.unique().tolist()
CN = {cond[0]: "Reference: mask box, 10\\% margin", cond[1]: "Tighter ($\\times$0.8)", cond[2]: "Looser ($\\times$1.25)",
      cond[3]: "Looser ($\\times$1.5)", cond[4]: "Shifted 10\\%", cond[5]: "Shifted 20\\%", cond[6]: "Shifted 30\\%",
      cond[7]: "No box (whole image)"}
MODS = ["ConvNeXt-Tiny plain (lr 1e-4)", "Searched config (per fold)", "ResNet-18 (lr 3e-4)"]
MN = ["Plain ConvNeXt-Tiny", "Searched configuration", "ResNet-18"]
L = [r"\begin{table}[htbp]\centering",
     r"\caption{External AUROC when the test images are cropped with erroneous lesion boxes. Models were trained once (seed 42) on correct boxes. For each model: mean over the three held-out cohorts, with the change from the reference in brackets, and the value for each held-out cohort. Without a box, sensitivity was 0.94 (plain ConvNeXt-Tiny), 0.91 (searched) and 0.95 (ResNet-18) and specificity 0.13, 0.19 and 0.14.}\label{tab:s_roi}",
     r"\small\resizebox{\linewidth}{!}{\begin{tabular}{l" + "cccc" * 3 + "}", r"\toprule",
     " & " + " & ".join(r"\multicolumn{4}{c}{" + n + "}" for n in MN) + r" \\",
     "".join(r"\cmidrule(lr){" + f"{2 + 4 * i}-{5 + 4 * i}" + "}" for i in range(3)),
     "Box condition & " + " & ".join(["Mean [change]", "BUS-BRA", "BUSI-WHU", "BUSI"] * 3) + r" \\", r"\midrule"]
nb = R[R.condition == cond[7]].groupby("model")[["sensitivity_malignant", "specificity_benign"]].mean()
assert [round(nb.loc[m, "sensitivity_malignant"], 2) for m in MODS] == [0.94, 0.91, 0.95]
assert [round(nb.loc[m, "specificity_benign"], 2) for m in MODS] == [0.13, 0.19, 0.14]
for k in cond:
    cells = []
    for m in MODS:
        d = R[(R.model == m)]; v = d[d.condition == k].set_index("held_out").auroc; ref = d[d.condition == cond[0]].auroc.mean()
        cells.append(f"{v.mean():.3f}" + ("" if k == cond[0] else f" [{sg(v.mean() - ref)}]"))
        cells += [f"{v[c]:.3f}" for c in COH]
    L.append(CN[k] + " & " + " & ".join(cells) + r" \\")
L += [r"\bottomrule\end{tabular}}\end{table}"]
open(f"{out}/s8_roi.tex", "w").write("\n".join(L) + "\n")

# ---------------- S9: cost
Lt = pd.read_csv(f"{rx}/latency_memory.csv")
def arch(name):
    m = re.search(r"\((.*)\)", name)
    if not m: return name.replace("ConvNeXt-Tiny plain", "Plain ConvNeXt-Tiny")
    b, fr, sc, ad, h, do, lm = m.group(1).split("/")
    bb = {"convnext_tiny": "ConvNeXt-Tiny", "efficientnet_b1": "EfficientNet-B1"}[b]
    return f"Searched: {bb} / {fr[3:]} / {sc[2:]} / {ad} / {h[1:]} / {do[2:]} / {lm[3:]}"
L = [r"\begin{table}[htbp]\centering",
     r"\caption{Computational cost on one NVIDIA T4 GPU. Top: parameters (all, including frozen), inference latency for one image, throughput at batch size 64, and peak allocated GPU memory for inference (batch 64) and for one mixed-precision training step (batch 32). The searched rows are the configurations selected by the leakage-free search for BUS-BRA, BUSI-WHU and BUSI held out (backbone / frozen fraction / feature scales / adapter / head / dropout / backbone learning-rate multiplier). Bottom: wall-clock time of the leakage-free searches that ran in a single session (Stage A + Stage B), and of training and testing one plain ConvNeXt-Tiny (mean of five runs).}\label{tab:s_cost}",
     r"\small\resizebox{\textwidth}{!}{\begin{tabular}{lccccc}\toprule",
     r"Model & Parameters (M) & Latency (ms) & Throughput (images/s) & Inference memory (MB) & Training memory (MB) \\ \midrule"]
for _, r in Lt.iterrows():
    L.append(f"{arch(r.model)} & {r.params_M:.1f} & {r.latency_ms_batch1:.1f} & {r.throughput_img_s_batch64:,.0f} & {r.peak_mem_MB_inference_b64:,.0f} & {r.peak_mem_MB_train_step_b32:,.0f}" + r" \\")
L += [r"\midrule", r"\multicolumn{6}{l}{\textit{Wall-clock time}} \\",
      r"Held-out cohort (training images) & Search & Stage A (min) & Stage B (min) & Total (min) & One plain ConvNeXt-Tiny (min) \\ \midrule"]
P = pd.read_csv(f"{pa}/results.csv"); ctl = P[P.arm == "control"].groupby("held_out").minutes.mean()
ntr = {"BUSBRA": 927 + 647, "BUSI_WHU": 1875 + 647, "BUSI": 1875 + 927}
tim = []
for f in sorted(os.listdir(rx)):
    if f.startswith("selection_sh_") and f.endswith(".json"):
        s = json.load(open(f"{rx}/{f}"))
        if s["timed_in_one_session"]:
            tim.append((COH.index(s["held_out"]), s["tag"], s))
for _, tag, s in sorted(tim, key=lambda t: (t[0], t[1])):
    h = s["held_out"]
    L.append(f"{LBL[h]} ({ntr[h]:,}) & sampling seed {s['sampling_seed']} & {s['minutes_stageA']:.1f} & {s['minutes_stageB']:.1f} & {s['minutes_stageA'] + s['minutes_stageB']:.1f} & {ctl[h]:.1f}" + r" \\")
L += [r"\bottomrule\end{tabular}}\end{table}"]
open(f"{out}/s9_cost.tex", "w").write("\n".join(L) + "\n")

# ---------------- S10: search stability (seeds 42, 1337, 2024; paper bootstrap seed)
ORIG = json.load(open(f"{v2}/perfold_search/perfold_configs.json"))
import hashlib
ck = lambda c: json.dumps(c, sort_keys=True); ch = lambda c: hashlib.md5(ck(c).encode()).hexdigest()[:8]
sel = {('sh_s42', h): ORIG[h]['multi_objective'] for h in COH}
for t in ['sh_s1', 'sh_s2', 'rs_s42']:
    for h in COH: sel[(t, h)] = json.load(open(f"{rx}/selection_{t}_{h}.json"))['multi_objective']
def pfile(cfg, h, s):
    if ck(cfg) == ck(ORIG[h]['multi_objective']): return f"{v2}/perfold_search/pred_proposed__per_fold_search_{s}_{h}.npz"
    if ck(cfg) == ck(ORIG[h]['accuracy_only']): return f"{v2}/perfold_search/pred_ablation__per_fold_acc_only_{s}_{h}.npz"
    return f"{rx}/pred_cfg{ch(cfg)}_{s}_{h}.npz"
S3 = [42, 1337, 2024]; TAGS = ['plain', 'sh_s42', 'sh_s1', 'sh_s2', 'rs_s42']
Q = {}
for (t, h), cfg in sel.items():
    Q[(t, h)] = np.stack([sm(np.load(pfile(cfg, h, s))['logit']) for s in S3])
for h in COH:
    Q[('plain', h)] = np.stack([sm(np.load(f"{lr}/pred_convnext_tiny__pretrained__lr_0_0001_{s}_{h}.npz")['logit']) for s in S3])
A = {t: np.array([[roc_auc_score(y[h], Q[(t, h)][i]) for h in COH] for i in range(3)]) for t in TAGS}
B = 2000; rng = np.random.default_rng(20261220)
pos = {h: np.where(y[h] == 1)[0] for h in COH}; neg = {h: np.where(y[h] == 0)[0] for h in COH}
auc = {(t, h, i): np.empty(B) for t in TAGS for h in COH for i in range(3)}
for b in range(B):
    for h in COH:
        ip = rng.choice(pos[h], len(pos[h])); ineg = rng.choice(neg[h], len(neg[h])); n1, n0 = len(ip), len(ineg)
        Mx = np.stack([Q[(t, h)][i] for t in TAGS for i in range(3)])
        r = rankdata(np.concatenate([Mx[:, ip], Mx[:, ineg]], 1), axis=1)
        a = (r[:, :n1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
        for q, (t, i) in enumerate([(t, i) for t in TAGS for i in range(3)]): auc[(t, h, i)][b] = a[q]
sd = {t: rng.integers(0, 3, size=(B, 3)) for t in TAGS}
def bm(t, coh=COH):
    return np.mean([np.mean([np.choose(sd[t][:, k], [auc[(t, h, 0)], auc[(t, h, 1)], auc[(t, h, 2)]]) for k in range(3)], 0) for h in coh], 0)
def ci(d): lo, hi = np.percentile(d, [2.5, 97.5]); return lo, hi, max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / B)
def short(c):
    bb = {"convnext_tiny": "ConvNeXt-T", "efficientnet_b1": "EfficientNet-B1"}.get(c["backbone"], c["backbone"])
    return f"{bb} / {c['freeze_frac']} / {c['n_scales']} / {c['adapter']} / {c['head_hidden']} / {c['dropout']} / {c['backbone_lr_mult']}"
SN = {'sh_s42': 'Successive halving, sample 42 (original)', 'sh_s1': 'Successive halving, sample 1', 'sh_s2': 'Successive halving, sample 2', 'rs_s42': 'Random search, sample 42'}
L = [r"\small\begin{longtable}{>{\raggedright\arraybackslash}p{3.3cm}>{\raggedright\arraybackslash}p{5.1cm}c>{\raggedright\arraybackslash}p{4.2cm}}",
     r"\caption{Search stability and random search. For each held-out cohort, the configuration selected by each leakage-free search (backbone / frozen fraction / feature scales / adapter / head / dropout / backbone learning-rate multiplier), its external AUROC (mean of seeds 42, 1337 and 2024) and the difference from plain ConvNeXt-Tiny on the same seeds with a 95\% CI (two-level bootstrap). Random search trained 24 configurations of the original sample once each for 8 epochs, the same 192-epoch Stage-A budget as successive halving.}\label{tab:s_stability}\\",
     r"\toprule Search & Selected configuration & AUROC & Difference from plain ConvNeXt-Tiny [95\% CI] \\ \midrule\endfirsthead",
     r"\toprule Search & Selected configuration & AUROC & Difference [95\% CI] \\ \midrule\endhead"]
res_rows = {}
for j, h in enumerate(COH):
    L.append(r"\multicolumn{4}{l}{\textbf{" + LBL[h] + r" held out} (plain ConvNeXt-Tiny: " + f"{A['plain'][:, j].mean():.3f}" + r")} \\")
    for t in TAGS[1:]:
        d = bm(t, [h]) - bm('plain', [h]); lo, hi, p = ci(d); obs = A[t][:, j].mean() - A['plain'][:, j].mean()
        res_rows[(t, h)] = (obs, lo, hi, p)
        L.append(f"{SN[t]} & {short(sel[(t, h)])} & {A[t][:, j].mean():.3f} & {sg(obs)} [{sg(lo)}, {sg(hi)}]" + r" \\")
    L.append(r"\addlinespace")
L.append(r"\midrule \multicolumn{4}{l}{\textbf{Mean over the three held-out cohorts} (plain ConvNeXt-Tiny: " + f"{A['plain'].mean():.3f}" + r")} \\")
summ = {}
for t in TAGS[1:]:
    d = bm(t) - bm('plain'); lo, hi, p = ci(d); obs = A[t].mean() - A['plain'].mean(); summ[t] = (obs, lo, hi, p)
    L.append(f"{SN[t]} & & {A[t].mean():.3f} & {sg(obs)} [{sg(lo)}, {sg(hi)}], $p={p:.3f}$" + r" \\")
avg = np.mean([bm(t) for t in ['sh_s42', 'sh_s1', 'sh_s2']], 0) - bm('plain'); lo, hi, p = ci(avg)
obs = np.mean([A[t].mean() for t in ['sh_s42', 'sh_s1', 'sh_s2']]) - A['plain'].mean(); summ['avg'] = (obs, lo, hi, p)
L.append(f"Average of the three successive-halving searches & & {np.mean([A[t].mean() for t in ['sh_s42', 'sh_s1', 'sh_s2']]):.3f} & {sg(obs)} [{sg(lo)}, {sg(hi)}], $p={p:.3f}$" + r" \\")
d = bm('rs_s42') - bm('sh_s42'); lo, hi, p = ci(d); obs = A['rs_s42'].mean() - A['sh_s42'].mean(); summ['rs-sh'] = (obs, lo, hi, p)
L.append(r"Random search $-$ successive halving (sample 42) & & & " + f"{sg(obs)} [{sg(lo)}, {sg(hi)}], $p={p:.3f}$" + r" \\")
L += [r"\bottomrule", r"\end{longtable}"]
open(f"{out}/s10_stability.tex", "w").write("\n".join(L) + "\n")
print("S10 summary:", {k: tuple(round(x, 4) for x in v) for k, v in summ.items()})
print("S10 per cohort:", {f"{k[0]}|{k[1]}": tuple(round(x, 4) for x in v) for k, v in res_rows.items()})
nd = len({ck(c) for c in sel.values()}); print("distinct selections:", nd, "| ConvNeXt:", sum(c['backbone'] == 'convnext_tiny' for c in sel.values()))

# ---------------- S13 (orientation, use of the sign) and S14 (input test details)
O = pd.read_csv(f"{pa}/lesion_orientation.csv").set_index("cohort")
bx = pd.read_csv(f"{pa}/lesion_boxes.csv").set_index("index")
cor = {}
for c in COH:
    hw = bx.loc[idx[c], "lesion_h_over_w"].to_numpy(); ok = bx.loc[idx[c], "has_lesion"].astype(bool).to_numpy()
    for k in ('C', 'PA', 'PQ'):
        cor[(k, c)] = np.mean([spearmanr(prob[k][c].mean(0)[ok & (y[c] == q)], hw[ok & (y[c] == q)])[0] for q in (0, 1)])
L = [r"\begin{table}[htbp]\centering",
     r"\caption{Lesion orientation in each cohort and its use by the models. Height/width: of the bounding box of the largest mask component (image rows are depth). AUROC: how well the height/width ratio alone separates malignant from benign lesions. Taller-than-wide: ratio above 1. Tissue below: share of the requested one lesion height below the lesion that fitted inside the image (median). Bottom (exploratory, defined after the results were seen): Spearman correlation between the five-seed mean predicted probability of malignancy and the height/width ratio, computed within benign and within malignant lesions and averaged.}\label{tab:s_orient}",
     r"\small\begin{tabular}{lccc}\toprule & BUS-BRA & BUSI-WHU & BUSI \\ \midrule",
     "Lesions with a mask & " + " & ".join(f"{int(O.loc[c, 'n']):,}" for c in COH) + r" \\",
     "AUROC of height/width for malignancy & " + " & ".join(f"{O.loc[c, 'AUROC of height/width']:.3f}" for c in COH) + r" \\",
     r"Taller-than-wide, malignant (\%) & " + " & ".join(f"{100 * O.loc[c, 'taller-than-wide, malignant']:.1f}" for c in COH) + r" \\",
     r"Taller-than-wide, benign (\%) & " + " & ".join(f"{100 * O.loc[c, 'taller-than-wide, benign']:.1f}" for c in COH) + r" \\",
     "Tissue below kept (median share) & " + " & ".join(f"{O.loc[c, 'tissue below kept (median)']:.2f}" for c in COH) + r" \\",
     r"\midrule \multicolumn{4}{l}{\textit{Within-class correlation of predictions with height/width}} \\"]
for k, n in (('C', 'Standard input (plain ConvNeXt-Tiny)'), ('PA', 'Pathology-aware input'), ('PQ', 'Pathology-aware input + scanner-style augmentation')):
    L.append(n + " & " + " & ".join(f"{cor[(k, c)]:.2f}" for c in COH) + r" \\")
L += [r"\bottomrule\end{tabular}\end{table}"]
open(f"{out}/s13_orientation.tex", "w").write("\n".join(L) + "\n")
print("orientation AUROC exact:", O["AUROC of height/width"].to_dict()); print("corr:", {f"{k}|{c}": round(v, 4) for (k, c), v in cor.items()})

sys.argv = ["pathology_input_analysis.py", pa, lr]
import runpy, io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    gg = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pathology_input_analysis.py"))
T = gg["T"]
lab = {"P1 (primary)": r"P1: pathology-aware input $-$ standard input", "P2 (secondary)": r"P2: pathology-aware + scanner-style augmentation $-$ standard input",
       "E1 (exploratory)": r"E1: pathology-aware + scanner-style augmentation $-$ pathology-aware input"}
sb, cip, cohm = gg["single_boot"], gg["ci_p"], gg["coh"]
ARMK = {"P1 (primary)": ("pa_input", "control"), "P2 (secondary)": ("pa_input_acq", "control"), "E1 (exploratory)": ("pa_input_acq", "pa_input")}
def cellc(rid, c):
    a, b = ARMK[rid]; k = COH.index(c)
    lo, hi, _ = cip(sb(a, (k,)) - sb(b, (k,))); v = cohm.loc[a, c] - cohm.loc[b, c]
    return f"{sg(v)} [{sg(lo)}, {sg(hi)}]"
L = [r"\begin{table}[htbp]\centering",
     r"\caption{Pathology-aware input test: differences in external AUROC (single models, mean of five seeds; two-level bootstrap 95\% CI). P1 and P2 were pre-specified and are Holm-adjusted together; E1 and the per-cohort values are exploratory and unadjusted. Bottom: differences in secondary metrics (mean over the 15 cohort--seed runs; paired $t$-test $p$).}\label{tab:s_pa}",
     r"\scriptsize\resizebox{\textwidth}{!}{\begin{tabular}{>{\raggedright\arraybackslash}p{5.3cm}ccccc}\toprule",
     r"Comparison & Mean of cohorts & Holm $p$ & BUS-BRA & BUSI-WHU & BUSI \\ \midrule"]
for _, r in T.iterrows():
    hp = f"{r.holm_p:.3f}" if pd.notna(r.holm_p) else f"({r.p:.3f})"
    L.append(f"{lab[r.id]} & {sg(r.d)} [{sg(r.lo)}, {sg(r.hi)}] & {hp} & " + " & ".join(cellc(r.id, c) for c in COH) + r" \\")
L += [r"\midrule", r"Secondary metric & P1 difference & $p$ & P2 difference & $p$ & \\ \midrule"]
for met, nm in (("ece", "Expected calibration error"), ("acc", "Accuracy (threshold 0.5)"), ("sens", "Sensitivity (threshold 0.5)"),
                ("spec", "Specificity (threshold 0.5)"), ("sens_at_spec80", "Sensitivity at 80\\% specificity"), ("spec_at_sens90", "Specificity at 90\\% sensitivity")):
    a, b = T.iloc[0], T.iloc[1]
    fp = lambda p: "$<$0.001" if p < 0.001 else f"{p:.3f}"
    L.append(f"{nm} & {sg(a[met + '_d'])} & {fp(a[met + '_p'])} & {sg(b[met + '_d'])} & {fp(b[met + '_p'])} &" + r" \\")
L += [r"\bottomrule\end{tabular}}\end{table}"]
open(f"{out}/s14_pa.tex", "w").write("\n".join(L) + "\n")
print("done")
