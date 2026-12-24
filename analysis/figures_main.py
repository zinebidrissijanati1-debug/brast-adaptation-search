"""Figures 2 (ROC) and 3 (selection signals) + confusion-matrix table.
Usage: python analysis/figures_main.py  [v2root lrdir pilot_json outdir]"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import paths

import sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from scipy.stats import spearmanr
from final_common import load_all, COH, SEEDS
v2, lrdir, pj, out = (sys.argv[1:5] if len(sys.argv) > 4 else
                       [str(paths.V2), str(paths.PF), str(paths.PILOT), str(paths.OUT / 'figures')])
import os; os.makedirs(out, exist_ok=True)
prob, y, _ = load_all(v2, lrdir)
LBL = {'BUSBRA': 'BUS-BRA', 'BUSI_WHU': 'BUSI-WHU', 'BUSI': 'BUSI'}
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.linewidth': 0.6, 'pdf.fonttype': 42,
                     'axes.spines.top': False, 'axes.spines.right': False})
MODELS = [('C', 'ConvNeXt-Tiny (plain)', '#257de0', '-'), ('P', 'Searched configuration', '#f47230', (0, (5, 2))),
          ('R3', 'ResNet-18', '#00b894', (0, (5, 1.5, 1, 1.5))), ('E3', 'EfficientNet-B0', '#6a4ce2', (0, (1, 1.2)))]
grid = np.linspace(0, 1, 201)
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75), constrained_layout=True)
for ax, c in zip(axes, COH):
    ax.plot([0, 1], [0, 1], color='#bdbdbd', lw=0.8, ls=(0, (2, 2)), zorder=0)
    for k, name, col, ls in MODELS:
        tprs, aucs, pts = [], [], []
        for s in range(len(SEEDS)):
            p = prob[k][c][s]; fpr, tpr, _ = roc_curve(y[c], p)
            t = np.interp(grid, fpr, tpr); t[0] = 0; tprs.append(t); aucs.append(roc_auc_score(y[c], p))
            pr = p >= 0.5; pts.append(((pr[y[c] == 0]).mean(), (pr[y[c] == 1]).mean()))
        ax.plot(grid, np.mean(tprs, 0), color=col, lw=1.5, ls=ls, label=f"{name}  {np.mean(aucs):.3f}")
        fx, fy = np.mean(pts, 0)
        ax.plot(fx, fy, 'o', ms=4.5, mfc=col, mec='white', mew=0.8, zorder=5)
    ax.set_title(f"{LBL[c]} held out", color=INK, fontsize=8.5, loc='left')
    ax.set_xlabel('1 − specificity'); ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.set_aspect('equal')
    ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
    leg = ax.legend(loc='lower right', frameon=False, fontsize=6.3, title='mean AUROC', title_fontsize=6.3, handlelength=2.6)
    for t in leg.get_texts(): t.set_color(INK)
axes[0].set_ylabel('Sensitivity')
fig.savefig(f"{out}/fig2_roc.pdf"); fig.savefig(f"{out}/fig2_roc.png", dpi=200); plt.close(fig)

# ---------------------------------------------- Figure 3: selection signals
P = json.load(open(pj)); B = {c: json.load(open(f"{v2}/perfold_search/stageB_{c}.json")) for c in COH}
cx = {c: np.mean([roc_auc_score(y[c], prob['C'][c][s]) for s in range(5)]) for c in COH}
fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), constrained_layout=True, sharey='col')
rows = [('In-distribution AUROC (Stage B, training cohorts)', lambda c: np.array([b['fold_summary']['auroc_mean'] for b in B[c]])),
        ('Cross-cohort AUROC between the two training cohorts', lambda c: np.array(P[c]['xc']).mean(1))]
for i, (xl, fx) in enumerate(rows):
    for j, c in enumerate(COH):
        ax = axes[i, j]; xv = fx(c); yv = np.array(P[c]['ext'])
        ax.axhline(cx[c], color=INK2, lw=0.9, ls=(0, (4, 2)), zorder=1)
        ax.annotate('plain ConvNeXt-Tiny', xy=(0.02, cx[c]), xycoords=ax.get_yaxis_transform(), xytext=(0, 2),
                    textcoords='offset points', ha='left', va='bottom', fontsize=6.3, color=INK2,
                    bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none'), zorder=2)
        ax.scatter(xv[1:], yv[1:], s=26, color='#257de0', edgecolor='white', linewidth=0.8, zorder=3, label='other finalists')
        ax.scatter(xv[:1], yv[:1], s=42, color='#f47230', edgecolor='white', linewidth=0.8, zorder=4, label='selected by the search')
        rho = spearmanr(xv, yv)[0]
        ax.text(0.03, 0.96, f"Spearman ρ = {rho:+.2f}", transform=ax.transAxes, va='top', fontsize=7, color=INK)
        ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
        pad = (xv.max() - xv.min()) * 0.12; ax.set_xlim(xv.min() - pad, xv.max() + pad)
        lo = min(yv.min(), cx[c]); hi = max(yv.max(), cx[c]); ax.set_ylim(lo - 0.012, hi + 0.018)
        if i == 0: ax.set_title(f"{LBL[c]} held out", color=INK, fontsize=8.5, loc='left')
        ax.set_xlabel(xl if j == 1 else '', fontsize=7)
    axes[i, 0].set_ylabel('External AUROC (held-out cohort)')
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h[::-1], l[::-1], loc='outside lower center', ncol=2, frameon=False, fontsize=7)
fig.savefig(f"{out}/fig3_selection.pdf"); fig.savefig(f"{out}/fig3_selection.png", dpi=200); plt.close(fig)

# ------------------------------------- confusion matrices (threshold 0.5)
NM = {'C': 'ConvNeXt-Tiny (plain, lr $10^{-4}$)', 'P': 'Searched (multi-objective)', 'A': 'Searched (accuracy-only)',
      'R3': 'ResNet-18 (lr $3{\\times}10^{-4}$)', 'R1': 'ResNet-18 (lr $10^{-4}$)', 'E3': 'EfficientNet-B0 (lr $3{\\times}10^{-4}$)',
      'E1': 'EfficientNet-B0 (lr $10^{-4}$)'}
rows = []
for k in ['C', 'P', 'A', 'R3', 'R1', 'E3', 'E1']:
    for c in COH:
        cm = []
        for s in range(5):
            pr = (prob[k][c][s] >= 0.5).astype(int); t = y[c]
            cm.append([((pr == 0) & (t == 0)).sum(), ((pr == 1) & (t == 0)).sum(), ((pr == 0) & (t == 1)).sum(), ((pr == 1) & (t == 1)).sum()])
        cm = np.array(cm); pe = (prob[k][c].mean(0) >= 0.5).astype(int)
        ce = [((pe == 0) & (t == 0)).sum(), ((pe == 1) & (t == 0)).sum(), ((pe == 0) & (t == 1)).sum(), ((pe == 1) & (t == 1)).sum()]
        rows.append(dict(model=k, cohort=c, TN=cm[:, 0].mean(), FP=cm[:, 1].mean(), FN=cm[:, 2].mean(), TP=cm[:, 3].mean(),
                         TN_sd=cm[:, 0].std(ddof=1), FP_sd=cm[:, 1].std(ddof=1), FN_sd=cm[:, 2].std(ddof=1), TP_sd=cm[:, 3].std(ddof=1),
                         eTN=ce[0], eFP=ce[1], eFN=ce[2], eTP=ce[3], n_benign=int((t == 0).sum()), n_malignant=int((t == 1).sum())))
D = pd.DataFrame(rows); D.to_csv(f"{out}/confusion_matrices.csv", index=False)
L = [r"\begin{longtable}{llcccc|cccc}", r"\caption{Confusion matrices on each held-out cohort at the 0.5 threshold: mean (SD) counts over five seeds, and counts for the five-seed ensemble. TN/FP: benign classified benign/malignant; FN/TP: malignant classified benign/malignant.}\label{tab:s_confusion}\\",
     r"\toprule", r" & & \multicolumn{4}{c|}{Single models, mean (SD)} & \multicolumn{4}{c}{Five-seed ensemble} \\", r"Model & Held-out cohort & TN & FP & FN & TP & TN & FP & FN & TP \\", r"\midrule\endhead"]
for k in ['C', 'P', 'A', 'R3', 'R1', 'E3', 'E1']:
    for c in COH:
        r = D[(D.model == k) & (D.cohort == c)].iloc[0]
        L.append(f"{NM[k] if c == 'BUSBRA' else ''} & {LBL[c]} ({r.n_benign}/{r.n_malignant}) & "
                 + " & ".join(f"{r[q]:.1f} ({r[q+'_sd']:.1f})" for q in ['TN', 'FP', 'FN', 'TP']) + " & "
                 + " & ".join(str(int(r['e' + q])) for q in ['TN', 'FP', 'FN', 'TP']) + r" \\")
    L.append(r"\addlinespace")
L += [r"\bottomrule", r"\end{longtable}"]
open(f"{out}/table_s_confusion.tex", "w").write("\n".join(L) + "\n")
print("cohort sizes (benign/malignant):", {c: (int((y[c]==0).sum()), int((y[c]==1).sum())) for c in COH})
print("plain ConvNeXt mean AUROC per cohort:", {c: round(v, 4) for c, v in cx.items()})
print(D[D.model.isin(['C', 'R3'])][['model', 'cohort', 'TN', 'FP', 'FN', 'TP']].round(1).to_string(index=False))
