"""Cohort fingerprint from the ROI cache. Usage: python analysis/cohort_fingerprint.py <roi_cache_224.npz> [v2root lrdir out_csv]
The ROI cache is not in this repository: it is written by the first notebook cell (roi_cache_224.npz in OUTPUT_DIR)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import paths

import sys, time, numpy as np, pandas as pd, cv2
from final_common import load_all, COH
from scipy.stats import skew
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score, accuracy_score, roc_auc_score
from sklearn.inspection import permutation_importance

imgs = np.load(sys.argv[1], allow_pickle=False)['images']
_, y, idx = load_all(*(sys.argv[2:4] if len(sys.argv) > 3 else [str(paths.V2), str(paths.PF)]))
coh = np.empty(len(imgs), dtype=object); lab = np.full(len(imgs), -1)
for c in COH: coh[idx[c]] = c; lab[idx[c]] = y[c]
assert (lab >= 0).all()

n = imgs.shape[1]; fy, fx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing='ij')
rad = np.sqrt(fx**2 + fy**2); rbins = np.linspace(0.02, 0.5, 25)
def feats(im):
    f = im.astype(np.float32)
    hist = np.bincount(im.ravel(), minlength=256) / im.size; nz = hist[hist > 0]
    lap = cv2.Laplacian(f, cv2.CV_32F, ksize=3)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0); gy = cv2.Sobel(f, cv2.CV_32F, 0, 1)
    mu = cv2.blur(f, (7, 7)); sd = np.sqrt(np.maximum(cv2.blur(f * f, (7, 7)) - mu * mu, 0))
    m = mu > 10
    hp = f - cv2.GaussianBlur(f, (0, 0), 8)                       # remove lesion-scale structure
    P = np.abs(np.fft.fft2(hp)) ** 2
    acf = np.real(np.fft.ifft2(P)); acf = np.fft.fftshift(acf) / acf.flat[0]
    c0 = n // 2; wx = np.argmax(acf[c0, c0:] < 0.5); wy = np.argmax(acf[c0:, c0] < 0.5)
    Pf = np.abs(np.fft.fft2(f - f.mean())) ** 2
    rp = np.array([Pf[(rad >= a) & (rad < b)].mean() for a, b in zip(rbins[:-1], rbins[1:])])
    slope = np.polyfit(np.log((rbins[:-1] + rbins[1:]) / 2), np.log(rp + 1e-9), 1)[0]
    return dict(mean=f.mean(), std=f.std(), skew=skew(f.ravel()), dark_frac=(im < 15).mean(),
                bright_frac=(im > 240).mean(), entropy=-(nz * np.log2(nz)).sum(),
                sharpness_lapvar=lap.var(), gradient_mean=np.hypot(gx, gy).mean(),
                speckle_localstd=sd[m].mean() if m.any() else 0, local_snr=(mu[m] / (sd[m] + 1e-3)).mean() if m.any() else 0,
                speckle_grain=(wx + wy) / 2, hf_energy=Pf[rad > 0.25].sum() / Pf[rad > 0].sum(), spectral_slope=slope)
t0 = time.time()
F = pd.DataFrame([feats(im) for im in imgs]); F['cohort'] = coh; F['label'] = lab
print(f"[features] {len(F)} images x {F.shape[1]-2} features in {time.time()-t0:.0f}s")
F.to_csv(sys.argv[4] if len(sys.argv) > 4 else paths.FINGERPRINT, index=False)
X = F.drop(columns=['cohort', 'label']).values; yc = F.cohort.values
cv = StratifiedKFold(5, shuffle=True, random_state=0)
print("\n=== Can simple image properties tell which hospital an image came from? ===")
print(f"chance: balanced accuracy 0.333 | majority-class accuracy {pd.Series(yc).value_counts(normalize=True).max():.3f}")
for name, mdl in [('logistic regression', make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))),
                  ('gradient boosting', HistGradientBoostingClassifier(random_state=0))]:
    p = cross_val_predict(mdl, X, yc, cv=cv)
    print(f"  {name:20s} balanced acc {balanced_accuracy_score(yc, p):.3f}   acc {accuracy_score(yc, p):.3f}")
    if name == 'gradient boosting':
        pc = pd.crosstab(pd.Series(yc, name='true'), pd.Series(p, name='predicted'), normalize='index').round(2); print(pc.to_string())
gb = HistGradientBoostingClassifier(random_state=0).fit(X, yc)
pi = permutation_importance(gb, X, yc, n_repeats=5, random_state=0, scoring='balanced_accuracy')
imp = pd.Series(pi.importances_mean, index=F.columns[:-2]).sort_values(ascending=False)
print("\nmost informative properties for identifying the hospital (permutation importance):")
print(imp.round(3).head(6).to_string())
print("\n=== cohort medians of each property ===")
print(F.groupby('cohort')[list(F.columns[:-2])].median().loc[COH].T.round(3).to_string())
print("\n=== does each property predict MALIGNANCY, and is it consistent across hospitals? (AUROC per cohort; 0.5 = no signal) ===")
rows = {}
for col in F.columns[:-2]:
    rows[col] = {c: roc_auc_score(F[F.cohort == c].label, F[F.cohort == c][col]) for c in COH}
A = pd.DataFrame(rows).T[COH]
A['direction consistent'] = ((A[COH] > 0.5).all(1) | (A[COH] < 0.5).all(1))
A['max |AUROC-0.5|'] = (A[COH] - 0.5).abs().max(1)
print(A.round(3).sort_values('max |AUROC-0.5|', ascending=False).to_string())
