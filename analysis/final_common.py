"""Loads every LODO prediction set used in the revision (same image order checked)."""
import os, numpy as np
from common import softmax, ece, SEEDS, COH
from sklearn.metrics import roc_auc_score

def model_files(v2root, lrroot):
    pf = os.path.join(v2root, 'perfold_search')
    return {  # key: (directory, slug)
        'C':  (lrroot, 'convnext_tiny__pretrained__lr_0_0001'),
        'R3': (pf,     'resnet_18__pretrained'),
        'R1': (lrroot, 'resnet_18__pretrained__lr_0_0001'),
        'E3': (pf,     'efficientnet_b0__pretrained'),
        'E1': (lrroot, 'efficientnet_b0__pretrained__lr_0_0001'),
        'P':  (pf,     'proposed__per_fold_search'),
        'A':  (pf,     'ablation__per_fold_acc_only')}

NAMES = {'C': 'ConvNeXt-Tiny, plain (lr 1e-4)', 'R3': 'ResNet-18 (lr 3e-4)', 'R1': 'ResNet-18 (lr 1e-4)',
         'E3': 'EfficientNet-B0 (lr 3e-4)', 'E1': 'EfficientNet-B0 (lr 1e-4)',
         'P': 'Searched config (multi-objective)', 'A': 'Searched config (accuracy-only)'}

def load_all(v2root, lrroot):
    prob, y, idx = {}, {}, {}
    for m, (d, sl) in model_files(v2root, lrroot).items():
        prob[m] = {}
        for c in COH:
            arr = []
            for s in SEEDS:
                z = np.load(os.path.join(d, f'pred_{sl}_{s}_{c}.npz'))
                if c not in idx:
                    idx[c], y[c] = z['index'], z['label']
                assert np.array_equal(z['index'], idx[c]) and np.array_equal(z['label'], y[c]), (m, s, c)
                arr.append(softmax(z['logit'].astype(np.float64))[:, 1])
            prob[m][c] = np.stack(arr)          # (5 seeds, n) malignant probability
    return prob, y, idx

def ece1(p1, yy):
    return ece(np.stack([1 - p1, p1], 1), yy)

def sens_at_spec(p1, yy, spec=0.80):
    t = np.quantile(p1[yy == 0], spec)
    return float((p1[yy == 1] > t).mean())

def spec_at_sens(p1, yy, sens=0.90):
    t = np.quantile(p1[yy == 1], 1 - sens)
    return float((p1[yy == 0] < t).mean())

def metrics(p1, yy):
    pr = (p1 >= 0.5).astype(int)
    return dict(auroc=roc_auc_score(yy, p1), acc=(pr == yy).mean(),
                sens=(pr[yy == 1] == 1).mean(), spec=(pr[yy == 0] == 0).mean(),
                ece=ece1(p1, yy), sens_at_spec80=sens_at_spec(p1, yy, .80),
                spec_at_sens90=spec_at_sens(p1, yy, .90))
