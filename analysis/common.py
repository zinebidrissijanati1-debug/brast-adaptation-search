import numpy as np, os, json
from sklearn.metrics import roc_auc_score

SEEDS  = [42, 1337, 2024, 7, 2718]
COH    = ['BUSBRA', 'BUSI_WHU', 'BUSI']
MOD    = {'P': 'proposed__per_fold_search',      # leakage-free searched config
          'A': 'ablation__per_fold_acc_only',
          'R': 'resnet_18__pretrained',
          'E': 'efficientnet_b0__pretrained'}

def softmax(lg):
    e = np.exp(lg - lg.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)

def load_lodo(root):
    """prob[m][c] -> array (5 seeds, n, 2); y[c] -> labels; idx[c] -> manifest idx"""
    prob, y, idx = {}, {}, {}
    for m, sl in MOD.items():
        prob[m] = {}
        for c in COH:
            arr = []
            for s in SEEDS:
                z = np.load(os.path.join(root, 'perfold_search', f'pred_{sl}_{s}_{c}.npz'))
                arr.append(softmax(z['logit'])); y[c] = z['label']; idx[c] = z['index']
            prob[m][c] = np.stack(arr)
    return prob, y, idx

def ece(p, y, nb=15):
    conf = p.max(1); pred = p.argmax(1); acc = (pred == y).astype(float)
    b = np.linspace(0, 1, nb + 1); e = 0.0
    for i in range(nb):
        m = (conf > b[i]) & (conf <= b[i + 1])
        if m.any(): e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return e

def mets(p, y, thr=0.5):
    pr = (p[:, 1] >= thr).astype(int)
    return dict(acc=(pr == y).mean(), auroc=roc_auc_score(y, p[:, 1]),
                sens=(pr[y == 1] == 1).mean(), spec=(pr[y == 0] == 0).mean(),
                ece=ece(p, y))
