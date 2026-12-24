# =============================================================================
#  SELECTION-SIGNAL PILOT  (Results: "Why the search cannot select for transfer";
#  Fig. 3; Supplementary Tables S2 and S4)
#
#  For each held-out cohort, every Stage-B finalist of the leakage-free search
#  is (i) trained on the two training cohorts and tested once on the held-out
#  cohort, and (ii) trained on one training cohort and validated on the other,
#  in both directions (leave-one-domain-out validation). This tells whether the
#  in-distribution or the cross-cohort score predicts transfer to the held-out
#  cohort. One training run per finalist. Output: pilot_runs.json.
#
#  Run as one cell after the first cell (01_perfold_leakage_free_search.py) in
#  the same Colab runtime. Resumable. About 2 GPU-hours on a T4.
#  (Comments edited for the public copy; the code is unchanged.)
# =============================================================================
import os, json, time
import numpy as np, pandas as pd, torch, timm
from torch.utils.data import DataLoader
from scipy.stats import spearmanr

PER_FOLD_DIR   = os.path.join(OUTPUT_DIR, "perfold_search")
PILOT_DIR      = os.path.join(OUTPUT_DIR, "xc_pilot")
os.makedirs(PILOT_DIR, exist_ok=True)
LOG            = os.path.join(PILOT_DIR, "pilot_runs.json")
PILOT_SEED     = 42
BASELINE_SEEDS = [42, 1337, 2024]      # for equal-budget ensemble comparisons
MAX_MINUTES    = 75                    # stop cleanly after this; re-run to resume
COHORTS        = manifest["dataset"].unique().tolist()

runs = json.load(open(LOG)) if os.path.isfile(LOG) else {}
def key(*a): return "|".join(str(x) for x in a)
def save(): json.dump(runs, open(LOG, "w"), indent=1)

def build_convnext_plain():
    # Reviewer 2 point 2: a STANDARD pretrained ConvNeXt-Tiny under identical
    # training settings - timm's own head, full fine-tuning, no search choices.
    return timm.create_model("convnext_tiny", pretrained=True, num_classes=2)

def fit_eval(builder, train_idx, test_idx, seed, pred_path=None):
    _seed_everything(seed)
    tr, cal = _split_train_calib(train_idx, seed=42)
    model, temp = train_model(builder(), images_full, labels, tr, cal, DEVICE,
                              epochs=FINAL_EPOCHS, batch_size=BATCH_SIZE)
    m = evaluate_model(model, images_full, labels, test_idx, temp, DEVICE)
    if pred_path:
        ds = BreastUSDataset(images_full, labels, test_idx, augment=False)
        lg, lb = get_logits_labels(model, DataLoader(ds, batch_size=64), DEVICE)
        np.savez_compressed(pred_path, logit=(lg / temp).numpy(), label=lb.numpy(),
                            index=test_idx)
    del model
    if DEVICE == "cuda": torch.cuda.empty_cache()
    return {k: float(v) for k, v in m.items()}

def idx_of(c): return manifest.index[manifest["dataset"] == c].to_numpy()

# ---------------------------------------------------------------- jobs -------
jobs = []
for D in COHORTS:
    A, B = [c for c in COHORTS if c != D]
    pool = json.load(open(os.path.join(PER_FOLD_DIR, f"stageB_{D}.json")))
    for j, r in enumerate(pool):
        cfg = r["cfg"]; b = (lambda c=cfg: build_from_config(c, pretrained=True))
        # inner cross-cohort proxy: A -> B and B -> A  (held-out D never touched)
        jobs.append((key(D, j, "xc", A, B), b, idx_of(A), idx_of(B), PILOT_SEED, None))
        jobs.append((key(D, j, "xc", B, A), b, idx_of(B), idx_of(A), PILOT_SEED, None))
        # external: train on A+B, test on D (evaluation only, never used to select)
        jobs.append((key(D, j, "ext"), b, np.concatenate([idx_of(A), idx_of(B)]),
                     idx_of(D), PILOT_SEED, os.path.join(PILOT_DIR, f"pred_cfg{j}_{D}.npz")))
    for s in BASELINE_SEEDS:
        for nm, bld in (("resnet18", lambda: build_resnet18(pretrained=True)),
                        ("convnext_plain", build_convnext_plain)):
            jobs.append((key(D, nm, s), bld, np.concatenate([idx_of(A), idx_of(B)]),
                         idx_of(D), s, os.path.join(PILOT_DIR, f"pred_{nm}_{s}_{D}.npz")))

todo = [j for j in jobs if j[0] not in runs]
print(f"[pilot] {len(jobs) - len(todo)}/{len(jobs)} trainings already done")
t0 = time.time()
for k_, b, tr, te, s, pp in todo:
    if (time.time() - t0) / 60 > MAX_MINUTES:
        print(f"\n[budget] {MAX_MINUTES} min reached. Re-run this cell to continue.")
        break
    t1 = time.time()
    runs[k_] = fit_eval(b, tr, te, s, pp); save()
    print(f"  {k_:42s} auroc={runs[k_]['auroc']:.4f}  [{time.time()-t1:.0f}s]", flush=True)

# ------------------------------------------------------------- analysis ------
if all(j[0] in runs for j in jobs):
    print(f"\n{'='*76}\nPILOT COMPLETE\n{'='*76}")
    def prob(path):
        z = np.load(path); lg = z["logit"]; e = np.exp(lg - lg.max(1, keepdims=True))
        return (e / e.sum(1, keepdims=True))[:, 1], z["label"]
    from sklearn.metrics import roc_auc_score
    rows, allpts = [], []
    for D in COHORTS:
        A, B = [c for c in COHORTS if c != D]
        pool = json.load(open(os.path.join(PER_FOLD_DIR, f"stageB_{D}.json")))
        iid = [r["fold_summary"]["auroc_mean"] for r in pool]
        mo  = [r.get("mo_normalized", np.nan) for r in pool]
        xc  = [(runs[key(D, j, "xc", A, B)]["auroc"] + runs[key(D, j, "xc", B, A)]["auroc"]) / 2
               for j in range(len(pool))]
        ext = [runs[key(D, j, "ext")]["auroc"] for j in range(len(pool))]
        allpts += [(D, i, x, e) for i, x, e in zip(iid, xc, ext)]
        P = [prob(os.path.join(PILOT_DIR, f"pred_cfg{j}_{D}.npz")) for j in range(len(pool))]
        y = P[0][1]
        def ens(ix): return roc_auc_score(y, np.mean([P[i][0] for i in ix], 0))
        top = lambda s, k: list(np.argsort(s)[::-1][:k])
        base = {nm: [prob(os.path.join(PILOT_DIR, f"pred_{nm}_{s}_{D}.npz"))[0]
                     for s in BASELINE_SEEDS] for nm in ("resnet18", "convnext_plain")}
        rows.append({
            "held_out": D,
            "rho_IID_vs_ext": spearmanr(iid, ext)[0],
            "rho_XC_vs_ext":  spearmanr(xc, ext)[0],
            "pick_IID":  ext[int(np.argmax(iid))],
            "pick_MO":   ext[int(np.nanargmax(mo))],
            "pick_XC":   ext[int(np.argmax(xc))],
            "pool_mean": float(np.mean(ext)),
            "oracle":    float(np.max(ext)),
            "ens3_MO":   ens(top(np.nan_to_num(mo, nan=-1), 3)),
            "ens3_XC":   ens(top(xc, 3)),
            "resnet18_x1": float(np.mean([roc_auc_score(y, p) for p in base["resnet18"]])),
            "resnet18_x3": roc_auc_score(y, np.mean(base["resnet18"], 0)),
            "convnext_x1": float(np.mean([roc_auc_score(y, p) for p in base["convnext_plain"]])),
            "convnext_x3": roc_auc_score(y, np.mean(base["convnext_plain"], 0)),
        })
    df = pd.DataFrame(rows).set_index("held_out")
    df.loc["MEAN"] = df.mean()
    df.to_csv(os.path.join(PILOT_DIR, "table_xc_pilot.csv"))
    print("\n--- does the selection signal predict transfer? (Spearman over 6 configs) ---")
    print(df[["rho_IID_vs_ext", "rho_XC_vs_ext"]].round(2).to_string())
    a = pd.DataFrame(allpts, columns=["D", "iid", "xc", "ext"])
    a["ext_r"] = a.groupby("D").ext.rank(); a["iid_r"] = a.groupby("D").iid.rank(); a["xc_r"] = a.groupby("D").xc.rank()
    print(f"  pooled within-fold ranks (18 points): rho_IID={spearmanr(a.iid_r, a.ext_r)[0]:+.2f}  "
          f"rho_XC={spearmanr(a.xc_r, a.ext_r)[0]:+.2f}")
    print("\n--- external AUROC of each selection rule (single model) ---")
    print(df[["pick_IID", "pick_MO", "pick_XC", "pool_mean", "oracle",
              "resnet18_x1", "convnext_x1"]].round(4).to_string())
    print("\n--- equal-budget 3-network ensembles ---")
    print(df[["ens3_MO", "ens3_XC", "resnet18_x3", "convnext_x3"]].round(4).to_string())
    print(f"\nSaved to {PILOT_DIR}. Send table_xc_pilot.csv and pilot_runs.json.")
