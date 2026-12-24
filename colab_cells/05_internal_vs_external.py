# =============================================================================
#  INTERNAL VERSUS EXTERNAL PERFORMANCE PER COHORT  (Results: "Smaller
#  degradation is not better external discrimination"; Supplementary Table S3)
#
#  Pooled patient-aware five-fold cross-validation of the configuration that the
#  leakage-free search selected for each held-out cohort, so that internal
#  (out-of-fold) and external (LODO) AUROC can be compared on the same cohort.
#  Two of the three selected configurations were already evaluated in-
#  distribution in the earlier run (their out-of-fold files are reused); only
#  the EfficientNet-B1 configuration is trained here (5 folds x 5 seeds).
#
#  Run as one cell after the first cell in the same Colab runtime. Resumable.
#  (Comments edited for the public copy; the code is unchanged.)
# =============================================================================
import os, json, glob, time
import numpy as np, pandas as pd, torch
from scipy import stats

PER_FOLD_DIR = os.path.join(OUTPUT_DIR, "perfold_search")
NEW_NAME     = "EfficientNet-B1 (per-fold, in-dist)"
CELLS_PER_RUN = 3          # (seed) cells per session; each is 5 folds, ~6-9 min

perfold_configs = json.load(open(os.path.join(PER_FOLD_DIR, "perfold_configs.json")))
pub_mo = json.load(open(os.path.join(OUTPUT_DIR, "best_config_multiobjective.json")))["cfg"]
pub_ao = json.load(open(os.path.join(OUTPUT_DIR, "best_config_accuracy_only.json")))["cfg"]

def norm(c):  # compare configs regardless of int/float/str formatting
    return json.dumps({k: str(v) for k, v in sorted(c.items())})

# map every configuration we need -> where its out-of-fold predictions live
REGISTRY = {norm(pub_mo): "Proposed (adapter search)",
            norm(pub_ao): "Ablation (accuracy-only)"}

needed = {}
for coh, v in perfold_configs.items():
    for role in ("multi_objective", "accuracy_only"):
        k = norm(v[role])
        if k not in REGISTRY:
            needed[k] = v[role]
print(f"configs needing a NEW in-distribution run: {len(needed)}")
for k, c in needed.items(): print("   ", c)

# ---------------------------------------------------------------- run it ----
final_folds = patient_stratified_kfold(manifest, n_splits=FINAL_FOLDS, seed=SEED)
done_now = 0
for k, cfg in needed.items():
    for seed in SEEDS:
        f = os.path.join(PER_FOLD_DIR, f"oof_{_slug(NEW_NAME)}_{seed}.npz")
        if os.path.isfile(f):
            print(f"[oof] seed {seed}: already done"); continue
        if done_now >= CELLS_PER_RUN:
            print(f"\n[budget] re-run this cell to continue."); raise SystemExit
        _seed_everything(seed)
        print(f"\n=== [seed {seed}] in-distribution: {cfg['backbone']} "
              f"scales={cfg['n_scales']} adapter={cfg['adapter']} ===", flush=True)
        t0 = time.time()
        builder = (lambda c=cfg: build_from_config(c, pretrained=True))
        fm, oof = kfold_evaluate(builder, images_full, labels, final_folds,
                                 device=DEVICE, epochs=FINAL_EPOCHS,
                                 batch_size=BATCH_SIZE, return_oof=True)
        np.savez_compressed(f, **oof)
        print(f"   saved  [{(time.time()-t0)/60:.1f} min]")
        done_now += 1
    REGISTRY[k] = NEW_NAME

# ------------------------------------------------- assemble the new Table 9 --
def load_oof(name, seed):
    for d in (PER_FOLD_DIR, OUTPUT_DIR):
        f = os.path.join(d, f"oof_{_slug(name)}_{seed}.npz")
        if os.path.isfile(f):
            z = np.load(f); return {kk: z[kk] for kk in z.files}
    raise FileNotFoundError(f"oof for {name} seed {seed}")

lodo = pd.read_csv(os.path.join(PER_FOLD_DIR, "table_lodo_perfold_multiseed.csv"))
ds_all = manifest["dataset"].values
ROLE = {"Proposed (per-fold search)":   "multi_objective",
        "Ablation (per-fold acc-only)": "accuracy_only"}

rows = []
for model in lodo.model.unique():
    for seed in SEEDS:
        for coh in manifest["dataset"].unique():
            # which configuration was used for THIS cohort?
            if model in ROLE:
                src = REGISTRY[norm(perfold_configs[coh][ROLE[model]])]
            else:
                src = model                       # baselines: their own oof
            try:
                oof = load_oof(src, seed)
            except FileNotFoundError:
                continue
            sel = ds_all[oof["index"]] == coh
            lg = torch.from_numpy(oof["logit"][sel])
            lb = torch.from_numpy(oof["label"][sel])
            internal = discrimination_metrics(lg, lb)
            internal["ece"] = expected_calibration_error(lg, lb)
            ext = lodo[(lodo.model == model) & (lodo.seed == seed) &
                       (lodo.held_out_dataset == coh)]
            if ext.empty: continue
            ext = ext.iloc[0]
            rows.append({"model": model, "seed": seed, "cohort": coh,
                         "internal_acc": internal["accuracy"],
                         "external_acc": ext["accuracy"],
                         "acc_drop": internal["accuracy"] - ext["accuracy"],
                         "auroc_drop": internal["auroc"] - ext["auroc"],
                         "ece_increase": ext["ece"] - internal["ece"]})

rob = pd.DataFrame(rows)
rob.to_csv(os.path.join(PER_FOLD_DIR,
                        "table_per_cohort_robustness_perfold.csv"), index=False)
print(f"\n{'='*74}\nLEAKAGE-FREE PER-COHORT DEGRADATION  ({len(rob)} cells)\n{'='*74}")
print(rob.groupby("model")[["acc_drop","auroc_drop","ece_increase"]]
         .agg(["mean","std"]).round(4).to_string())
print("\n=== AUROC degradation by cohort ===")
print(rob.pivot_table(index="model", columns="cohort",
                      values="auroc_drop").round(4).to_string())

print("\n=== THE HEADLINE: Proposed vs ResNet-18, paired ===")
for m in ["acc_drop", "auroc_drop", "ece_increase"]:
    A = rob[rob.model=="Proposed (per-fold search)"].set_index(["seed","cohort"])[m]
    B = rob[rob.model=="ResNet-18 (pretrained)"].set_index(["seed","cohort"])[m]
    c = A.index.intersection(B.index)
    if len(c) < 2: continue
    d = (A.loc[c]-B.loc[c]).values
    t, p = stats.ttest_rel(A.loc[c], B.loc[c])
    h = stats.t.ppf(0.975, len(d)-1)*d.std(ddof=1)/len(d)**0.5
    flag = "SURVIVES Bonferroni" if p*21 < 0.05 else ""
    print(f"  {m:13s} {d.mean():+.4f} CI[{d.mean()-h:+.4f},{d.mean()+h:+.4f}] "
          f"p={p:.4f} adj={min(p*21,1):.3f} n={len(d)}  {flag}")
print("\n(published pooled-search value was auroc_drop -0.0178, p=0.0007)")
print("ALL DONE" if not needed or done_now == 0 else "re-run if any seed remains")
