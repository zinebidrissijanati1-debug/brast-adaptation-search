# =============================================================================
#  REVIEWER 2, POINT 2 - standard pretrained ConvNeXt-Tiny baseline, done right
#
#  Pilot finding (identical settings, lr = 3e-4): 3 of 9 runs COLLAPSED to an
#  all-benign predictor (sensitivity 0, specificity 1), and even the surviving
#  runs were unstable. Those numbers must not be reported as "ConvNeXt
#  performance" - they are an optimisation failure.
#
#  This cell reruns it under the MAIN LODO protocol (same seeding discipline as
#  Table 7: _seed_everything once per (model, seed), cohorts looped in manifest
#  order) changing ONLY the learning rate. Predictions are saved next to the
#  other models' so every paired / ensemble analysis can include it.
#
#  Paste as ONE cell at the bottom of the per-fold notebook. Resumable.
#  ~40 min per learning rate (5 seeds x 3 held-out cohorts).
# =============================================================================
import os, time, json
import numpy as np, pandas as pd, torch, timm
from torch.utils.data import DataLoader

PER_FOLD_DIR = os.path.join(OUTPUT_DIR, "perfold_search")
LRS          = [1e-4]          # add 5e-5 if 1e-4 still shows any collapse
CELLS_PER_RUN = 3              # (lr, seed) cells per session, ~8 min each
COHORTS      = manifest["dataset"].unique().tolist()
OUT_CSV      = os.path.join(PER_FOLD_DIR, "table_lodo_convnext_plain.csv")

def build_convnext_plain():
    # timm's standard ConvNeXt-Tiny: its own head, full fine-tuning,
    # no freezing, no adapter, no search choices
    return timm.create_model("convnext_tiny", pretrained=True, num_classes=2)

rows = pd.read_csv(OUT_CSV).to_dict("records") if os.path.isfile(OUT_CSV) else []
done = {(r["lr"], int(r["seed"])) for r in rows}
n_now, t0 = 0, time.time()
for lr in LRS:
    name = f"ConvNeXt-Tiny (pretrained, lr={lr:g})"
    for seed in SEEDS:
        if (lr, seed) in done:
            print(f"[convnext] lr={lr:g} seed {seed}: already done"); continue
        if n_now >= CELLS_PER_RUN:
            print("\n[budget] re-run this cell to continue."); break
        _seed_everything(seed)
        print(f"\n=== [seed {seed}] LODO: {name} ===", flush=True)
        for held_out in COHORTS:
            t1 = time.time()
            tr_full = manifest.index[manifest["dataset"] != held_out].to_numpy()
            te      = manifest.index[manifest["dataset"] == held_out].to_numpy()
            tr, cal = _split_train_calib(tr_full, seed=42)
            model, temp = train_model(build_convnext_plain(), images_full, labels,
                                      tr, cal, DEVICE, epochs=FINAL_EPOCHS,
                                      lr=lr, batch_size=BATCH_SIZE)
            m = evaluate_model(model, images_full, labels, te, temp, DEVICE)
            ds = BreastUSDataset(images_full, labels, te, augment=False)
            lg, lb = get_logits_labels(model, DataLoader(ds, batch_size=64), DEVICE)
            np.savez_compressed(os.path.join(PER_FOLD_DIR,
                f"pred_{_slug(name)}_{seed}_{held_out}.npz"),
                logit=(lg / temp).numpy(), label=lb.numpy(), index=te)
            collapsed = (m["sensitivity_malignant"] in (0.0, 1.0) or
                         m["specificity_benign"] in (0.0, 1.0))
            row = {k: float(v) for k, v in m.items()}
            row.update({"model": name, "lr": lr, "seed": seed,
                        "held_out_dataset": held_out, "collapsed": collapsed})
            rows.append(row)
            print(f"    held_out={held_out}: auroc={m['auroc']:.4f} "
                  f"sens={m['sensitivity_malignant']:.3f} "
                  f"spec={m['specificity_benign']:.3f}"
                  f"{'   <-- COLLAPSED' if collapsed else ''}  [{time.time()-t1:.0f}s]",
                  flush=True)
            del model
            if DEVICE == "cuda": torch.cuda.empty_cache()
        pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
        n_now += 1

d = pd.read_csv(OUT_CSV)
print(f"\n=== ConvNeXt-Tiny baseline: {len(d)} runs, "
      f"{int(d.collapsed.sum())} collapsed ===")
print(d.groupby(["lr", "seed"])[["accuracy", "auroc", "sensitivity_malignant", "ece"]]
       .mean().groupby("lr").agg(["mean", "std"]).round(4).to_string())
print("\nby held-out cohort (AUROC):")
print(d.pivot_table(index="lr", columns="held_out_dataset", values="auroc").round(4).to_string())
print("\nfor reference, Table 7 ResNet-18: AUROC 0.8438, accuracy 0.7824")
