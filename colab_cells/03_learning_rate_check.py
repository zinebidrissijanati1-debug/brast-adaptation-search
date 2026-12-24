# =============================================================================
#  FAIRNESS CHECK (Reviewer 2, point 2): same learning rate for every backbone
#
#  ConvNeXt-Tiny was trained at lr = 1e-4 because it collapsed at 3e-4.
#  To compare backbones fairly, this cell gives ResNet-18 and EfficientNet-B0
#  the same lr = 1e-4 under the identical protocol (_seed_everything once per
#  (model, seed), cohorts in manifest order, same calibration split).
#  Nothing else changes.
#
#  When all 30 runs are done it zips the 45 prediction files + 2 tables that
#  Claude needs and downloads the zip (a copy is also saved in OUTPUT_DIR).
#
#  Paste as ONE cell below cell 1 (the per-fold script), in the same runtime.
#  Resumable: if Colab disconnects, re-run cell 1, then this cell. ~35-40 min.
# =============================================================================
import os, time, glob, zipfile
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader

PER_FOLD_DIR = os.path.join(OUTPUT_DIR, "perfold_search")
LR           = 1e-4
MAX_MINUTES  = 60              # stops cleanly after this; re-run to continue
COHORTS      = manifest["dataset"].unique().tolist()
OUT_CSV      = os.path.join(PER_FOLD_DIR, "table_lodo_baselines_lr1e-4.csv")
CNX_CSV      = os.path.join(PER_FOLD_DIR, "table_lodo_convnext_plain.csv")
BUILDERS     = {"ResNet-18":       lambda: build_resnet18(pretrained=True),
                "EfficientNet-B0": lambda: build_efficientnet_b0(pretrained=True)}

rows = pd.read_csv(OUT_CSV).to_dict("records") if os.path.isfile(OUT_CSV) else []
done = {(r["base"], int(r["seed"])) for r in rows}
todo = [(b, s) for b in BUILDERS for s in SEEDS if (b, s) not in done]
for b, s in sorted(done, key=str):
    print(f"[{b}] seed {s}: already done")

t0 = time.time()
for base, seed in todo:
    if (time.time() - t0) / 60 > MAX_MINUTES:
        print("\n[budget] re-run this cell to continue."); break
    name = f"{base} (pretrained, lr={LR:g})"
    _seed_everything(seed)
    print(f"\n=== [seed {seed}] LODO: {name} ===", flush=True)
    new = []
    for held_out in COHORTS:
        t1 = time.time()
        tr_full = manifest.index[manifest["dataset"] != held_out].to_numpy()
        te      = manifest.index[manifest["dataset"] == held_out].to_numpy()
        tr, cal = _split_train_calib(tr_full, seed=42)
        model, temp = train_model(BUILDERS[base](), images_full, labels,
                                  tr, cal, DEVICE, epochs=FINAL_EPOCHS,
                                  lr=LR, batch_size=BATCH_SIZE)
        m = evaluate_model(model, images_full, labels, te, temp, DEVICE)
        ds = BreastUSDataset(images_full, labels, te, augment=False)
        lg, lb = get_logits_labels(model, DataLoader(ds, batch_size=64), DEVICE)
        np.savez_compressed(os.path.join(PER_FOLD_DIR,
            f"pred_{_slug(name)}_{seed}_{held_out}.npz"),
            logit=(lg / temp).numpy(), label=lb.numpy(), index=te)
        collapsed = (m["sensitivity_malignant"] in (0.0, 1.0) or
                     m["specificity_benign"] in (0.0, 1.0))
        row = {k: float(v) for k, v in m.items()}
        row.update({"model": name, "base": base, "lr": LR, "seed": seed,
                    "held_out_dataset": held_out, "collapsed": collapsed})
        new.append(row)
        print(f"    held_out={held_out}: auroc={m['auroc']:.4f} "
              f"sens={m['sensitivity_malignant']:.3f} "
              f"spec={m['specificity_benign']:.3f}"
              f"{'   <-- COLLAPSED' if collapsed else ''}  [{time.time()-t1:.0f}s]",
              flush=True)
        del model
        if DEVICE == "cuda": torch.cuda.empty_cache()
    rows += new                                   # only complete seeds are saved
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)

# ----------------------------------------------------------------- summary --
d = pd.read_csv(OUT_CSV) if os.path.isfile(OUT_CSV) else pd.DataFrame()
n_need = len(BUILDERS) * len(SEEDS) * len(COHORTS)
if len(d) < n_need:
    print(f"\n[not finished] {len(d)}/{n_need} runs. Re-run this cell.")
else:
    allr = d
    if os.path.isfile(CNX_CSV):
        cx = pd.read_csv(CNX_CSV)
        cx = cx[np.isclose(cx["lr"], LR)].assign(base="ConvNeXt-Tiny")
        allr = pd.concat([d, cx], ignore_index=True)
    print(f"\n=== lr = 1e-4, every fixed backbone: {len(allr)} runs, "
          f"{int(allr['collapsed'].astype(bool).sum())} collapsed ===")
    print(allr.groupby("base")[["accuracy", "auroc", "sensitivity_malignant",
                                "specificity_benign", "ece"]].mean().round(4).to_string())
    print("\nexternal AUROC by held-out cohort:")
    print(allr.pivot_table(index="base", columns="held_out_dataset",
                           values="auroc").round(4).to_string())
    print("\nfor reference, earlier runs at lr = 3e-4 (mean AUROC): "
          "ResNet-18 0.8392, EfficientNet-B0 0.8284, searched model 0.8425")

    files_ = sorted(glob.glob(os.path.join(PER_FOLD_DIR, "pred_*__lr_0_0001_*.npz")))
    files_ += [f for f in (OUT_CSV, CNX_CSV) if os.path.isfile(f)]
    zpath = os.path.join(OUTPUT_DIR, "for_claude_lr_check.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files_:
            z.write(f, os.path.basename(f))
    print(f"\n[zip] {len(files_)} files (expected 47) -> {zpath}")
    try:
        from google.colab import files
        files.download(zpath)
    except Exception:
        print("Automatic download failed - get the zip from Drive at the path above.")
