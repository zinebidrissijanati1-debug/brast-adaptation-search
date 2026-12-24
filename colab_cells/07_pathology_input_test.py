# =============================================================================
#  PATHOLOGY-AWARE INPUT TEST  (plain ConvNeXt-Tiny, leakage-free LODO)
#
#  Question: does an input pipeline that keeps the lesion signs radiologists
#  read (BI-RADS orientation and shape, posterior acoustic features) improve
#  external AUROC over plain ConvNeXt-Tiny?
#
#  Three arms. Everything else is identical: ConvNeXt-Tiny (ImageNet), lr 1e-4,
#  15 epochs, AdamW + cosine, class-weighted loss, temperature scaling, the
#  same 5 seeds, the same leave-one-cohort-out splits and calibration split.
#    control       today's pipeline, re-run here as the same-session reference:
#                  lesion box + 10% margin STRETCHED to a square; flips and
#                  90/180/270-degree rotations
#    pa_input      pathology-aware input: the lesion box is PADDED to a square
#                  (never stretched, so orientation and shape survive), with one
#                  lesion height of tissue BELOW the lesion (posterior shadowing
#                  or enhancement) and 20% at the top and sides (margins,
#                  surrounding tissue); left-right flips only, no rotations,
#                  because in ultrasound "down" means deeper tissue.
#                  Trade-off: more context leaves fewer pixels for the lesion.
#    pa_input_acq  pa_input + scanner-style augmentation (random blur or
#                  sharpening, contrast/gamma, speckle-like noise), because the
#                  three cohorts differ mainly in sharpness and contrast
#
#  The design and the analysis are fixed in analysis_plan.json, written before
#  the first training. Every arm is reported, whatever the result.
#
#  HOW TO RUN: Runtime > Change runtime type > T4 GPU. Run cell 1 (the
#  per-fold script) first, then paste this as ONE new cell below it and run it.
#  About 2.5 hours in total. Resumable: if Colab stops, run cell 1 again,
#  then this cell; it continues where it stopped. When it prints "ALL DONE"
#  it downloads pathology_input_test.zip -- send that zip to Claude.
#
#  TWO CHECKS TO LOOK AT EARLY:
#   1. "example crops" (after ~5 min): in each "after" picture the whole lesion
#      should be visible, not stretched, with tissue under it. If not, stop.
#   2. "reproduction check" (after ~15 min): the control arm must use the same
#      test images as the saved baseline; AUROC differences up to ~0.02 are
#      normal GPU noise.
# =============================================================================
import os, json, time, zipfile, hashlib, datetime
from contextlib import contextmanager
import numpy as np, pandas as pd, torch, timm, cv2
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

# ------------------------------- settings ------------------------------------
LR           = 1e-4      # plain ConvNeXt-Tiny learning rate (3e-4 collapsed)
MAX_MINUTES  = 170       # stop cleanly after this many minutes; re-run to continue
UNIT_MINUTES = 13        # one unit = (arm, seed) = 3 trainings, about 8-12 min;
                         # a unit only starts if this much time is left
MAX_UNITS_PER_SESSION = None   # None = no limit; e.g. 3 = do 3 units, then stop
REQUIRE_GPU  = True
# pathology-aware box, as fractions of the lesion's own height / width
SIDE_MARGIN, TOP_MARGIN, BELOW = 0.20, 0.20, 1.00
# -----------------------------------------------------------------------------

T_START = time.time()


def minutes():
    return (time.time() - T_START) / 60


# ---- 0. checks: cell 1 must have run in this runtime, on a GPU ---------------
_needed = ["manifest", "labels", "images_full", "train_model", "evaluate_model",
           "get_logits_labels", "BreastUSDataset", "_split_train_calib",
           "_seed_everything", "_largest_component_bbox", "OUTPUT_DIR", "DEVICE",
           "SEEDS", "FINAL_EPOCHS", "BATCH_SIZE", "OUT_SIZE", "IMAGENET_MEAN",
           "IMAGENET_STD"]
_missing = [n for n in _needed if n not in globals()]
if _missing:
    raise RuntimeError("Run cell 1 (the per-fold script) first, in this same runtime. "
                       f"Missing: {_missing}")
if REQUIRE_GPU and DEVICE != "cuda":
    raise RuntimeError("No GPU. Runtime > Change runtime type > T4 GPU, then run "
                       "cell 1 and this cell again.")
if "BreastUSDataset" not in train_model.__code__.co_names:
    raise RuntimeError("train_model() in cell 1 does not use BreastUSDataset - "
                       "this cell needs the per-fold script as Claude sent it.")

# train_model() builds its training and calibration datasets through the global
# name BreastUSDataset. To change ONLY the augmentation, that name is pointed at
# a subclass for the duration of one training and then restored, so every arm
# runs through exactly the same training loop as all earlier models.
_G = train_model.__globals__
_base_cls = _G["BreastUSDataset"]
if getattr(_base_cls, "_pathology_aware", False):     # left over from a stopped run
    _base_cls = _base_cls._base
    _G["BreastUSDataset"] = _base_cls


@contextmanager
def training_dataset(cls):
    old = _G["BreastUSDataset"]
    _G["BreastUSDataset"] = cls
    try:
        yield
    finally:
        _G["BreastUSDataset"] = old


def acquisition_augment(img):
    """Scanner-style changes to a float32 image in [0, 1], each with p = 0.5."""
    if np.random.rand() < 0.5:                      # sharpness: blur or sharpen
        if np.random.rand() < 0.5:
            img = cv2.GaussianBlur(img, (0, 0), np.random.uniform(0.4, 1.2))
        else:
            img = img + np.random.uniform(0.3, 1.0) * (img - cv2.GaussianBlur(img, (0, 0), 1.0))
    if np.random.rand() < 0.5:                      # contrast: gamma, then gain
        img = np.clip(img, 0.0, 1.0) ** np.exp(np.random.uniform(np.log(0.7), np.log(1.4)))
        img = img * np.random.uniform(0.85, 1.15)
    if np.random.rand() < 0.5:                      # speckle-like multiplicative noise
        img = img * (1.0 + np.random.uniform(0.03, 0.10) * np.random.randn(*img.shape))
    return np.clip(img, 0.0, 1.0).astype(np.float32)


class PathologyAwareDataset(_base_cls):
    """BreastUSDataset with one change to TRAINING augmentation: left-right flips
    only, no 90/180/270-degree rotations. Evaluation is unchanged."""
    _pathology_aware, _base, acquisition = True, _base_cls, False

    def __getitem__(self, i):
        if not self.augment:
            return super().__getitem__(i)
        j = self.indices[i]
        img = self.images[j].astype(np.float32) / 255.0
        if np.random.rand() < 0.5:
            img = img[:, ::-1].copy()
        if self.acquisition:
            img = acquisition_augment(img)
        img = np.stack([img, img, img], axis=0)
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(img).float(), int(self.labels[j])


class PathologyAwareAcqDataset(PathologyAwareDataset):
    acquisition = True


ARMS = ["control", "pa_input", "pa_input_acq"]
ARM_DATASET = {"control": _base_cls, "pa_input": PathologyAwareDataset,
               "pa_input_acq": PathologyAwareAcqDataset}
ARM_CROP = {"control": "original", "pa_input": "pathology", "pa_input_acq": "pathology"}

PER_FOLD_DIR = os.path.join(OUTPUT_DIR, "perfold_search")
RES = os.path.join(PER_FOLD_DIR, "pathology_input_test")
os.makedirs(RES, exist_ok=True)
COHORTS = manifest["dataset"].unique().tolist()
RESULTS_CSV = os.path.join(RES, "results.csv")
PLAN_JSON = os.path.join(RES, "analysis_plan.json")
BOXES_CSV = os.path.join(RES, "lesion_boxes.csv")
CACHE_PA = os.path.join(OUTPUT_DIR, f"roi_cache_pathology_{OUT_SIZE}.npz")
OLD_BASELINE = "convnext_tiny__pretrained__lr_0_0001"     # saved earlier, 5 seeds

# ---- 1. the plan, fixed before the first training ----------------------------
PLAN = {
    "question": ("Does a pathology-aware input pipeline improve the external AUROC of "
                 "plain ConvNeXt-Tiny under leakage-free leave-one-cohort-out testing?"),
    "arms": {
        "control": "lesion box + 10% margin stretched to a square; augmentation: "
                   "left-right flip p=0.5 and 90/180/270-degree rotation p=0.3 (as before)",
        "pa_input": f"lesion box + {SIDE_MARGIN:.0%} at the sides, {TOP_MARGIN:.0%} at the top "
                    f"and {BELOW:.0%} of the lesion height below, zero-padded (not stretched) "
                    "to a square; augmentation: left-right flip p=0.5 only",
        "pa_input_acq": "pa_input + scanner-style augmentation, each p=0.5: Gaussian blur "
                        "(sigma 0.4-1.2 px) or unsharp masking (amount 0.3-1.0); gamma "
                        "0.7-1.4 (log-uniform) then gain 0.85-1.15; multiplicative "
                        "Gaussian noise (sd 0.03-0.10)"},
    "fixed": {"model": "timm convnext_tiny, ImageNet-pretrained, full fine-tuning",
              "lr": LR, "epochs": int(FINAL_EPOCHS), "batch_size": int(BATCH_SIZE),
              "input_px": int(OUT_SIZE), "seeds": [int(s) for s in SEEDS],
              "split": "leave-one-cohort-out; 15% of training images for temperature "
                       "scaling (same split as all earlier models)"},
    "primary_comparison": ("pa_input minus control: external AUROC averaged over the three "
                           "held-out cohorts, single models, two-level bootstrap (seeds x "
                           "images, 2000 replicates), two-sided, Holm-corrected over the two "
                           "comparisons with control. If the control arm is incomplete, the "
                           "saved plain ConvNeXt-Tiny predictions (same protocol) are used."),
    "secondary_comparisons": ("pa_input_acq minus control (in the same Holm family). "
                              "Exploratory: pa_input_acq minus pa_input, 5-seed ensembles, "
                              "per-cohort AUROC, ECE, sensitivity, specificity."),
    "reporting": "All arms are reported whatever the outcome; nothing is tuned on a held-out cohort.",
}
_plan_hash = hashlib.md5(json.dumps(PLAN, sort_keys=True).encode()).hexdigest()
if os.path.isfile(PLAN_JSON):
    with open(PLAN_JSON) as f:
        _saved = json.load(f)
    if _saved.get("plan_hash") != _plan_hash:
        raise RuntimeError("These settings differ from analysis_plan.json, which was fixed "
                           "before the first training. Undo the change, or ask Claude.")
    print(f"[plan] fixed on {_saved['written_before_first_training']} (unchanged)")
else:
    _saved = {"written_before_first_training":
              datetime.datetime.now().isoformat(timespec="minutes"),
              "plan_hash": _plan_hash, **PLAN}
    with open(PLAN_JSON + ".tmp", "w") as f:
        json.dump(_saved, f, indent=1)
    os.replace(PLAN_JSON + ".tmp", PLAN_JSON)
    print(f"[plan] written to {PLAN_JSON}")


# ---- 2. pathology-aware crops (one pass over Drive, then cached) -------------
def pathology_crop(img, mask):
    """Lesion box widened by SIDE/TOP margins and BELOW x lesion height of tissue
    under it, zero-padded (never stretched) to a square, resized to OUT_SIZE."""
    H, W = img.shape[:2]
    has_lesion = mask is not None and bool((mask > 0).any())
    if has_lesion:
        x0, y0, x1, y1 = _largest_component_bbox(mask, margin_frac=0.0)
        bw, bh = x1 - x0, y1 - y0
        X0 = max(0, int(round(x0 - SIDE_MARGIN * bw)))
        X1 = min(W, int(round(x1 + SIDE_MARGIN * bw)))
        Y0 = max(0, int(round(y0 - TOP_MARGIN * bh)))
        Y1 = min(H, int(round(y1 + BELOW * bh)))
    else:                                    # no lesion mask: whole image, padded
        x0, y0, x1, y1, X0, Y0, X1, Y1 = 0, 0, W, H, 0, 0, W, H
        bw, bh = W, H
    crop = img[Y0:Y1, X0:X1]
    side = max(crop.shape[0], crop.shape[1])
    canvas = np.zeros((side, side), dtype=np.uint8)
    oy, ox = (side - crop.shape[0]) // 2, (side - crop.shape[1]) // 2
    canvas[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    out = cv2.resize(canvas, (OUT_SIZE, OUT_SIZE), interpolation=cv2.INTER_AREA)
    info = {"img_h": H, "img_w": W, "has_lesion": has_lesion,
            "lesion_x0": x0, "lesion_y0": y0, "lesion_x1": x1, "lesion_y1": y1,
            "lesion_h_over_w": bh / bw,
            "crop_x0": X0, "crop_y0": Y0, "crop_x1": X1, "crop_y1": Y1,
            "below_fraction_kept": (Y1 - y1) / (BELOW * bh) if (has_lesion and BELOW > 0) else float("nan")}
    return out, info


def build_pathology_cache():
    sig = hashlib.md5(("|".join(manifest["image_path"].tolist())
                       + f"|{OUT_SIZE}|{SIDE_MARGIN}|{TOP_MARGIN}|{BELOW}|v1").encode()).hexdigest()
    if os.path.isfile(CACHE_PA) and os.path.isfile(BOXES_CSV):
        try:
            blob = np.load(CACHE_PA, allow_pickle=False)
            if str(blob["signature"]) == sig:
                print(f"[cache] reusing {CACHE_PA}")
                return blob["images"], pd.read_csv(BOXES_CSV)
            print("[cache] saved pathology-aware cache does not match -> rebuilding")
        except Exception as e:
            print(f"[cache] could not read {CACHE_PA} ({e}) -> rebuilding")
    n = len(manifest)
    out = np.zeros((n, OUT_SIZE, OUT_SIZE), dtype=np.uint8)
    rows, t0 = [], time.time()
    print(f"[cache] building pathology-aware crops for {n} images (one pass over Drive) ...",
          flush=True)
    for i in range(n):
        r = manifest.iloc[i]
        img = cv2.imread(r["image_path"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(r["image_path"])
        mask = (cv2.imread(r["mask_path"], cv2.IMREAD_GRAYSCALE)
                if isinstance(r["mask_path"], str) else None)
        if mask is not None and mask.shape[:2] != img.shape[:2]:
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]),
                              interpolation=cv2.INTER_NEAREST)
        out[i], info = pathology_crop(img, mask)
        rows.append({"index": i, "dataset": r["dataset"], "label": int(r["label"]), **info})
        if (i + 1) % 500 == 0:
            print(f"    {i+1}/{n} [{time.time()-t0:.0f}s]", flush=True)
    boxes = pd.DataFrame(rows)
    try:
        np.savez_compressed(CACHE_PA, images=out, signature=sig)
    except Exception as e:
        print(f"[cache] could not save ({e}) - continuing in RAM only")
    boxes.to_csv(BOXES_CSV, index=False)
    print(f"[cache] done in {time.time()-t0:.0f}s")
    return out, boxes


images_pa, lesion_boxes = build_pathology_cache()
assert images_pa.shape == images_full.shape, (images_pa.shape, images_full.shape)
assert lesion_boxes["index"].tolist() == list(range(len(manifest)))
_n_nomask = int((~lesion_boxes["has_lesion"].astype(bool)).sum())
if _n_nomask:
    print(f"[cache] {_n_nomask} image(s) without a lesion mask -> whole image used "
          "(the original pipeline does the same)")


def orientation_check():
    """Descriptive only: does lesion orientation (height/width of the lesion box,
    the BI-RADS 'taller-than-wide' sign) separate malignant from benign in every
    cohort? The stretched crops of the original pipeline cannot show it."""
    rows = []
    for h in COHORTS:
        d = lesion_boxes[(lesion_boxes["dataset"] == h) & lesion_boxes["has_lesion"].astype(bool)]
        try:
            auc = roc_auc_score(d["label"], d["lesion_h_over_w"])
        except ValueError:
            auc = float("nan")
        rows.append({"cohort": h, "n": len(d),
                     "AUROC of height/width": auc,
                     "taller-than-wide, malignant": (d.loc[d["label"] == 1, "lesion_h_over_w"] > 1).mean(),
                     "taller-than-wide, benign": (d.loc[d["label"] == 0, "lesion_h_over_w"] > 1).mean(),
                     "tissue below kept (median)": d["below_fraction_kept"].median()})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(RES, "lesion_orientation.csv"), index=False)
    print("\n=== lesion orientation by cohort (descriptive) ===")
    print(t.round(3).to_string(index=False))


def save_examples():
    path = os.path.join(RES, "example_crops.png")
    if os.path.isfile(path):
        return
    rs = np.random.RandomState(0)
    picks = []
    for h in COHORTS:
        for lab in (0, 1):
            idx = lesion_boxes.loc[(lesion_boxes["dataset"] == h) & (lesion_boxes["label"] == lab),
                                   "index"].to_numpy()
            picks += [(h, lab, int(j)) for j in rs.choice(idx, size=min(2, len(idx)), replace=False)]
    ncol = 4
    nrow = int(np.ceil(len(picks) / 2))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.4 * ncol, 2.6 * nrow), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for k, (h, lab, j) in enumerate(picks):
        r, c = k // 2, (k % 2) * 2
        ratio = lesion_boxes.loc[j, "lesion_h_over_w"]
        name = "malignant" if lab == 1 else "benign"
        axes[r, c].imshow(images_full[j], cmap="gray", vmin=0, vmax=255)
        axes[r, c].set_title(f"{h} {name}\nbefore (stretched)", fontsize=8)
        axes[r, c + 1].imshow(images_pa[j], cmap="gray", vmin=0, vmax=255)
        axes[r, c + 1].set_title(f"after (h/w = {ratio:.2f})", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    print(f"\n[check] example crops saved to {path} - have a look below: "
          "'after' should show the whole lesion, unstretched, with tissue under it")
    plt.show()
    plt.close(fig)


orientation_check()
save_examples()


# ---- 3. training ---------------------------------------------------------------
def build_convnext_plain():
    # identical to the plain ConvNeXt-Tiny baseline: timm's own head, full fine-tuning
    return timm.create_model("convnext_tiny", pretrained=True, num_classes=2)


def pred_path(arm, seed, held_out):
    return os.path.join(RES, f"pred_{arm}_{seed}_{held_out}.npz")


def run_unit(arm, seed):
    """Same discipline as the plain ConvNeXt baseline: seed once per (arm, seed),
    held-out cohorts in manifest order, calibration split seed 42."""
    imgs = images_full if ARM_CROP[arm] == "original" else images_pa
    _seed_everything(seed)
    new = []
    for held_out in COHORTS:
        t1 = time.time()
        tr_full = manifest.index[manifest["dataset"] != held_out].to_numpy()
        te = manifest.index[manifest["dataset"] == held_out].to_numpy()
        tr, cal = _split_train_calib(tr_full, seed=42)
        with training_dataset(ARM_DATASET[arm]):
            model, temp = train_model(build_convnext_plain(), imgs, labels, tr, cal, DEVICE,
                                      epochs=FINAL_EPOCHS, lr=LR, batch_size=BATCH_SIZE)
        m = evaluate_model(model, imgs, labels, te, temp, DEVICE)
        ds = _base_cls(imgs, labels, te, augment=False)
        lg, lb = get_logits_labels(model, DataLoader(ds, batch_size=64), DEVICE)
        np.savez_compressed(pred_path(arm, seed, held_out),
                            logit=(lg / temp).numpy(), label=lb.numpy(), index=te)
        collapsed = (m["sensitivity_malignant"] in (0.0, 1.0) or
                     m["specificity_benign"] in (0.0, 1.0))
        row = {k: float(v) for k, v in m.items()}
        row.update({"arm": arm, "seed": int(seed), "held_out": held_out,
                    "temperature": float(temp), "collapsed": bool(collapsed),
                    "minutes": (time.time() - t1) / 60})
        new.append(row)
        print(f"    {arm:13s} seed {seed:>4}  held out {held_out:8s}: "
              f"auroc={m['auroc']:.4f} sens={m['sensitivity_malignant']:.3f} "
              f"spec={m['specificity_benign']:.3f}"
              f"{'   <-- COLLAPSED' if collapsed else ''}  [{time.time()-t1:.0f}s]", flush=True)
        del model
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    return new


def load_results():
    return pd.read_csv(RESULTS_CSV) if os.path.isfile(RESULTS_CSV) else pd.DataFrame()


def save_results(df):
    df.to_csv(RESULTS_CSV + ".tmp", index=False)
    os.replace(RESULTS_CSV + ".tmp", RESULTS_CSV)


def done_units(df):
    if df.empty:
        return set()
    n = df.groupby(["arm", "seed"]).size()
    return {(a, int(s)) for (a, s), k in n.items() if k == len(COHORTS)}


def probs_of(path):
    z = np.load(path)
    lg = z["logit"].astype(np.float64)
    e = np.exp(lg - lg.max(1, keepdims=True))
    return (e / e.sum(1, keepdims=True))[:, 1], z["label"], z["index"]


def reproduction_check():
    """The control arm re-runs the saved plain ConvNeXt-Tiny protocol. Same seed,
    same images: AUROCs should agree up to GPU noise (about 0.02)."""
    s, rows = SEEDS[0], []
    for h in COHORTS:
        f_old = os.path.join(PER_FOLD_DIR, f"pred_{OLD_BASELINE}_{s}_{h}.npz")
        if not os.path.isfile(f_old):
            print("[check] saved baseline predictions not found - reproduction check skipped")
            return
        p_old, y_old, i_old = probs_of(f_old)
        p_new, y_new, i_new = probs_of(pred_path("control", s, h))
        same = np.array_equal(i_old, i_new) and np.array_equal(y_old, y_new)
        rows.append({"held-out cohort": h, "saved run": roc_auc_score(y_old, p_old),
                     "this run": roc_auc_score(y_new, p_new), "same test images": same})
    t = pd.DataFrame(rows)
    t["difference"] = t["this run"] - t["saved run"]
    print(f"\n=== reproduction check: control vs the saved plain ConvNeXt-Tiny (seed {s}) ===")
    print(t.round(4).to_string(index=False))
    if not t["same test images"].all():
        print("   <-- the test images differ from the saved run: STOP and tell Claude")
    elif t["difference"].abs().max() > 0.03:
        print("   <-- larger than usual GPU noise; carry on, but tell Claude")
    else:
        print("   OK: within normal GPU noise")


# order: control seed 42 first (the reproduction check), then both new arms seed by
# seed, then the remaining control seeds
ORDER = ([("control", SEEDS[0])]
         + [(a, s) for s in SEEDS for a in ("pa_input", "pa_input_acq")]
         + [("control", s) for s in SEEDS[1:]])
results = load_results()
done = done_units(results)
todo = [u for u in ORDER if u not in done]
print(f"\n[plan] {len(ORDER)} units of 3 trainings; {len(done)} done, {len(todo)} to go "
      f"(about {len(todo) * 10 / 60:.1f} h). This session stops after {MAX_MINUTES} min. "
      f"GPU: {torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'none'}")

n_this_session, stopped = 0, False
for arm, seed in todo:
    if MAX_UNITS_PER_SESSION is not None and n_this_session >= MAX_UNITS_PER_SESSION:
        stopped = True
        break
    if minutes() + UNIT_MINUTES > MAX_MINUTES:
        stopped = True
        break
    print(f"\n=== {arm}, seed {seed} ===", flush=True)
    new_rows = run_unit(arm, seed)
    results = load_results()
    if results.empty:
        results = pd.DataFrame(new_rows)
    else:                            # rows are only ever saved for complete units
        results = results[~((results["arm"] == arm) & (results["seed"] == seed))]
        results = pd.concat([results, pd.DataFrame(new_rows)], ignore_index=True)
    save_results(results)
    n_this_session += 1
    print(f"   [unit done: {len(done_units(results))}/{len(ORDER)}; "
          f"{minutes():.0f} min this session]", flush=True)
    if (arm, seed) == ("control", SEEDS[0]):
        reproduction_check()
if stopped:
    print("\n[budget] stopping here for this session. Run this cell again to continue "
          "(if Colab disconnected, run cell 1 first).")


# ---- 4. summary (a first look; the bootstrap statistics are done by Claude) -----
def auroc_of(path):
    p, y, _ = probs_of(path)
    return roc_auc_score(y, p)


def summary():
    d = load_results()
    if d.empty:
        return
    units = done_units(d)
    print(f"\n{'='*78}\nSUMMARY so far ({len(d)} trainings, "
          f"{int(d['collapsed'].astype(bool).sum())} collapsed) - a first look; "
          f"the bootstrap statistics come later\n{'='*78}")
    seeds_per_arm = d.groupby("arm")["seed"].nunique()
    t = d.pivot_table(index="arm", columns="held_out", values="auroc", aggfunc="mean")
    t = t.reindex(columns=COHORTS)
    t["mean"] = t[COHORTS].mean(axis=1)
    t["seeds"] = seeds_per_arm
    old = []
    for s in SEEDS:
        fs = [os.path.join(PER_FOLD_DIR, f"pred_{OLD_BASELINE}_{s}_{h}.npz") for h in COHORTS]
        if all(os.path.isfile(f) for f in fs):
            old.append([auroc_of(f) for f in fs])
    base_name = "saved baseline (earlier run)"
    if old:
        o = np.mean(old, axis=0)
        t.loc[base_name] = list(o) + [o.mean(), len(old)]
    t["seeds"] = t["seeds"].astype(int)
    print("\nexternal AUROC, single models (mean over seeds):")
    print(t.round(4).to_string())
    print("\nother metrics (mean over seeds and cohorts):")
    print(d.groupby("arm")[["accuracy", "sensitivity_malignant", "specificity_benign", "ece"]]
          .mean().round(4).to_string())
    ens = {}
    for arm in ARMS:
        if not all((arm, int(s)) in units for s in SEEDS):
            continue
        row = {}
        for h in COHORTS:
            ps = [probs_of(pred_path(arm, s, h)) for s in SEEDS]
            assert all(np.array_equal(ps[0][2], p[2]) for p in ps)
            row[h] = roc_auc_score(ps[0][1], np.mean([p[0] for p in ps], axis=0))
        row["mean"] = np.mean([row[h] for h in COHORTS])
        ens[arm] = row
    if ens:
        print(f"\n{len(SEEDS)}-seed ensembles (average of probabilities):")
        print(pd.DataFrame(ens).T[COHORTS + ["mean"]].round(4).to_string())
    if seeds_per_arm.get("control", 0) == len(SEEDS):
        ref = "control"
    elif base_name in t.index:
        ref = base_name
    else:
        ref = None
    new_arms = [a for a in ("pa_input", "pa_input_acq") if a in t.index]
    if ref is not None and new_arms:
        print(f"\ndifference from {ref} (single models):")
        print((t.loc[new_arms, COHORTS + ["mean"]]
               - t.loc[ref, COHORTS + ["mean"]]).round(4).to_string())


summary()

# ---- 5. when everything is done: zip for Claude -----------------------------------
if len(done_units(load_results())) == len(ORDER):
    zpath = os.path.join(OUTPUT_DIR, "pathology_input_test.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(RES)):
            if not f.endswith(".tmp"):
                z.write(os.path.join(RES, f), f)
    print(f"\nALL DONE -> {zpath}")
    try:
        from google.colab import files
        files.download(zpath)
    except Exception:
        print("Automatic download failed - get the zip from Drive at the path above.")
