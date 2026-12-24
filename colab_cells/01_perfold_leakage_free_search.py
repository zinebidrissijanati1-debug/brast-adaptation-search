# =============================================================================
#  LEAKAGE-FREE ARCHITECTURE SEARCH  -  one self-contained Colab cell
#
#  Addresses Editor point 1 and Reviewer 2 point 1 of the Scientific Reports
#  revision: the architecture search is repeated INDEPENDENTLY inside each
#  LODO training partition, so the held-out cohort is never seen by Stage A
#  or Stage B.
#
#  Sections 1-7 below are COPIED VERBATIM from NAS_Breast_Ultrasound_v2_5 /
#  v2(7) - the notebook that produced the submitted manuscript. Nothing in the
#  method, the search space, the training loop, the metrics or the
#  hyper-parameters has been altered, so the new results are directly
#  comparable with the published ones. The only new code is section 8.
#
#  RESUMABLE. Re-run this same cell after any Colab disconnect; it continues
#  from the logs on Drive. Expect ~3 GPU-hours in total.
# =============================================================================

!pip install -q timm scipy scikit-learn opencv-python-headless


from google.colab import drive
drive.mount('/content/drive')


# ================================ CONFIG =================================
ROOT_BUSBRA   = "/content/drive/MyDrive/BUSBRA"
ROOT_BUSI_WHU = "/content/drive/MyDrive/BUSI_WHU"
ROOT_BUSI     = "/content/drive/MyDrive/busi_dataset"
OUTPUT_DIR    = "/content/drive/MyDrive/nas_breast_us_results_v2"

import os, torch
os.makedirs(OUTPUT_DIR, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", DEVICE)

SEED = 42
OUT_SIZE   = 224
BATCH_SIZE = 32

# ---- Stage A: successive halving ----
N_INIT       = 32   # candidates in round 1 (was 24: only 0.23% of the space)
ETA          = 2    # keep 1/ETA each round
INIT_EPOCHS  = 2    # round-1 budget, doubles each round
MAX_ROUNDS   = 3
N_FINAL      = 6    # survivors handed to Stage B. Was 3, which made the
                    # accuracy-only ablation collapse onto the same config.

# ---- Stage B + final protocol ----
CONFIRM_FOLDS  = 3
CONFIRM_EPOCHS = 8
FINAL_FOLDS    = 5
FINAL_EPOCHS   = 15   # pretrained models converge fast; 15 is usually plenty

# ---- Repetitions: the single most important change in this version ----
# One run cannot separate these models. Folds stay FIXED across seeds, so
# only training stochasticity varies and every comparison is paired.
SEEDS = [42, 1337, 2024, 7, 2718]
RUN_INDIST_MULTISEED = True  # False -> repeat only LODO (roughly halves runtime)

# ---- Chunked execution, for a Colab session that will not last hours ----
# Everything is checkpointed per (model, seed) cell. Set how many cells this
# SESSION should attempt; it then stops cleanly and tells you what is left.
# Re-run the notebook later and it continues where it stopped.
# One cell is roughly 9-19 min depending on the backbone.
MAX_CELLS_PER_RUN = 4        # None = run everything in one go
SKIP_SEARCH_IF_SAVED = True  # reuse the saved Stage-A/B selection, do not re-search

CACHE_FULL = os.path.join(OUTPUT_DIR, f"roi_cache_{OUT_SIZE}.npz")
# ===========================================================================


import glob, time, json, random
import numpy as np
import pandas as pd
import cv2
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix
from scipy.stats import spearmanr
import timm


"""
Dataset indexing, ROI extraction, patient-aware splitting, and torch Dataset
for the three harmonized breast-ultrasound cohorts: BUSBRA, BUSI_WHU, BUSI.

Public entry points
--------------------
build_unified_manifest(root_busbra, root_busi_whu, root_busi) -> pd.DataFrame
    columns: image_path, mask_path, label (0=benign,1=malignant), dataset,
             patient_id, patient_id_reliable (bool)

patient_stratified_kfold(manifest, n_splits, seed) -> list[(train_idx, val_idx)]
    Group-aware stratified K-fold: never splits a patient_id across folds
    when patient_id_reliable is True for that row; falls back to image-level
    grouping (each image its own group) when the source dataset does not
    expose real patient identifiers (BUSI, BUSI_WHU) -- this limitation is
    surfaced explicitly rather than silently assumed away.

BreastUSDataset(torch.utils.data.Dataset)
    Loads an image, ROI-crops it against its lesion mask (bounding box of the
    largest connected mask component, with a small margin), resizes, and
    returns a 3-channel float tensor in [0,1] plus the integer label.
"""

import os
import glob
import time
import numpy as np
import pandas as pd
import cv2
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

LABEL_MAP = {"benign": 0, "malignant": 1}

IMAGE_EXTS = (".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def _glob_images(directory):
    """All image files in a directory, whatever the extension/case."""
    files = []
    for ext in IMAGE_EXTS:
        files += glob.glob(os.path.join(directory, "*" + ext))
        files += glob.glob(os.path.join(directory, "*" + ext.upper()))
    return sorted(set(files))


def _resolve(path_no_ext, preferred=".png"):
    """Return an existing file matching `path_no_ext` + any image extension,
    trying `preferred` first; None if nothing matches."""
    for ext in (preferred,) + IMAGE_EXTS:
        for candidate in (path_no_ext + ext, path_no_ext + ext.upper()):
            if os.path.isfile(candidate):
                return candidate
    return None


# --------------------------------------------------------------------------- #
# Per-dataset indexing
# --------------------------------------------------------------------------- #

def index_busbra(root):
    """
    root/
      Images/bus_0001-l.png
      Masks/mask_0001-l.png
      bus_data.csv   (col 0 = ID e.g. '0001-l', col 3 = Pathology)
    Patient proxy = numeric case number before the laterality suffix
    (e.g. '0001-l' and '0001-r' are treated as the same patient/case).
    This is a proxy, not a verified patient identifier -- flagged as
    "best effort" (patient_id_reliable=True) since BUS-BRA's own case
    numbering is explicitly case-based, one case per patient.
    """
    csv_path = os.path.join(root, "bus_data.csv")
    df = pd.read_csv(csv_path)
    id_col = df.columns[0]
    path_col = "Pathology" if "Pathology" in df.columns else df.columns[3]

    rows = []
    n_bad_label, n_missing = 0, 0
    for _, r in df.iterrows():
        img_id = str(r[id_col]).strip()
        label_raw = str(r[path_col]).strip().lower()
        if label_raw not in LABEL_MAP:
            n_bad_label += 1
            continue  # skip anything that isn't clearly benign/malignant

        # The published bus_data.csv stores IDs that ALREADY carry the "bus_"
        # prefix (e.g. "bus_0001-l"), while the mask files use "mask_0001-l".
        # Accept the ID with or without the prefix so both releases index.
        stem = img_id[4:] if img_id.lower().startswith("bus_") else img_id
        img_path = (_resolve(os.path.join(root, "Images", f"bus_{stem}"))
                    or _resolve(os.path.join(root, "Images", img_id)))
        mask_path = (_resolve(os.path.join(root, "Masks", f"mask_{stem}"))
                     or _resolve(os.path.join(root, "Masks", img_id)))
        if img_path is None or mask_path is None:
            n_missing += 1
            continue
        case_num = stem.split("-")[0]
        rows.append({
            "image_path": img_path,
            "mask_path": mask_path,
            "label": LABEL_MAP[label_raw],
            "dataset": "BUSBRA",
            "patient_id": f"busbra_{case_num}",
            "patient_id_reliable": True,
        })
    if n_bad_label or n_missing:
        print(f"[BUSBRA] csv rows={len(df)} indexed={len(rows)} "
              f"skipped_label={n_bad_label} missing_files={n_missing}")
        if n_missing and not rows:
            ex = str(df[id_col].iloc[0])
            print(f"         first ID in csv = '{ex}' -> looked for "
                  f"Images/bus_*.png and Masks/mask_*.png. If that is wrong, "
                  f"check the actual filenames in your Images/ folder.")
    return pd.DataFrame(rows)


def index_busi_whu(root):
    """
    root/
      benign/img/*.bmp     benign/mask/*.bmp
      malignant/img/*.bmp  malignant/mask/*.bmp
    No patient identifiers are published for this release, so each image
    is treated as its own group (patient_id_reliable=False) -- documented
    limitation, not silently ignored.
    """
    rows = []
    for cls in ("benign", "malignant"):
        img_dir = os.path.join(root, cls, "img")
        mask_dir = os.path.join(root, cls, "mask")
        for img_path in _glob_images(img_dir):
            fname = os.path.basename(img_path)
            stem = os.path.splitext(fname)[0]
            mask_path = _resolve(os.path.join(mask_dir, stem), preferred=".bmp")
            if mask_path is None:
                continue
            rows.append({
                "image_path": img_path,
                "mask_path": mask_path,
                "label": LABEL_MAP[cls],
                "dataset": "BUSI_WHU",
                "patient_id": f"busiwhu_{fname}",
                "patient_id_reliable": False,
            })
    return pd.DataFrame(rows)


def index_busi(root):
    """
    root/
      benign/benign (1).png        benign/benign (1)_mask.png
      malignant/malignant (1).png  malignant/malignant (1)_mask.png
      normal/  -> ignored (binary task)
    Original release exposes no patient/image ID mapping beyond the
    sequential index, so each image is its own group
    (patient_id_reliable=False), consistent with prior audits of this
    dataset's near-image-level granularity.
    """
    rows = []
    for cls in ("benign", "malignant"):
        cls_dir = os.path.join(root, cls)
        if not os.path.isdir(cls_dir):
            continue
        for img_path in _glob_images(cls_dir):
            fname = os.path.basename(img_path)
            if "_mask" in fname:
                continue
            stem, ext = os.path.splitext(fname)
            mask_path = _resolve(os.path.join(cls_dir, f"{stem}_mask"), preferred=ext)
            if mask_path is None:
                continue
            rows.append({
                "image_path": img_path,
                "mask_path": mask_path,
                "label": LABEL_MAP[cls],
                "dataset": "BUSI",
                "patient_id": f"busi_{fname}",
                "patient_id_reliable": False,
            })
    return pd.DataFrame(rows)


COLUMNS = ["image_path", "mask_path", "label", "dataset",
           "patient_id", "patient_id_reliable"]


def build_unified_manifest(root_busbra, root_busi_whu, root_busi):
    parts = []
    for name, root, fn in (("BUSBRA", root_busbra, index_busbra),
                            ("BUSI_WHU", root_busi_whu, index_busi_whu),
                            ("BUSI", root_busi, index_busi)):
        if not root:
            continue
        if not os.path.isdir(root):
            print(f"[warn] {name}: path does not exist -> {root}")
            continue
        df = fn(root)
        if len(df) == 0:
            # loud, because an empty cohort would silently shrink the study
            print(f"[warn] {name}: 0 usable image/mask pairs found under {root}. "
                  f"Check the folder layout and file extensions.")
            continue
        print(f"[ok] {name}: {len(df)} image/mask pairs indexed.")
        parts.append(df)

    if not parts:
        raise RuntimeError("No dataset could be indexed - check the paths in CONFIG.")
    manifest = pd.concat(parts, ignore_index=True)[COLUMNS]
    return manifest.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Patient-aware splitting
# --------------------------------------------------------------------------- #

def patient_stratified_kfold(manifest, n_splits=5, seed=42):
    """
    Returns a list of (train_idx, val_idx) numpy index arrays into `manifest`.
    Uses StratifiedGroupKFold so no patient_id appears in both train and val
    for datasets with reliable patient identifiers; for datasets without
    them, each image is its own group, which is the closest honest
    approximation (image-level split), not real patient-level assurance.
    """
    y = manifest["label"].values
    groups = manifest["patient_id"].values
    n_groups = len(set(groups))
    n_splits = min(n_splits, n_groups) if n_groups > 1 else 2
    try:
        skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return list(skf.split(np.zeros(len(manifest)), y, groups))
    except ValueError:
        # extremely small / degenerate group structure -> fall back to plain
        # stratified K-fold (image-level), logged so it is never silent
        print("[warn] StratifiedGroupKFold infeasible on this manifest; "
              "falling back to image-level StratifiedKFold.")
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return list(skf.split(np.zeros(len(manifest)), y))


# --------------------------------------------------------------------------- #
# ROI extraction + torch Dataset
# --------------------------------------------------------------------------- #

def _largest_component_bbox(mask, margin_frac=0.10):
    """Bounding box (x0,y0,x1,y1) of the largest connected mask component,
    expanded by margin_frac of its own size. Falls back to full image if the
    mask is empty."""
    h, w = mask.shape[:2]
    binm = (mask > 0).astype(np.uint8)
    if binm.sum() == 0:
        return 0, 0, w, h
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binm, connectivity=8)
    if n_labels <= 1:
        return 0, 0, w, h
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, bw, bh, _ = stats[largest]
    mx, my = int(bw * margin_frac), int(bh * margin_frac)
    x0, y0 = max(0, x - mx), max(0, y - my)
    x1, y1 = min(w, x + bw + mx), min(h, y + bh + my)
    return x0, y0, x1, y1


def load_roi_image(image_path, mask_path, out_size=224, use_roi=True):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(image_path)
    if use_roi:
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            crop = img
        else:
            if mask.shape[:2] != img.shape[:2]:
                mask = cv2.resize(mask, (img.shape[1], img.shape[0]),
                                   interpolation=cv2.INTER_NEAREST)
            x0, y0, x1, y1 = _largest_component_bbox(mask)
            crop = img[y0:y1, x0:x1] if (x1 > x0 and y1 > y0) else img
    else:
        crop = img
    if crop.size == 0:
        crop = img
    crop = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)
    rgb = np.stack([crop, crop, crop], axis=-1)  # replicate to 3ch for baseline compat
    return rgb.astype(np.float32) / 255.0


# --------------------------------------------------------------------------- #
# Image cache
#
# Decoding + ROI-cropping every image on every epoch is ruinous when the files
# live on a Google Drive FUSE mount: each sample costs two remote file opens,
# and the GPU spends its life waiting. So every image is decoded, ROI-cropped
# and resized EXACTLY ONCE into a uint8 array held in RAM (~170 MB at 224px for
# ~3.5k images) and optionally persisted as a .npz, after which training does
# zero file I/O.
# --------------------------------------------------------------------------- #

def build_image_cache(manifest, out_size=224, use_roi=True, cache_path=None,
                       verbose=True):
    """Returns a uint8 array of shape (N, out_size, out_size), row i matching
    manifest row i. Reuses `cache_path` if it exists and matches this manifest."""
    import hashlib
    sig = hashlib.md5(
        ("|".join(manifest["image_path"].tolist())
         + f"|{out_size}|{use_roi}").encode()
    ).hexdigest()

    if cache_path and os.path.isfile(cache_path):
        try:
            blob = np.load(cache_path, allow_pickle=False)
            if str(blob["signature"]) == sig:
                if verbose:
                    print(f"[cache] reusing {cache_path} "
                          f"({blob['images'].shape[0]} images, {out_size}px)")
                return blob["images"]
            print("[cache] existing file does not match this manifest -> rebuilding")
        except Exception as e:
            print(f"[cache] could not read {cache_path} ({e}) -> rebuilding")

    n = len(manifest)
    images = np.zeros((n, out_size, out_size), dtype=np.uint8)
    t0 = time.time()
    for i in range(n):
        row = manifest.iloc[i]
        img = load_roi_image(row["image_path"], row["mask_path"],
                              out_size=out_size, use_roi=use_roi)
        images[i] = (img[:, :, 0] * 255).astype(np.uint8)
        if verbose and (i + 1) % 250 == 0:
            el = time.time() - t0
            print(f"[cache] {i+1}/{n} images  ({el:.0f}s elapsed, "
                  f"~{el/(i+1)*(n-i-1):.0f}s remaining)")
    if verbose:
        print(f"[cache] built {n} images at {out_size}px in {time.time()-t0:.0f}s")

    if cache_path:
        try:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            np.savez_compressed(cache_path, images=images, signature=sig)
            print(f"[cache] saved to {cache_path}")
        except Exception as e:
            print(f"[cache] could not save cache ({e}) - continuing in RAM only")
    return images


def resize_cache(images, out_size):
    """Derives a lower-resolution cache from an existing one, in RAM (used for
    the low-fidelity Stage-2 screening). Far cheaper than re-reading Drive."""
    if images.shape[1] == out_size:
        return images
    n = images.shape[0]
    out = np.zeros((n, out_size, out_size), dtype=np.uint8)
    for i in range(n):
        out[i] = cv2.resize(images[i], (out_size, out_size),
                             interpolation=cv2.INTER_AREA)
    return out


class BreastUSDataset(Dataset):
    """Reads from the in-memory uint8 cache -- no file I/O during training."""

    def __init__(self, images, labels, indices, augment=False):
        self.images = images
        self.labels = np.asarray(labels)
        self.indices = np.asarray(indices)
        self.augment = augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = self.indices[i]
        img = self.images[j].astype(np.float32) / 255.0
        if self.augment:
            if np.random.rand() < 0.5:
                img = img[:, ::-1].copy()
            if np.random.rand() < 0.3:
                img = np.rot90(img, np.random.choice([1, 2, 3])).copy()
        # ImageNet normalization: every model in the study now starts from
        # ImageNet weights, and feeding them differently-scaled inputs
        # needlessly wastes part of the transferred representation.
        img = np.stack([img, img, img], axis=0)  # 1ch -> 3ch
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(img).float(), int(self.labels[j])


"""Evaluation metrics: discrimination (accuracy, AUROC, sensitivity,
specificity, F1) and calibration (ECE, temperature scaling). All the
selection criteria the paper's multi-objective search stage relies on
(malignant sensitivity + ECE, not accuracy alone) live here."""

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix


@torch.no_grad()
def get_logits_labels(model, loader, device="cpu"):
    model.eval()
    all_logits, all_labels = [], []
    for x, y in loader:
        x = x.to(device)
        out = model(x)
        all_logits.append(out.cpu())
        all_labels.append(y)
    return torch.cat(all_logits), torch.cat(all_labels)


def discrimination_metrics(logits, labels):
    probs = torch.softmax(logits, dim=1).numpy()
    preds = probs.argmax(axis=1)
    labels_np = labels.numpy()

    acc = (preds == labels_np).mean()
    try:
        auroc = roc_auc_score(labels_np, probs[:, 1])
    except ValueError:
        auroc = float("nan")  # only one class present in this fold
    f1 = f1_score(labels_np, preds, zero_division=0)

    cm = confusion_matrix(labels_np, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else float("nan")  # malignant recall
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")

    return {
        "accuracy": acc, "auroc": auroc, "f1": f1,
        "sensitivity_malignant": sensitivity, "specificity_benign": specificity,
    }


def expected_calibration_error(logits, labels, n_bins=15):
    probs = torch.softmax(logits, dim=1)
    confidences, preds = probs.max(dim=1)
    accuracies = preds.eq(labels).float()

    bin_boundaries = torch.linspace(0, 1, n_bins + 1)
    ece = torch.zeros(1)
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        mask = (confidences > lo) & (confidences <= hi)
        if mask.any():
            bin_acc = accuracies[mask].mean()
            bin_conf = confidences[mask].mean()
            ece += (mask.float().mean()) * (bin_acc - bin_conf).abs()
    return ece.item()


class _TemperatureScaler(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_t = nn.Parameter(torch.zeros(1))

    def forward(self, logits):
        return logits / torch.exp(self.log_t)


def fit_temperature(val_logits, val_labels, max_iter=100, lr=0.01):
    scaler = _TemperatureScaler()
    opt = torch.optim.LBFGS(scaler.parameters(), lr=lr, max_iter=max_iter)
    nll = nn.CrossEntropyLoss()

    def closure():
        opt.zero_grad()
        loss = nll(scaler(val_logits), val_labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(scaler.log_t).item())


def pool_normalized_selection(results, w_acc=1.0, w_sens=0.6, w_ece=0.4,
                               w_eff=0.15):
    """Scores Stage-2 candidates AFTER min-max normalizing each criterion
    across the candidate pool.

    Why this and not a raw weighted sum: the raw metrics have wildly different
    spreads. In a typical pool, accuracy varies by ~0.04 between candidates
    while the FLOPs ratio varies by ~0.8, so a raw weighted sum with a
    non-trivial efficiency weight silently degenerates into "pick the smallest
    model" regardless of how the weights are written down. Normalizing each
    criterion to [0,1] over the pool first makes the weights mean what they
    say: how much a full-range improvement in one criterion is worth against a
    full-range improvement in another.

    Adds 'mo_normalized' (and the per-criterion normalized terms) to each
    record and returns the list sorted best-first.
    """
    import numpy as np

    def _norm(vals, higher_is_better=True):
        vals = np.asarray(vals, dtype=np.float64)
        vals = np.nan_to_num(vals, nan=np.nanmin(vals) if np.isfinite(vals).any() else 0.0)
        lo, hi = vals.min(), vals.max()
        if hi - lo < 1e-12:
            return np.full_like(vals, 0.5)
        n = (vals - lo) / (hi - lo)
        return n if higher_is_better else 1.0 - n

    acc = _norm([r["fold_summary"]["accuracy_mean"] for r in results], True)
    sens = _norm([r["fold_summary"]["sensitivity_malignant_mean"] for r in results], True)
    ece = _norm([r["fold_summary"]["ece_mean"] for r in results], False)
    eff = _norm([r["flops"] for r in results], False)

    total_w = w_acc + w_sens + w_ece + w_eff
    for i, r in enumerate(results):
        r["mo_terms"] = {"accuracy": float(acc[i]), "sensitivity": float(sens[i]),
                          "calibration": float(ece[i]), "efficiency": float(eff[i])}
        r["mo_normalized"] = float(
            (w_acc * acc[i] + w_sens * sens[i] + w_ece * ece[i] + w_eff * eff[i])
            / total_w
        )
    return sorted(results, key=lambda r: -r["mo_normalized"])


def multi_objective_score(disc_metrics, ece, flops, flops_ref,
                           w_acc=1.0, w_ece=0.5, w_sens=0.5, w_eff=0.2):
    """Higher is better. Combines accuracy, malignant sensitivity, calibration
    (ECE, penalized) and a normalized efficiency term -- this is the
    criterion Stage 2 uses to pick the final architecture, deliberately NOT
    validation accuracy alone (that is precisely the failure mode the
    fragility-of-NAS literature warns about on small datasets)."""
    acc = disc_metrics["accuracy"]
    sens = disc_metrics["sensitivity_malignant"]
    sens = 0.0 if np.isnan(sens) else sens
    eff_penalty = flops / max(flops_ref, 1)
    return (w_acc * acc) + (w_sens * sens) - (w_ece * ece) - (w_eff * eff_penalty)


"""Training loop and the two evaluation protocols the paper reports:
  - k-fold in-distribution (pooled BUSBRA+BUSI_WHU+BUSI, patient-aware folds)
  - Leave-One-Dataset-Out (LODO): train on two cohorts, test purely
    externally on the third -- this is what actually measures the
    dataset-shift robustness the method targets.

All image data comes from the in-memory uint8 cache (see build_image_cache),
so no epoch ever touches Google Drive. Training uses automatic mixed
precision on CUDA, which roughly halves step time on a Colab T4.
"""

import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader



def _class_weights(labels):
    labels = np.asarray(labels)
    n0, n1 = (labels == 0).sum(), (labels == 1).sum()
    total = n0 + n1
    w0 = total / (2 * max(n0, 1))
    w1 = total / (2 * max(n1, 1))
    return torch.tensor([w0, w1], dtype=torch.float32)


def train_model(model, images, labels, train_idx, calib_idx, device="cpu",
                 epochs=15, lr=3e-4, batch_size=32, verbose=False):
    """Trains on train_idx; calib_idx (held out of training) is used only for
    temperature scaling -- never for gradient updates."""
    train_ds = BreastUSDataset(images, labels, train_idx, augment=True)
    calib_ds = BreastUSDataset(images, labels, calib_idx, augment=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               num_workers=0, pin_memory=(device == "cuda"),
                               drop_last=len(train_ds) > batch_size)
    calib_loader = DataLoader(calib_ds, batch_size=batch_size * 2, shuffle=False)

    weights = _class_weights(np.asarray(labels)[train_idx]).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    # Models that expose param_groups() ask for discriminative fine-tuning
    # (pretrained weights move slower than freshly initialized adapter/head).
    if hasattr(model, "param_groups"):
        opt = torch.optim.AdamW(model.param_groups(lr), lr=lr, weight_decay=1e-4)
    else:
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    use_amp = (device == "cuda")
    try:                                    # torch >= 2.3
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except (AttributeError, TypeError):     # older torch
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    model.to(device)
    for ep in range(epochs):
        model.train()
        running, t0 = 0.0, time.time()
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running += loss.item() * x.size(0)
        sched.step()
        if verbose:
            print(f"    epoch {ep+1}/{epochs} loss={running/max(len(train_ds),1):.4f} "
                  f"({time.time()-t0:.1f}s)")

    calib_logits, calib_labels = get_logits_labels(model, calib_loader, device)
    temperature = fit_temperature(calib_logits, calib_labels)
    return model, temperature


def evaluate_model(model, images, labels, test_idx, temperature=1.0,
                    device="cpu", batch_size=64):
    test_ds = BreastUSDataset(images, labels, test_idx, augment=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    logits, lab = get_logits_labels(model, test_loader, device)
    scaled = logits / temperature
    disc = discrimination_metrics(scaled, lab)
    ece = expected_calibration_error(scaled, lab)
    return {**disc, "ece": ece, "n": int(len(test_idx))}


def _split_train_calib(train_idx, calib_frac=0.15, seed=0):
    rng = np.random.RandomState(seed)
    idx = np.array(train_idx)
    rng.shuffle(idx)
    n_calib = max(1, int(len(idx) * calib_frac))
    return idx[n_calib:], idx[:n_calib]


def kfold_evaluate(model_builder_fn, images, labels, folds, device="cpu",
                    epochs=15, batch_size=32, verbose=False, tag="",
                    return_oof=False):
    """In-distribution protocol: pooled patient-aware K folds.

    With return_oof=True also returns the out-of-fold predictions, which is
    what makes a PER-COHORT internal-vs-external comparison possible. That
    matters because a single averaged generalization gap conflates cohort
    difficulty with genuine robustness: in our runs the spread across
    held-out cohorts was larger than the spread across models, and the
    easiest cohort scored HIGHER held-out than the pooled internal number
    (a negative "gap"). Comparing each cohort against itself removes that
    confound.
    """
    fold_metrics = []
    oof = {"index": [], "logit": [], "label": []}
    for i, (train_idx, val_idx) in enumerate(folds):
        t0 = time.time()
        tr_idx, cal_idx = _split_train_calib(train_idx, seed=i)
        model = model_builder_fn()
        model, temp = train_model(model, images, labels, tr_idx, cal_idx, device,
                                   epochs=epochs, batch_size=batch_size,
                                   verbose=verbose)
        m = evaluate_model(model, images, labels, val_idx, temp, device)
        m["fold"] = i
        fold_metrics.append(m)
        print(f"    {tag}fold {i+1}/{len(folds)}: acc={m['accuracy']:.3f} "
              f"auroc={m['auroc']:.3f} sens={m['sensitivity_malignant']:.3f} "
              f"ece={m['ece']:.3f}  [{time.time()-t0:.0f}s]", flush=True)

        if return_oof:
            ds = BreastUSDataset(images, labels, val_idx, augment=False)
            lg, lb = get_logits_labels(model, DataLoader(ds, batch_size=64), device)
            oof["index"].append(np.asarray(val_idx))
            oof["logit"].append((lg / temp).numpy())
            oof["label"].append(lb.numpy())

        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    if return_oof:
        oof = {k: np.concatenate(v) for k, v in oof.items()}
        return fold_metrics, oof
    return fold_metrics


def lodo_evaluate(model_builder_fn, manifest, images, labels, device="cpu",
                   epochs=15, batch_size=32, verbose=False):
    """Leave-One-Dataset-Out: for each cohort D, train on the other two and
    test purely on D."""
    results = {}
    for held_out in manifest["dataset"].unique().tolist():
        t0 = time.time()
        train_idx_full = manifest.index[manifest["dataset"] != held_out].to_numpy()
        test_idx = manifest.index[manifest["dataset"] == held_out].to_numpy()
        tr_idx, cal_idx = _split_train_calib(train_idx_full, seed=42)

        model = model_builder_fn()
        model, temp = train_model(model, images, labels, tr_idx, cal_idx, device,
                                   epochs=epochs, batch_size=batch_size,
                                   verbose=verbose)
        m = evaluate_model(model, images, labels, test_idx, temp, device)
        results[held_out] = m
        print(f"    held_out={held_out}: acc={m['accuracy']:.3f} "
              f"auroc={m['auroc']:.3f} sens={m['sensitivity_malignant']:.3f} "
              f"ece={m['ece']:.3f}  [{time.time()-t0:.0f}s]", flush=True)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    return results


def summarize_fold_metrics(fold_metrics):
    keys = ["accuracy", "auroc", "f1", "sensitivity_malignant",
            "specificity_benign", "ece"]
    out = {}
    for k in keys:
        vals = [m[k] for m in fold_metrics if not np.isnan(m[k])]
        out[k + "_mean"] = float(np.mean(vals)) if vals else float("nan")
        out[k + "_std"] = float(np.std(vals)) if vals else float("nan")
    return out


"""
Pathology-aware adaptation search over PRETRAINED backbones.

Why this replaces the from-scratch cell search
----------------------------------------------
Searching architectures trained from scratch cannot win at this data scale:
on ~3.4k ROI-cropped breast ultrasound images, an ImageNet-pretrained
ResNet-18 beats every architecture our from-scratch search could find, and
the training-free proxies used to screen those architectures showed no
usable ranking correlation on ultrasound (Spearman rho ~= 0.19). Rather
than search *whether* to relearn generic visual features, this space fixes
the pretrained features and searches the part that is actually
pathology-specific: which backbone, how much of it to adapt, which scales
to read out, and what ultrasound-specific adapter sits on top.

What is searched
----------------
  backbone       : which pretrained feature extractor
  freeze_frac    : how much of the backbone stays frozen (small-data
                   regularization; 0.0 = full fine-tune)
  n_scales       : how many of the deepest feature maps are pooled and
                   concatenated (breast lesions vary widely in size, so
                   multi-scale readout is a real design choice here)
  adapter        : ultrasound-specific module on each read-out map --
                   dilated depthwise conv (larger receptive field for
                   posterior shadowing / diffuse margins), squeeze-excite
                   (channel re-weighting toward lesion evidence), both, or
                   none
  head_hidden    : classifier capacity
  dropout        : head regularization
  backbone_lr_mult: discriminative fine-tuning rate for pretrained weights
                    relative to the newly initialized adapter/head
"""

import random
import torch
import torch.nn as nn
import timm

CHOICES = {
    "backbone": [
        "resnet18", "resnet34", "resnet50",
        "efficientnet_b0", "efficientnet_b1",
        "densenet121", "convnext_tiny", "mobilenetv3_large_100",
    ],
    "freeze_frac": [0.0, 0.3, 0.6, 0.9],
    "n_scales": [1, 2, 3],
    "adapter": ["identity", "dilated", "se", "dilated_se"],
    "head_hidden": [0, 128, 256],
    "dropout": [0.1, 0.3, 0.5],
    "backbone_lr_mult": [0.1, 0.3, 1.0],
}


def sample_config(rng=None):
    rng = rng or random
    return {k: rng.choice(v) for k, v in CHOICES.items()}


def space_size():
    n = 1
    for v in CHOICES.values():
        n *= len(v)
    return n


class SqueezeExcite(nn.Module):
    def __init__(self, ch, reduction=8):
        super().__init__()
        hidden = max(4, ch // reduction)
        self.fc1, self.fc2 = nn.Conv2d(ch, hidden, 1), nn.Conv2d(hidden, ch, 1)
        self.act, self.gate = nn.ReLU(inplace=True), nn.Sigmoid()

    def forward(self, x):
        s = x.mean(dim=(2, 3), keepdim=True)
        return x * self.gate(self.fc2(self.act(self.fc1(s))))


class DilatedAdapter(nn.Module):
    """Depthwise dilated conv with a residual connection: enlarges the
    receptive field over the pretrained feature map without disturbing the
    pretrained representation at initialization (zero-initialized projection)."""

    def __init__(self, ch, dilation=2):
        super().__init__()
        self.dw = nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation,
                             groups=ch, bias=False)
        self.bn = nn.BatchNorm2d(ch)
        self.act = nn.ReLU(inplace=True)
        self.pw = nn.Conv2d(ch, ch, 1, bias=False)
        nn.init.zeros_(self.pw.weight)  # starts as identity -> stable fine-tuning

    def forward(self, x):
        return x + self.pw(self.act(self.bn(self.dw(x))))


def _make_adapter(kind, ch):
    if kind == "identity":
        return nn.Identity()
    if kind == "dilated":
        return DilatedAdapter(ch)
    if kind == "se":
        return SqueezeExcite(ch)
    if kind == "dilated_se":
        return nn.Sequential(DilatedAdapter(ch), SqueezeExcite(ch))
    raise ValueError(kind)


class PathologyAdapterNet(nn.Module):
    def __init__(self, cfg, num_classes=2, pretrained=True):
        super().__init__()
        self.cfg = cfg
        n_scales = int(cfg["n_scales"])
        self.backbone = timm.create_model(
            cfg["backbone"], pretrained=pretrained, features_only=True,
        )
        all_ch = self.backbone.feature_info.channels()
        n_scales = min(n_scales, len(all_ch))
        self.out_indices = list(range(len(all_ch) - n_scales, len(all_ch)))
        sel_ch = [all_ch[i] for i in self.out_indices]

        self._apply_freezing(float(cfg["freeze_frac"]))
        self.adapters = nn.ModuleList(
            [_make_adapter(cfg["adapter"], c) for c in sel_ch])

        feat_dim = sum(sel_ch)
        hidden = int(cfg["head_hidden"])
        layers = [nn.Dropout(float(cfg["dropout"]))]
        if hidden > 0:
            layers += [nn.Linear(feat_dim, hidden), nn.ReLU(inplace=True),
                       nn.Dropout(float(cfg["dropout"]))]
            feat_dim = hidden
        layers += [nn.Linear(feat_dim, num_classes)]
        self.head = nn.Sequential(*layers)

    def _apply_freezing(self, frac):
        """Freezes the first `frac` of the backbone's parameters in definition
        order (i.e. the earliest, most generic layers)."""
        params = [p for p in self.backbone.parameters()]
        n_freeze = int(len(params) * frac)
        for i, p in enumerate(params):
            p.requires_grad = i >= n_freeze
        self.n_frozen_params = n_freeze

    def forward(self, x):
        feats = self.backbone(x)
        sel = [feats[i] for i in self.out_indices]
        pooled = []
        for f, adapt in zip(sel, self.adapters):
            f = adapt(f)
            pooled.append(f.mean(dim=(2, 3)))
        return self.head(torch.cat(pooled, dim=1))

    def param_groups(self, lr):
        """Discriminative fine-tuning: pretrained weights move slower than the
        freshly initialized adapter and head."""
        mult = float(self.cfg["backbone_lr_mult"])
        bb = [p for p in self.backbone.parameters() if p.requires_grad]
        new = list(self.adapters.parameters()) + list(self.head.parameters())
        groups = []
        if bb:
            groups.append({"params": bb, "lr": lr * mult})
        groups.append({"params": new, "lr": lr})
        return groups


def build_from_config(cfg, num_classes=2, pretrained=True):
    return PathologyAdapterNet(cfg, num_classes=num_classes, pretrained=pretrained)


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_total(model):
    return sum(p.numel() for p in model.parameters())


"""
Multi-fidelity search (successive halving) over the pretrained-backbone
adaptation space, followed by patient-aware multi-objective confirmation.

Why successive halving and not zero-cost proxies
------------------------------------------------
The training-free proxies (synflow / snip / naswot) score a network at
random initialization. Every candidate here *starts from pretrained
weights*, so those proxies measure the wrong thing by construction -- and
our own measurement on breast ultrasound found they carried almost no
ranking signal even in the from-scratch setting (Spearman rho ~= 0.19,
p = 0.65). Successive halving instead spends a little real training on many
candidates and progressively more on the survivors, which is exactly the
multi-fidelity strategy the NAS-fragility literature recommends for small,
overfitting-prone medical datasets.

Ranking during the search uses AUROC, not accuracy: the cohorts are
class-imbalanced, and AUROC is threshold-free so it is not distorted by a
candidate that simply predicts the majority class early in training.

Stage A: successive halving on one patient-aware search split (cheap).
Stage B: the few survivors are re-validated with patient-aware K-fold and
         ranked by the pool-normalized multi-objective criterion
         (accuracy + malignant sensitivity - ECE - cost), which is what
         actually selects the reported model.
"""

import json
import os
import random
import time
import numpy as np
import torch



def _fit_and_score(cfg, images, labels, train_idx, val_idx, epochs, device,
                    batch_size, lr=3e-4):
    tr_idx, cal_idx = _split_train_calib(train_idx, seed=0)
    model = build_from_config(cfg, pretrained=True)
    model, temp = train_model(model, images, labels, tr_idx, cal_idx, device,
                               epochs=epochs, lr=lr, batch_size=batch_size)
    m = evaluate_model(model, images, labels, val_idx, temp, device)
    n_train = count_trainable(model)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return m, n_train


def successive_halving(images, labels, search_split, n_init=32, eta=2,
                        init_epochs=2, max_rounds=4, n_final=3, device="cpu",
                        batch_size=32, seed=42, log_path=None, resume=True):
    """search_split: (train_idx, val_idx), patient-aware, used for the search
    only. Returns the surviving configs with their last-round metrics."""
    random.seed(seed)
    torch.manual_seed(seed)
    train_idx, val_idx = search_split

    # de-duplicated random sample of the configuration space
    pool, seen = [], set()
    while len(pool) < n_init:
        cfg = sample_config()
        key = json.dumps(cfg, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        pool.append(cfg)

    history = []
    if resume and log_path and os.path.isfile(log_path):
        try:
            with open(log_path) as f:
                saved = json.load(f)
            if saved.get("n_init") == n_init and saved.get("seed") == seed:
                print(f"[search] resuming from {log_path} "
                      f"(round {saved['completed_round']} done)")
                pool = saved["pool"]
                history = saved["history"]
        except Exception as e:
            print(f"[search] could not resume ({e}); starting fresh")

    epochs = init_epochs
    rnd_start = len(history)
    for rnd in range(rnd_start, max_rounds):
        if len(pool) <= n_final:
            break
        t0 = time.time()
        print(f"\n[search] round {rnd+1}: {len(pool)} candidates x {epochs} epochs",
              flush=True)
        scored = []
        for i, cfg in enumerate(pool):
            m, n_train = _fit_and_score(cfg, images, labels, train_idx, val_idx,
                                         epochs, device, batch_size)
            scored.append({"cfg": cfg, "metrics": m, "trainable": n_train,
                            "epochs": epochs})
            print(f"   [{i+1:>2}/{len(pool)}] {cfg['backbone']:22s} "
                  f"scales={cfg['n_scales']} adapt={cfg['adapter']:11s} "
                  f"frz={cfg['freeze_frac']} -> auroc={m['auroc']:.3f} "
                  f"acc={m['accuracy']:.3f}", flush=True)

        scored.sort(key=lambda r: -(r["metrics"]["auroc"]
                                    if not np.isnan(r["metrics"]["auroc"]) else -1))
        keep = max(n_final, len(pool) // eta)
        pool = [r["cfg"] for r in scored[:keep]]
        history.append({"round": rnd + 1, "epochs": epochs,
                         "results": scored, "kept": len(pool)})
        print(f"[search] round {rnd+1} done in {(time.time()-t0)/60:.1f} min; "
              f"keeping top {len(pool)} (best auroc={scored[0]['metrics']['auroc']:.3f})")

        if log_path:
            with open(log_path, "w") as f:
                json.dump({"n_init": n_init, "seed": seed, "pool": pool,
                            "history": history, "completed_round": rnd + 1}, f,
                           indent=2)
        epochs *= eta

    survivors = []
    last = history[-1]["results"]
    kept_keys = {json.dumps(c, sort_keys=True) for c in pool}
    for r in last:
        if json.dumps(r["cfg"], sort_keys=True) in kept_keys:
            survivors.append(r)
    return survivors, history


def confirm_with_kfold(survivors, images, labels, folds, epochs=10, device="cpu",
                        batch_size=32, log_path=None, resume=True):
    """Stage B: patient-aware K-fold on the survivors, then pool-normalized
    multi-objective ranking. Returns (results_sorted, best_mo, best_acc_only)."""
    results = []
    done = {}
    if resume and log_path and os.path.isfile(log_path):
        try:
            with open(log_path) as f:
                for r in json.load(f):
                    done[json.dumps(r["cfg"], sort_keys=True)] = r
            if done:
                print(f"[confirm] resuming: {len(done)} candidate(s) already done")
        except Exception as e:
            print(f"[confirm] could not resume ({e}); starting fresh")

    for i, s in enumerate(survivors):
        cfg = s["cfg"]
        key = json.dumps(cfg, sort_keys=True)
        if key in done:
            results.append(done[key])
            print(f"[confirm] {i+1}/{len(survivors)}: already done, skipped")
            continue
        print(f"\n[confirm] {i+1}/{len(survivors)}: {cfg['backbone']} "
              f"scales={cfg['n_scales']} adapter={cfg['adapter']} "
              f"freeze={cfg['freeze_frac']}", flush=True)
        builder = (lambda cfg=cfg: build_from_config(cfg, pretrained=True))
        fm = kfold_evaluate(builder, images, labels, folds, device=device,
                             epochs=epochs, batch_size=batch_size)
        summary = summarize_fold_metrics(fm)
        results.append({
            "cfg": cfg, "fold_summary": summary,
            "flops": int(s["trainable"]),      # trainable params as the cost term
            "params": int(s["trainable"]),
            "proxy_score": float(s["metrics"]["auroc"]),  # low-fidelity estimate
        })
        print(f"  -> acc={summary['accuracy_mean']:.3f} "
              f"auroc={summary['auroc_mean']:.3f} "
              f"sens={summary['sensitivity_malignant_mean']:.3f} "
              f"ece={summary['ece_mean']:.3f}")
        if log_path:
            with open(log_path, "w") as f:
                json.dump(results, f, indent=2)

    results = pool_normalized_selection(results)
    best_mo = results[0]
    best_acc = max(results, key=lambda r: r["fold_summary"]["accuracy_mean"])
    if log_path:
        with open(log_path, "w") as f:
            json.dump(results, f, indent=2)
    return results, best_mo, best_acc


def lowfidelity_vs_final_correlation(results):
    """Does the cheap successive-halving estimate rank candidates the same way
    the full K-fold does? Reported as a methodological result, and a direct
    contrast with the zero-cost proxies that failed this test."""
    from scipy.stats import spearmanr
    a = [r["proxy_score"] for r in results]
    b = [r["fold_summary"]["auroc_mean"] for r in results]
    if len(a) < 3:
        return {"spearman_rho": float("nan"), "p_value": float("nan"), "n": len(a)}
    rho, p = spearmanr(a, b)
    return {"spearman_rho": float(rho), "p_value": float(p), "n": len(a)}


"""
Repeated-seed final protocol and paired statistics.

Why this is necessary
---------------------
In the previous run the accuracy-only ablation happened to select the SAME
configuration as the multi-objective criterion. That accident was
informative: the two "different" rows were in fact the same model trained
twice, so the difference between them is pure run-to-run variance -- and it
measured 0.012 LODO accuracy, 0.011 LODO AUROC, 0.014 LODO ECE. Those noise
levels are as large as (or larger than) most of the differences being
compared between models, which means a single run cannot support any claim
of superiority.

Here the data partitions are held FIXED across repetitions and only the
training stochasticity (initialization, augmentation order, batch order)
varies with the seed. Comparisons are therefore paired: for every
(held-out cohort, seed) cell each model saw exactly the same data, so the
per-cell differences isolate the model.
"""

import json
import os
import random
import time
import numpy as np
import pandas as pd
import torch
from scipy import stats



def _slug(name):
    return "".join(c if c.isalnum() else "_" for c in name).strip("_").lower()


def _seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def multiseed_protocol(models_to_run, manifest, images, labels, folds, seeds,
                        epochs=15, device="cpu", batch_size=32, log_dir=None,
                        run_indist=True, max_cells=None):
    """Runs the in-distribution K-fold and the LODO protocol once per seed.
    Folds are fixed across seeds, so every model/seed cell sees identical
    data and comparisons are paired."""
    indist_rows, lodo_rows, oof_store = [], [], {}
    t_start = time.time()

    # ---- resume: a 3-4 hour run will meet at least one Colab disconnect ----
    done = set()
    if log_dir:
        lodo_csv = os.path.join(log_dir, "table_lodo_multiseed.csv")
        indist_csv = os.path.join(log_dir, "table_in_distribution_multiseed.csv")
        if os.path.isfile(lodo_csv):
            prev = pd.read_csv(lodo_csv)
            lodo_rows = prev.to_dict("records")
            done = {(r["model"], int(r["seed"])) for _, r in prev.iterrows()}
            if os.path.isfile(indist_csv):
                indist_rows = pd.read_csv(indist_csv).to_dict("records")
            for name, seed in done:
                f = os.path.join(log_dir, f"oof_{_slug(name)}_{seed}.npz")
                if os.path.isfile(f):
                    z = np.load(f)
                    oof_store[(name, seed)] = {k: z[k] for k in z.files}
            print(f"[multiseed] resuming: {len(done)} (model, seed) cells already done")

    todo = [(s, n) for s in seeds for n in models_to_run
            if (n, int(s)) not in done]
    print(f"[multiseed] {len(todo)} (model, seed) cell(s) remaining"
          + (f"; this session will run at most {max_cells}" if max_cells else ""))

    completed_now = 0
    for seed in seeds:
        for name, builder in models_to_run.items():
            if (name, int(seed)) in done:
                print(f"[multiseed] seed {seed} / {name}: already done, skipped")
                continue
            if max_cells is not None and completed_now >= max_cells:
                remaining = len(todo) - completed_now
                print(f"\n[multiseed] session budget reached "
                      f"({completed_now} cell(s) done). {remaining} still to go - "
                      f"re-run this cell in a new session and it will continue "
                      f"from here.")
                return (pd.DataFrame(indist_rows), pd.DataFrame(lodo_rows),
                        oof_store)
            if run_indist:
                _seed_everything(seed)
                print(f"\n=== [seed {seed}] in-distribution: {name} ===", flush=True)
                fm, oof = kfold_evaluate(builder, images, labels, folds,
                                          device=device, epochs=epochs,
                                          batch_size=batch_size, return_oof=True)
                s = summarize_fold_metrics(fm)
                s.update({"model": name, "seed": seed})
                indist_rows.append(s)
                oof_store[(name, seed)] = oof
                if log_dir:  # persisted so a resumed run keeps the per-cohort table
                    np.savez_compressed(
                        os.path.join(log_dir, f"oof_{_slug(name)}_{seed}.npz"), **oof)

            _seed_everything(seed)
            print(f"\n=== [seed {seed}] LODO: {name} ===", flush=True)
            res = lodo_evaluate(builder, manifest, images, labels, device=device,
                                 epochs=epochs, batch_size=batch_size)
            for cohort, m in res.items():
                row = dict(m)
                row.update({"model": name, "seed": seed, "held_out_dataset": cohort})
                lodo_rows.append(row)

            if log_dir:  # written after every model, so a disconnect loses one cell
                pd.DataFrame(lodo_rows).to_csv(
                    os.path.join(log_dir, "table_lodo_multiseed.csv"), index=False)
                if indist_rows:
                    pd.DataFrame(indist_rows).to_csv(
                        os.path.join(log_dir, "table_in_distribution_multiseed.csv"),
                        index=False)
            completed_now += 1
            print(f"   [cell {completed_now} done this session; "
                  f"elapsed {(time.time()-t_start)/60:.1f} min]", flush=True)

    return pd.DataFrame(indist_rows), pd.DataFrame(lodo_rows), oof_store


def seed_noise_floor(lodo_df, metric="accuracy"):
    """Spread of the SAME model across seeds, per cohort: the floor below
    which no between-model difference can be believed."""
    g = lodo_df.groupby(["model", "held_out_dataset"])[metric]
    per_cell = g.std(ddof=1).groupby("model").mean()
    overall = lodo_df.groupby(["model", "seed"])[metric].mean().groupby("model").std(ddof=1)
    return pd.DataFrame({"mean_within_cell_sd": per_cell,
                          "sd_of_seed_means": overall}).round(4)


def paired_comparison(lodo_df, reference, metric="accuracy", lower_is_better=False):
    """Paired per-(cohort, seed) comparison of every model against `reference`.
    Returns the mean paired difference, a 95% CI, and a paired t-test."""
    key = ["held_out_dataset", "seed"]
    ref = lodo_df[lodo_df.model == reference].set_index(key)[metric]
    rows = []
    for name, sub in lodo_df.groupby("model"):
        if name == reference:
            continue
        s = sub.set_index(key)[metric]
        common = ref.index.intersection(s.index)
        d = (s.loc[common] - ref.loc[common]).values
        if lower_is_better:
            d = -d
        n = len(d)
        if n < 2:
            continue
        m, sd = d.mean(), d.std(ddof=1)
        half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
        t, p = stats.ttest_rel(s.loc[common].values, ref.loc[common].values)
        rows.append({"model": name, "vs": reference, "metric": metric,
                      "mean_diff": round(float(m), 4),
                      "ci_low": round(float(m - half), 4),
                      "ci_high": round(float(m + half), 4),
                      "p_value": round(float(p), 4), "n_pairs": n,
                      "significant": bool((m - half) * (m + half) > 0)})
    return pd.DataFrame(rows)


def per_cohort_robustness_multiseed(oof_store, lodo_df, manifest):
    """Per-cohort internal-vs-external drop, computed per seed so the drop
    itself gets an error bar."""
    rows = []
    ds_all = manifest["dataset"].values
    for (name, seed), oof in oof_store.items():
        ds = ds_all[oof["index"]]
        for cohort in np.unique(ds):
            sel = ds == cohort
            lg = torch.from_numpy(oof["logit"][sel])
            lb = torch.from_numpy(oof["label"][sel])
            internal = discrimination_metrics(lg, lb)
            internal["ece"] = expected_calibration_error(lg, lb)
            ext = lodo_df[(lodo_df.model == name) & (lodo_df.seed == seed) &
                           (lodo_df.held_out_dataset == cohort)]
            if ext.empty:
                continue
            ext = ext.iloc[0]
            rows.append({"model": name, "seed": seed, "cohort": cohort,
                          "acc_drop": internal["accuracy"] - ext["accuracy"],
                          "auroc_drop": internal["auroc"] - ext["auroc"],
                          "ece_increase": ext["ece"] - internal["ece"]})
    return pd.DataFrame(rows)


import torchvision.models as tvm

def build_resnet18(num_classes=2, pretrained=True):
    m = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m

def build_efficientnet_b0(num_classes=2, pretrained=True):
    m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    return m


manifest = build_unified_manifest(ROOT_BUSBRA, ROOT_BUSI_WHU, ROOT_BUSI)
labels = manifest["label"].values
print("Total images:", len(manifest))
print(manifest.groupby(["dataset", "label"]).size().unstack(fill_value=0))
assert manifest["dataset"].nunique() == 3, \
    "Expected all THREE cohorts - check the [warn] lines above before continuing."

images_full = build_image_cache(manifest, out_size=OUT_SIZE, use_roi=True,
                                 cache_path=CACHE_FULL)
print("cache:", images_full.shape, f"({images_full.nbytes/1e6:.0f} MB)")


# =============================================================================
# 8. LEAKAGE-FREE PER-FOLD SEARCH  (the only new code in this script)
# =============================================================================
#
# WHAT CHANGED vs the submitted version
#   Before : Stage A used ONE patient-aware split of the POOLED manifest (all
#            three cohorts) and Stage B used patient-aware K-fold on the POOLED
#            manifest. The selected configuration had therefore already seen
#            every cohort, including the one later held out in LODO.
#   After  : for each held-out cohort D, Stage A and Stage B run using ONLY the
#            two remaining cohorts. D is untouched until final evaluation.
#
# HELD CONSTANT so the comparison is apples-to-apples: N_INIT, ETA,
# INIT_EPOCHS, MAX_ROUNDS, N_FINAL, CONFIRM_FOLDS, CONFIRM_EPOCHS,
# FINAL_EPOCHS, SEEDS and the sampling seed. The 32 sampled configurations are
# identical in all three partitions, so any difference in what gets selected is
# caused by the data partition alone.

# ----------------------------- knobs ----------------------------------------
FOLDS_PER_SESSION  = 1     # Stage A+B searches per run  (~45-50 min each)
CELLS_PER_SESSION  = 3     # (model, seed) cells per run (~7-8 min each)
REUSE_BASELINES    = True  # reuse the published ResNet-18 / EfficientNet-B0
                           # LODO rows instead of retraining them. They are
                           # fixed architectures trained on identical
                           # partitions with identical seeds, so the search
                           # location cannot affect them; reusing keeps them
                           # bit-identical to Table 7 and saves ~1.5 GPU-hours.
# -----------------------------------------------------------------------------

PER_FOLD_DIR = os.path.join(OUTPUT_DIR, "perfold_search")
os.makedirs(PER_FOLD_DIR, exist_ok=True)
CONFIG_PATH = os.path.join(PER_FOLD_DIR, "perfold_configs.json")
LODO_CSV    = os.path.join(PER_FOLD_DIR, "table_lodo_perfold_multiseed.csv")

COHORTS = manifest["dataset"].unique().tolist()


def perfold_search(folds_per_session=1):
    """Stage A + Stage B inside each LODO training partition."""
    cfgs = {}
    if os.path.isfile(CONFIG_PATH):
        with open(CONFIG_PATH) as f:
            cfgs = json.load(f)
        print(f"[resume] {len(cfgs)}/{len(COHORTS)} partition(s) already "
              f"searched: {sorted(cfgs)}")

    done_now = 0
    for held_out in COHORTS:
        if held_out in cfgs:
            continue
        if done_now >= folds_per_session:
            print(f"\n[budget] {len(cfgs)}/{len(COHORTS)} partitions searched. "
                  f"Re-run this cell to continue.")
            return cfgs, False

        print(f"\n{'='*74}")
        print(f"=== SEARCH WITH {held_out} HELD OUT "
              f"(invisible to Stage A and Stage B)")
        print(f"{'='*74}", flush=True)

        # positional indices into the FULL manifest / image cache
        pool_idx = manifest.index[manifest["dataset"] != held_out].to_numpy()
        sub = manifest.loc[pool_idx].reset_index(drop=True)
        print(f"search pool: {len(pool_idx)} images from "
              f"{sorted(sub['dataset'].unique())}")
        print(f"configuration space: {space_size():,} candidates")

        # ---- Stage A: successive halving, inside the pool only ----
        rel = patient_stratified_kfold(sub, n_splits=5, seed=SEED)
        tr_rel, va_rel = rel[0]
        search_split = (pool_idx[tr_rel], pool_idx[va_rel])   # map back
        print(f"Stage-A split: {len(search_split[0])} train / "
              f"{len(search_split[1])} val")

        survivors, history = successive_halving(
            images_full, labels, search_split,
            n_init=N_INIT, eta=ETA, init_epochs=INIT_EPOCHS,
            max_rounds=MAX_ROUNDS, n_final=N_FINAL, device=DEVICE,
            batch_size=BATCH_SIZE, seed=SEED,
            log_path=os.path.join(PER_FOLD_DIR, f"stageA_{held_out}.json"))

        # ---- Stage B: patient-aware K-fold confirmation, inside the pool ----
        confirm_rel = patient_stratified_kfold(sub, n_splits=CONFIRM_FOLDS,
                                               seed=SEED)
        confirm_folds = [(pool_idx[a], pool_idx[b]) for a, b in confirm_rel]

        results, best_mo, best_acc = confirm_with_kfold(
            survivors, images_full, labels, confirm_folds,
            epochs=CONFIRM_EPOCHS, device=DEVICE, batch_size=BATCH_SIZE,
            log_path=os.path.join(PER_FOLD_DIR, f"stageB_{held_out}.json"))

        print("\n--- Stage-B pool ---")
        print(pd.DataFrame([{
            "backbone": r["cfg"]["backbone"], "scales": r["cfg"]["n_scales"],
            "adapter": r["cfg"]["adapter"], "freeze": r["cfg"]["freeze_frac"],
            "trainable_M": r["params"] / 1e6,
            "acc": r["fold_summary"]["accuracy_mean"],
            "auroc": r["fold_summary"]["auroc_mean"],
            "sens": r["fold_summary"]["sensitivity_malignant_mean"],
            "ece": r["fold_summary"]["ece_mean"],
            "MO": r["mo_normalized"],
        } for r in results]).round(4).to_string(index=False))

        corr = lowfidelity_vs_final_correlation(results)
        print(f"\nLow-fidelity vs full K-fold ranking: "
              f"rho={corr['spearman_rho']:.3f} p={corr['p_value']:.4f} "
              f"(n={corr['n']})")

        degenerate = best_mo["cfg"] == best_acc["cfg"]
        if degenerate:
            print("\n[note] both criteria chose the SAME configuration in this "
                  "partition -> the ablation is degenerate here and must be "
                  "reported as such.")

        cfgs[held_out] = {
            "multi_objective": best_mo["cfg"],
            "accuracy_only":   best_acc["cfg"],
            "stageB_acc":      best_mo["fold_summary"]["accuracy_mean"],
            "stageB_auroc":    best_mo["fold_summary"]["auroc_mean"],
            "lowfidelity_corr": corr,
            "n_search_images": int(len(pool_idx)),
            "degenerate_ablation": bool(degenerate),
        }
        with open(CONFIG_PATH, "w") as f:
            json.dump(cfgs, f, indent=2, default=str)
        print(f"\n[saved] selection for held_out={held_out}")
        done_now += 1

    return cfgs, len(cfgs) == len(COHORTS)


def report_stability(cfgs):
    rows = []
    for k, v in cfgs.items():
        r = {"held_out": k}
        r.update(v["multi_objective"])
        r["degenerate_ablation"] = v["degenerate_ablation"]
        rows.append(r)
    stab = pd.DataFrame(rows).set_index("held_out")
    print("\n=== configuration selected in each partition ===")
    print(stab.to_string())
    stab.to_csv(os.path.join(PER_FOLD_DIR,
                             "table_perfold_selected_configs.csv"))
    print("\n=== selection stability across the three partitions ===")
    for col in ["backbone", "freeze_frac", "n_scales", "adapter",
                "head_hidden", "dropout", "backbone_lr_mult"]:
        vals = [str(v) for v in stab[col].tolist()]
        flag = "IDENTICAL" if len(set(vals)) == 1 else "varies"
        print(f"  {col:18s} {vals}   {flag}")


def perfold_lodo(cfgs, cells_per_session=3):
    """Leave-One-Dataset-Out using the configuration searched for that fold.

    Seeding discipline matches the submitted protocol exactly: _seed_everything
    is called once per (model, seed) and the three cohorts then run inside that
    RNG stream, so resume granularity is a whole (model, seed) cell.
    """
    rows, done = [], set()
    if os.path.isfile(LODO_CSV):
        prev = pd.read_csv(LODO_CSV)
        rows = prev.to_dict("records")
        done = {(r["model"], int(r["seed"])) for _, r in prev.iterrows()}
        print(f"[resume] {len(done)} (model, seed) cell(s) already done")

    models = {
        "Proposed (per-fold search)":
            lambda h: build_from_config(cfgs[h]["multi_objective"], pretrained=True),
        "Ablation (per-fold acc-only)":
            lambda h: build_from_config(cfgs[h]["accuracy_only"], pretrained=True),
    }
    if not REUSE_BASELINES:
        models["ResNet-18 (pretrained)"]       = lambda h: build_resnet18(pretrained=True)
        models["EfficientNet-B0 (pretrained)"] = lambda h: build_efficientnet_b0(pretrained=True)

    total = len(models) * len(SEEDS)
    done_now, t0 = 0, time.time()

    for seed in SEEDS:
        for name, builder in models.items():
            if (name, int(seed)) in done:
                print(f"[lodo] seed {seed} / {name}: already done, skipped")
                continue
            if done_now >= cells_per_session:
                print(f"\n[budget] {len(done)}/{total} cells done. "
                      f"Re-run this cell to continue.")
                return False

            _seed_everything(seed)
            print(f"\n=== [seed {seed}] LODO: {name} ===", flush=True)
            for held_out in COHORTS:
                t1 = time.time()
                train_idx_full = manifest.index[manifest["dataset"] != held_out].to_numpy()
                test_idx = manifest.index[manifest["dataset"] == held_out].to_numpy()
                tr_idx, cal_idx = _split_train_calib(train_idx_full, seed=42)

                model = builder(held_out)
                model, temp = train_model(model, images_full, labels, tr_idx,
                                          cal_idx, DEVICE, epochs=FINAL_EPOCHS,
                                          batch_size=BATCH_SIZE)
                m = evaluate_model(model, images_full, labels, test_idx, temp,
                                   DEVICE)

                # per-sample scores -> ROC curves (Reviewer 1 point 1) for free
                ds = BreastUSDataset(images_full, labels, test_idx, augment=False)
                lg, lb = get_logits_labels(model, DataLoader(ds, batch_size=64),
                                           DEVICE)
                np.savez_compressed(
                    os.path.join(PER_FOLD_DIR,
                                 f"pred_{_slug(name)}_{seed}_{held_out}.npz"),
                    logit=(lg / temp).numpy(), label=lb.numpy(), index=test_idx)

                row = dict(m)
                row.update({"model": name, "seed": int(seed),
                            "held_out_dataset": held_out})
                rows.append(row)
                print(f"    held_out={held_out}: acc={m['accuracy']:.3f} "
                      f"auroc={m['auroc']:.3f} "
                      f"sens={m['sensitivity_malignant']:.3f} "
                      f"ece={m['ece']:.3f}  [{time.time()-t1:.0f}s]", flush=True)

                del model
                if DEVICE == "cuda":
                    torch.cuda.empty_cache()

            done.add((name, int(seed)))
            done_now += 1
            pd.DataFrame(rows).to_csv(LODO_CSV, index=False)
            print(f"   [cell {done_now} done this session; "
                  f"elapsed {(time.time()-t0)/60:.1f} min]", flush=True)

    return len(done) >= total


def merge_baselines():
    """Copy the published baseline LODO rows into the new table unchanged."""
    old = os.path.join(OUTPUT_DIR, "table_lodo_multiseed.csv")
    if not (REUSE_BASELINES and os.path.isfile(old) and os.path.isfile(LODO_CSV)):
        return
    base = pd.read_csv(old)
    base = base[base.model.isin(["ResNet-18 (pretrained)",
                                 "EfficientNet-B0 (pretrained)"])]
    new = pd.read_csv(LODO_CSV)
    new = new[~new.model.isin(base.model.unique())]
    out = pd.concat([new, base], ignore_index=True)
    out.to_csv(LODO_CSV, index=False)
    print(f"\n[baselines] reused {len(base)} published rows "
          f"(ResNet-18, EfficientNet-B0) unchanged.")


# ----------------------------- run ------------------------------------------
perfold_configs, search_done = perfold_search(FOLDS_PER_SESSION)

if not search_done:
    print("\n>>> Search not finished. Re-run this cell.")
else:
    report_stability(perfold_configs)
    lodo_done = perfold_lodo(perfold_configs, CELLS_PER_SESSION)
    if not lodo_done:
        print("\n>>> LODO not finished. Re-run this cell.")
    else:
        merge_baselines()
        d = pd.read_csv(LODO_CSV)
        print(f"\n{'='*74}\nALL DONE\n{'='*74}")
        print("\n=== leakage-free LODO, mean +/- sd over seeds ===")
        print(d.groupby(["model", "seed"])[["accuracy", "auroc",
              "sensitivity_malignant", "ece"]].mean().groupby("model")
              .agg(["mean", "std"]).round(4).to_string())
        print("\n=== accuracy by held-out cohort ===")
        print(d.pivot_table(index="model", columns="held_out_dataset",
                            values="accuracy").round(4).to_string())
        print(f"\nEverything saved under {PER_FOLD_DIR}")
        print("Send perfold_configs.json, table_perfold_selected_configs.csv "
              "and table_lodo_perfold_multiseed.csv for the statistics.")
