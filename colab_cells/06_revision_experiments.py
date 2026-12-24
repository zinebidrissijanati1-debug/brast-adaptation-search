# =============================================================================
#  REVISION EXPERIMENTS  (Editor point 2; Reviewer 2 points 3, 8 and 10)
#
#  Paste as ONE cell below cell 1 (the per-fold script) in the same runtime.
#  Resumable: if Colab stops, re-run cell 1, then this cell. Repeat until it
#  prints "ALL DONE" and downloads revision_experiments.zip -- send me that zip.
#
#  Part A  (~40 min) R2.10  sensitivity to inaccurate lesion boxes (boxes made
#                           tighter, looser, shifted, or no box at all), plus
#                           inference latency, throughput and GPU memory.
#  Part B1 (~2.5 h)  R2.3   search stability: the whole leakage-free search
#                           repeated with sampling seed 1 (32 different
#                           candidates), inside each LODO training partition.
#  Part C  (~2.5 h)  R2.3   random search vs successive halving under the same
#                           budget (192 training epochs in Stage A).
#  Part B2 (~2.5 h)  R2.3   a second extra sampling seed (2). Drop "B2" from
#                           RUN_PARTS if you are short of time.
#  Every configuration a search selects is trained on the two training cohorts
#  and tested on the held-out one with seeds 42, 1337 and 2024. Selections that
#  were already evaluated reuse the saved predictions instead of retraining.
# =============================================================================
import os, json, time, random, hashlib, zipfile
import numpy as np, pandas as pd, torch, timm, cv2
from torch.utils.data import DataLoader

RUN_PARTS      = ["A", "B1", "C", "B2"]   # order of work
MAX_MINUTES    = 170      # stop cleanly after this; lower it if Colab disconnects
SEARCH_MINUTES = 55       # a search only starts if this much time is left
EVAL_SEEDS     = [42, 1337, 2024]
EXTRA_SAMPLING_SEEDS = {"B1": 1, "B2": 2}

PER_FOLD_DIR = os.path.join(OUTPUT_DIR, "perfold_search")
RX = os.path.join(PER_FOLD_DIR, "revision_experiments")
os.makedirs(RX, exist_ok=True)
COHORTS = manifest["dataset"].unique().tolist()
with open(os.path.join(PER_FOLD_DIR, "perfold_configs.json")) as f:
    ORIG = json.load(f)
T_START = time.time()


def minutes():
    return (time.time() - T_START) / 60


def time_left(needed_min):
    return minutes() + needed_min <= MAX_MINUTES


def ckey(cfg):
    return json.dumps(cfg, sort_keys=True)


def chash(cfg):
    return hashlib.md5(ckey(cfg).encode()).hexdigest()[:8]


def short(cfg):
    return (f"{cfg['backbone']}/frz{cfg['freeze_frac']}/sc{cfg['n_scales']}/"
            f"{cfg['adapter']}/h{cfg['head_hidden']}/do{cfg['dropout']}/"
            f"lrm{cfg['backbone_lr_mult']}")


def jload(path, default):
    if os.path.isfile(path):
        with open(path) as f:
            return json.load(f)
    return default


def jsave(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, path)


def free_gpu():
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


def metrics_from_logits(lg, lb):
    lg, lb = torch.as_tensor(np.asarray(lg)), torch.as_tensor(np.asarray(lb))
    m = discrimination_metrics(lg, lb)
    m["ece"] = expected_calibration_error(lg, lb)
    return {k: float(v) for k, v in m.items()}


def fit_on_training_cohorts(builder, held_out, seed, lr):
    """Same protocol as the paper's LODO runs: train on the two other cohorts
    (15% held back for temperature scaling), nothing from held_out."""
    _seed_everything(seed)
    tr_full = manifest.index[manifest["dataset"] != held_out].to_numpy()
    te = manifest.index[manifest["dataset"] == held_out].to_numpy()
    tr, cal = _split_train_calib(tr_full, seed=42)
    model, temp = train_model(builder(), images_full, labels, tr, cal, DEVICE,
                              epochs=FINAL_EPOCHS, lr=lr, batch_size=BATCH_SIZE)
    return model, temp, te


def predict(model, imgs, idx, temp):
    ds = BreastUSDataset(imgs, labels, idx, augment=False)
    lg, lb = get_logits_labels(model, DataLoader(ds, batch_size=64), DEVICE)
    return (lg / temp).numpy(), lb.numpy()


print(f"[plan] parts {RUN_PARTS}; this session stops after {MAX_MINUTES} min "
      f"and resumes on the next run.")

# =============================================================================
# PART A -- lesion-box sensitivity, latency, memory           (Reviewer 2.10)
# =============================================================================
CONDITIONS = [("reference (10% margin)", None),
              ("tighter box x0.8", ("scale", 0.8)),
              ("looser box x1.25", ("scale", 1.25)),
              ("looser box x1.5", ("scale", 1.5)),
              ("box shifted 10%", ("shift", 0.10)),
              ("box shifted 20%", ("shift", 0.20)),
              ("box shifted 30%", ("shift", 0.30)),
              ("no box (whole image)", ("full", None))]
A_MODELS = {
    "ConvNeXt-Tiny plain (lr 1e-4)":
        (lambda h: timm.create_model("convnext_tiny", pretrained=True, num_classes=2), 1e-4),
    "Searched config (per fold)":
        (lambda h: build_from_config(ORIG[h]["multi_objective"], pretrained=True), 3e-4),
    "ResNet-18 (lr 3e-4)":
        (lambda h: build_resnet18(pretrained=True), 3e-4)}
ROI_CSV = os.path.join(RX, "roi_sensitivity.csv")
LAT_CSV = os.path.join(RX, "latency_memory.csv")


def as_cached(crop):
    # identical arithmetic to build_image_cache -> the reference condition
    # reproduces the training cache exactly (checked below)
    crop = cv2.resize(crop, (OUT_SIZE, OUT_SIZE), interpolation=cv2.INTER_AREA)
    return ((crop.astype(np.float32) / 255.0) * 255).astype(np.uint8)


def perturbed_versions(i):
    row = manifest.iloc[i]
    img = cv2.imread(row["image_path"], cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(row["mask_path"], cv2.IMREAD_GRAYSCALE) if isinstance(
        row["mask_path"], str) else None
    h, w = img.shape[:2]
    if mask is not None and mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    if mask is None:
        x0, y0, x1, y1 = 0, 0, w, h
    else:
        x0, y0, x1, y1 = _largest_component_bbox(mask)
    angle = np.random.RandomState(1000 + i).uniform(0, 2 * np.pi)  # one direction per image
    out = {}
    for name, spec in CONDITIONS:
        if spec is None:          # exactly what load_roi_image does
            crop = img[y0:y1, x0:x1] if (x1 > x0 and y1 > y0) else img
            out[name] = as_cached(crop if crop.size else img)
            continue
        if spec[0] == "full":
            box = (0, 0, w, h)
        else:
            bw, bh = x1 - x0, y1 - y0
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            if spec[0] == "scale":
                bw, bh = bw * spec[1], bh * spec[1]
            else:
                cx += spec[1] * bw * np.cos(angle)
                cy += spec[1] * bh * np.sin(angle)
            box = (int(round(cx - bw / 2)), int(round(cy - bh / 2)),
                   int(round(cx + bw / 2)), int(round(cy + bh / 2)))
        X0, Y0 = max(0, box[0]), max(0, box[1])
        X1, Y1 = min(w, box[2]), min(h, box[3])
        crop = img[Y0:Y1, X0:X1] if (X1 - X0 >= 8 and Y1 - Y0 >= 8) else img
        out[name] = as_cached(crop)
    return out


def part_a():
    rows = pd.read_csv(ROI_CSV).to_dict("records") if os.path.isfile(ROI_CSV) else []
    done = {(r["model"], r["held_out"]) for r in rows}
    todo = [(m, h) for m in A_MODELS for h in COHORTS if (m, h) not in done]
    if todo:
        if not time_left(15):
            return False
        print(f"\n[A] re-cropping {len(manifest)} images under {len(CONDITIONS)} "
              f"box conditions (one pass over Drive) ...", flush=True)
        t0 = time.time()
        cond = {name: np.zeros_like(images_full) for name, _ in CONDITIONS}
        for i in range(len(manifest)):
            for name, arr in perturbed_versions(i).items():
                cond[name][i] = arr
            if (i + 1) % 500 == 0:
                print(f"    {i+1}/{len(manifest)} [{time.time()-t0:.0f}s]", flush=True)
        ref = cond[CONDITIONS[0][0]].astype(int)
        diff = np.abs(ref - images_full.astype(int))
        same = (diff.reshape(len(diff), -1).max(1) == 0).mean()
        print(f"[A] check: reference condition vs training cache -> max pixel "
              f"difference {diff.max()}, identical images {same:.1%}"
              + ("" if same == 1 else "   <-- tell Claude about this"))
        for mname, h in todo:
            if not time_left(6):
                return False
            builder, lr = A_MODELS[mname]
            t1 = time.time()
            model, temp, te = fit_on_training_cohorts(lambda: builder(h), h, 42, lr)
            for cname, _ in CONDITIONS:
                lg, lb = predict(model, cond[cname], te, temp)
                r = metrics_from_logits(lg, lb)
                r.update(model=mname, held_out=h, condition=cname)
                rows.append(r)
            pd.DataFrame(rows).to_csv(ROI_CSV, index=False)
            print(f"[A] {mname} | held out {h}: done [{time.time()-t1:.0f}s]", flush=True)
            del model
            free_gpu()
        del cond
    if not os.path.isfile(LAT_CSV):
        part_a_latency()
    return True


def part_a_latency():
    nets = {"ConvNeXt-Tiny plain": lambda: timm.create_model("convnext_tiny", pretrained=False, num_classes=2),
            "ResNet-18": lambda: build_resnet18(pretrained=False),
            "EfficientNet-B0": lambda: build_efficientnet_b0(pretrained=False)}
    for h in COHORTS:
        cfg = ORIG[h]["multi_objective"]
        nets[f"Searched ({short(cfg)})"] = (lambda cfg=cfg: build_from_config(cfg, pretrained=False))
    rows = []
    for name, build in nets.items():
        model = build().to(DEVICE).eval()
        n_params = sum(p.numel() for p in model.parameters())
        x1 = torch.randn(1, 3, OUT_SIZE, OUT_SIZE, device=DEVICE)
        x64 = torch.randn(64, 3, OUT_SIZE, OUT_SIZE, device=DEVICE)
        sync = torch.cuda.synchronize if DEVICE == "cuda" else (lambda: None)
        with torch.no_grad():
            for _ in range(10):
                model(x1)
            sync(); t = time.time()
            for _ in range(50):
                model(x1)
            sync(); lat_ms = (time.time() - t) / 50 * 1000
            if DEVICE == "cuda":
                torch.cuda.reset_peak_memory_stats()
            for _ in range(3):
                model(x64)
            sync(); t = time.time()
            for _ in range(10):
                model(x64)
            sync(); thr = 640 / (time.time() - t)
            inf_mem = torch.cuda.max_memory_allocated() / 2**20 if DEVICE == "cuda" else float("nan")
        # one training step at the paper's batch size, mixed precision
        model.train()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
        if DEVICE == "cuda":
            torch.cuda.reset_peak_memory_stats()
        xb = torch.randn(BATCH_SIZE, 3, OUT_SIZE, OUT_SIZE, device=DEVICE)
        yb = torch.randint(0, 2, (BATCH_SIZE,), device=DEVICE)
        with torch.autocast(device_type="cuda", enabled=(DEVICE == "cuda")):
            loss = torch.nn.functional.cross_entropy(model(xb), yb)
        loss.backward(); opt.step()
        tr_mem = torch.cuda.max_memory_allocated() / 2**20 if DEVICE == "cuda" else float("nan")
        rows.append({"model": name, "params_M": n_params / 1e6,
                     "latency_ms_batch1": lat_ms, "throughput_img_s_batch64": thr,
                     "peak_mem_MB_inference_b64": inf_mem,
                     "peak_mem_MB_train_step_b32": tr_mem,
                     "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu"})
        print(f"[A] {name}: {n_params/1e6:.1f}M params, {lat_ms:.1f} ms/image, "
              f"{thr:.0f} img/s, {inf_mem:.0f} MB inference, {tr_mem:.0f} MB training")
        del model, opt
        free_gpu()
    pd.DataFrame(rows).to_csv(LAT_CSV, index=False)


# =============================================================================
# PARTS B and C -- search stability and random search          (Reviewer 2.3)
# =============================================================================
SEARCH_CSV = os.path.join(RX, "search_runs.csv")
EXT_CSV = os.path.join(RX, "external_eval.csv")


def stage_a_split(held_out):
    pool_idx = manifest.index[manifest["dataset"] != held_out].to_numpy()
    sub = manifest.loc[pool_idx].reset_index(drop=True)
    tr_rel, va_rel = patient_stratified_kfold(sub, n_splits=5, seed=SEED)[0]
    conf = [(pool_idx[a], pool_idx[b])
            for a, b in patient_stratified_kfold(sub, n_splits=CONFIRM_FOLDS, seed=SEED)]
    return (pool_idx[tr_rel], pool_idx[va_rel]), conf


def original_sample():
    """The 32 configurations the published search drew (sampling seed SEED)."""
    random.seed(SEED)
    pool, seen = [], set()
    while len(pool) < N_INIT:
        cfg = sample_config()
        if ckey(cfg) in seen:
            continue
        seen.add(ckey(cfg))
        pool.append(cfg)
    return pool


def random_search_stage_a(held_out, split, log_path):
    """Equal budget: successive halving spends N_INIT*INIT_EPOCHS per round over
    MAX_ROUNDS rounds; random search spends the same epochs training candidates
    once at the highest fidelity successive halving uses."""
    budget = sum((N_INIT // ETA ** r) * INIT_EPOCHS * ETA ** r for r in range(MAX_ROUNDS))
    full_ep = INIT_EPOCHS * ETA ** (MAX_ROUNDS - 1)
    n_rs = budget // full_ep
    pool = original_sample()
    orig = jload(os.path.join(PER_FOLD_DIR, f"stageA_{held_out}.json"), None)
    reuse = {}
    if orig:
        assert {ckey(r["cfg"]) for r in orig["history"][0]["results"]} == {ckey(c) for c in pool}, \
            "regenerated sample does not match the saved search"
        last = orig["history"][-1]
        if last["epochs"] == full_ep:      # same split, same fidelity -> reuse
            reuse = {ckey(r["cfg"]): r for r in last["results"]}
    log = jload(log_path, {"budget_epochs": budget, "fidelity_epochs": full_ep,
                           "n_candidates": n_rs, "results": []})
    done = {ckey(r["cfg"]) for r in log["results"]}
    for cfg in pool[:n_rs]:
        if ckey(cfg) in done:
            continue
        if ckey(cfg) in reuse:
            r = dict(reuse[ckey(cfg)]); r["reused_from_successive_halving"] = True
        else:
            if not time_left(4):
                return None
            m, n_train = _fit_and_score(cfg, images_full, labels, split[0], split[1],
                                        full_ep, DEVICE, BATCH_SIZE)
            r = {"cfg": cfg, "metrics": m, "trainable": int(n_train), "epochs": full_ep}
            print(f"   [RS {len(log['results'])+1:>2}/{n_rs}] {short(cfg)} -> "
                  f"auroc={m['auroc']:.3f}", flush=True)
        log["results"].append(r)
        jsave(log_path, log)
    ranked = sorted(log["results"], key=lambda r: -(r["metrics"]["auroc"]
                    if r["metrics"]["auroc"] == r["metrics"]["auroc"] else -1))
    return ranked[:N_FINAL]


def run_search(strategy, sseed, held_out):
    tag = f"{strategy}_s{sseed}"
    sel_path = os.path.join(RX, f"selection_{tag}_{held_out}.json")
    sel = jload(sel_path, None)
    if sel is not None:
        return sel
    if not time_left(SEARCH_MINUTES):
        return None
    a_log = os.path.join(RX, f"stageA_{tag}_{held_out}.json")
    b_log = os.path.join(RX, f"stageB_{tag}_{held_out}.json")
    fresh = not (os.path.isfile(a_log) or os.path.isfile(b_log))
    print(f"\n{'='*74}\n=== {tag}: search with {held_out} held out "
          f"({'successive halving' if strategy == 'sh' else 'random search'}, "
          f"sampling seed {sseed})\n{'='*74}", flush=True)
    split, confirm_folds = stage_a_split(held_out)
    t0 = time.time()
    if strategy == "sh":
        survivors, _ = successive_halving(
            images_full, labels, split, n_init=N_INIT, eta=ETA, init_epochs=INIT_EPOCHS,
            max_rounds=MAX_ROUNDS, n_final=N_FINAL, device=DEVICE,
            batch_size=BATCH_SIZE, seed=sseed, log_path=a_log)
    else:
        survivors = random_search_stage_a(held_out, split, a_log)
        if survivors is None:
            return None
    t_a = (time.time() - t0) / 60
    # Stage B: reuse finished Stage-B evaluations of the same configuration
    # (same folds, same epochs) from the published search -> no retraining
    if not os.path.isfile(b_log):
        old = jload(os.path.join(PER_FOLD_DIR, f"stageB_{held_out}.json"), [])
        surv = {ckey(s["cfg"]): s for s in survivors}
        pre = []
        for r in old:
            if ckey(r["cfg"]) in surv:
                r = {k: r[k] for k in ("cfg", "fold_summary", "flops", "params")}
                r["proxy_score"] = float(surv[ckey(r["cfg"])]["metrics"]["auroc"])
                pre.append(r)
        if pre:
            jsave(b_log, pre)
            print(f"[B] reusing {len(pre)} Stage-B evaluation(s) from the published search")
    t1 = time.time()
    results, best_mo, best_acc = confirm_with_kfold(
        survivors, images_full, labels, confirm_folds, epochs=CONFIRM_EPOCHS,
        device=DEVICE, batch_size=BATCH_SIZE, log_path=b_log)
    t_b = (time.time() - t1) / 60
    corr = lowfidelity_vs_final_correlation(results)
    sel = {"tag": tag, "strategy": strategy, "sampling_seed": sseed, "held_out": held_out,
           "multi_objective": best_mo["cfg"], "accuracy_only": best_acc["cfg"],
           "stageB": [{"cfg": r["cfg"], "mo": r["mo_normalized"], **r["fold_summary"],
                       "params": r["params"]} for r in results],
           "lowfidelity_rho": corr["spearman_rho"],
           "minutes_stageA": t_a, "minutes_stageB": t_b, "timed_in_one_session": fresh}
    jsave(sel_path, sel)
    print(f"[{tag}] {held_out}: selected {short(best_mo['cfg'])} "
          f"(Stage A {t_a:.0f} min, Stage B {t_b:.0f} min)", flush=True)
    return sel


def external_eval(tag, cfg, held_out):
    """Train the selected configuration on the two training cohorts, test on
    the held-out one; reuse published predictions when it is the same config."""
    rows = []
    for s in EVAL_SEEDS:
        f = None
        for which, slug in (("multi_objective", "proposed__per_fold_search"),
                            ("accuracy_only", "ablation__per_fold_acc_only")):
            cand = os.path.join(PER_FOLD_DIR, f"pred_{slug}_{s}_{held_out}.npz")
            if ckey(cfg) == ckey(ORIG[held_out][which]) and os.path.isfile(cand):
                f = cand
        f = f or os.path.join(RX, f"pred_cfg{chash(cfg)}_{s}_{held_out}.npz")
        if not os.path.isfile(f):
            if not time_left(6):
                return None
            t0 = time.time()
            model, temp, te = fit_on_training_cohorts(
                lambda: build_from_config(cfg, pretrained=True), held_out, s, 3e-4)
            lg, lb = predict(model, images_full, te, temp)
            np.savez_compressed(f, logit=lg, label=lb, index=te)
            del model
            free_gpu()
            print(f"   [ext] {tag} {held_out} seed {s}: trained [{time.time()-t0:.0f}s]", flush=True)
        z = np.load(f)
        m = metrics_from_logits(z["logit"], z["label"])
        m.update(tag=tag, held_out=held_out, seed=s, cfg=short(cfg),
                 reused=os.path.dirname(f) == PER_FOLD_DIR)
        rows.append(m)
    return rows


def part_search(strategy, sseed):
    ext = pd.read_csv(EXT_CSV).to_dict("records") if os.path.isfile(EXT_CSV) else []
    have = {(r["tag"], r["held_out"]) for r in ext}
    tag = f"{strategy}_s{sseed}"
    for h in COHORTS:
        sel = run_search(strategy, sseed, h)
        if sel is None:
            return False
        if (tag, h) not in have:
            rows = external_eval(tag, sel["multi_objective"], h)
            if rows is None:
                return False
            ext += rows
            pd.DataFrame(ext).to_csv(EXT_CSV, index=False)
    return True


# =============================================================================
# RUN
# =============================================================================
# the published selections' external results, from the saved predictions (no training)
_ext = pd.read_csv(EXT_CSV).to_dict("records") if os.path.isfile(EXT_CSV) else []
if not any(r["tag"] == "sh_s42" for r in _ext):
    for h in COHORTS:
        _ext += external_eval("sh_s42", ORIG[h]["multi_objective"], h)
    pd.DataFrame(_ext).to_csv(EXT_CSV, index=False)

status = {}
for part in RUN_PARTS:
    if part == "A":
        status[part] = part_a()
    elif part in EXTRA_SAMPLING_SEEDS:
        status[part] = part_search("sh", EXTRA_SAMPLING_SEEDS[part])
    elif part == "C":
        status[part] = part_search("rs", SEED)
    print(f"\n[status] part {part}: {'done' if status[part] else 'not finished'} "
          f"({minutes():.0f} min this session)", flush=True)
    if not status[part]:
        print("[budget] re-run this cell to continue.")
        break

# ----------------------------------------------------------------- summary --
rows = []
for f in sorted(os.listdir(RX)):
    if f.startswith("selection_") and f.endswith(".json"):
        s = jload(os.path.join(RX, f), None)
        rows.append({"search": s["tag"], "held_out": s["held_out"],
                     "selected (multi-objective)": short(s["multi_objective"]),
                     "minutes A+B": s["minutes_stageA"] + s["minutes_stageB"],
                     "timed_in_one_session": s["timed_in_one_session"]})
if rows:
    S = pd.DataFrame(rows)
    for h in COHORTS:
        S.loc[len(S)] = {"search": "sh_s42", "held_out": h,
                         "selected (multi-objective)": short(ORIG[h]["multi_objective"])}
    if os.path.isfile(EXT_CSV):
        E = pd.read_csv(EXT_CSV)
        S = S.merge(E.groupby(["tag", "held_out"]).auroc.mean().rename("external AUROC (3 seeds)"),
                    left_on=["search", "held_out"], right_index=True, how="left")
    ref = {}
    for h in COHORTS:
        v = [metrics_from_logits(*[np.load(os.path.join(
                PER_FOLD_DIR, f"pred_{p}_{s}_{h}.npz"))[k] for k in ("logit", "label")])["auroc"]
             for s in EVAL_SEEDS for p in ["convnext_tiny__pretrained__lr_0_0001"]]
        ref[h] = np.mean(v)
    S["plain ConvNeXt (same seeds)"] = S.held_out.map(ref)
    S.to_csv(SEARCH_CSV, index=False)
    print("\n=== search selections ===")
    print(S.sort_values(["held_out", "search"]).round(4).to_string(index=False))
if os.path.isfile(ROI_CSV):
    R = pd.read_csv(ROI_CSV)
    print("\n=== external AUROC under lesion-box errors (mean over held-out cohorts) ===")
    print(R.pivot_table(index="condition", columns="model", values="auroc")
            .reindex([c for c, _ in CONDITIONS]).round(4).to_string())
if os.path.isfile(LAT_CSV):
    print("\n=== latency and memory ===")
    print(pd.read_csv(LAT_CSV).round(2).to_string(index=False))

if all(status.get(p, False) for p in RUN_PARTS):
    zpath = os.path.join(OUTPUT_DIR, "revision_experiments.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(RX)):
            if not f.endswith(".tmp"):
                z.write(os.path.join(RX, f), f)
    print(f"\nALL DONE -> {zpath}")
    try:
        from google.colab import files
        files.download(zpath)
    except Exception:
        print("Automatic download failed - get the zip from Drive at the path above.")
