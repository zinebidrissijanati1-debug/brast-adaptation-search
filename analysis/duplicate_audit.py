"""
Exhaustive duplicate / cross-cohort overlap audit of the pooled BUS manifest.
Addresses Editor point 1 and Reviewer 2 point 5.

Compares ALL image pairs (not a hash-screened subset): each ROI crop is reduced
to a 32x32 zero-mean unit-variance descriptor, and the full normalised
cross-correlation matrix is obtained as one matrix product. Pairs above the
threshold are grouped into connected components ("same lesion") and reported
per cohort.

Run in Colab after the manifest/cache cell, or standalone with the .npz path.
CPU only, under a minute.
"""
import numpy as np, cv2, collections, json, os, sys

def audit(images, cohorts, thresholds=(0.99, 0.97, 0.95, 0.90), cluster_at=0.95,
          out_dir=None):
    N = images.shape[0]
    S = 32
    X = np.stack([cv2.resize(images[i], (S, S),
                             interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
                  for i in range(N)])
    X -= X.mean(1, keepdims=True)
    X /= (X.std(1, keepdims=True) + 1e-6)
    C = (X @ X.T) / (S * S)
    U = np.triu(C, 1)
    print(f"exhaustive audit: {N*(N-1)//2:,} pairs compared\n")

    print(f"{'threshold':>10} {'pairs':>7} {'cross-cohort':>13}")
    summary = {}
    for t in thresholds:
        ii, jj = np.where(U > t)
        cross = int(sum(1 for a, b in zip(ii, jj) if cohorts[a] != cohorts[b]))
        summary[str(t)] = {"pairs": int(len(ii)), "cross_cohort": cross}
        print(f"{t:>10} {len(ii):>7} {cross:>13}")

    ii, jj = np.where(U > cluster_at)
    par = list(range(N))
    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for a, b in zip(ii, jj):
        ra, rb = find(a), find(b)
        if ra != rb: par[ra] = rb
    cl = collections.defaultdict(set)
    for a, b in zip(ii, jj):
        cl[find(a)].add(int(a)); cl[find(a)].add(int(b))
    clusters = [sorted(v) for v in cl.values()]
    clusters.sort(key=len, reverse=True)

    n_imgs = sum(len(c) for c in clusters)
    print(f"\n{len(clusters)} duplicate cluster(s) at NCC > {cluster_at}, "
          f"{n_imgs} images ({n_imgs/N*100:.2f}% of the pooled set)")
    per = collections.Counter()
    for c in clusters:
        for i in c: per[cohorts[i]] += 1
    for k in sorted(set(cohorts)):
        tot = int(np.sum(np.array(cohorts) == k))
        print(f"   {k:10s} {per[k]:3d} of {tot:4d} ({per[k]/tot*100:5.2f}%)")

    if out_dir:
        rows = []
        for ci, c in enumerate(clusters):
            for i in c:
                rows.append({"cluster": ci, "index": i, "cohort": cohorts[i]})
        import pandas as pd
        pd.DataFrame(rows).to_csv(
            os.path.join(out_dir, "table_duplicate_clusters.csv"), index=False)
        json.dump({"summary": summary, "n_clusters": len(clusters),
                   "n_images": n_imgs, "per_cohort": dict(per),
                   "cluster_threshold": cluster_at},
                  open(os.path.join(out_dir, "duplicate_audit.json"), "w"),
                  indent=2)
        print(f"\nsaved to {out_dir}")
    return clusters


def group_duplicates_in_manifest(manifest, clusters):
    """Give every image in a duplicate cluster the SAME patient_id, so
    StratifiedGroupKFold can never split a lesion across train and validation.
    Use this before building the in-distribution folds."""
    man = manifest.copy()
    pid = man["patient_id"].astype(str).values.copy()
    for ci, c in enumerate(clusters):
        for i in c:
            pid[i] = f"dupcluster_{ci}"
    man["patient_id"] = pid
    man["patient_id_reliable"] = man["patient_id_reliable"] | \
        man["patient_id"].str.startswith("dupcluster_")
    print(f"[dedup] {sum(len(c) for c in clusters)} images regrouped into "
          f"{len(clusters)} lesion groups")
    return man


if __name__ == "__main__":
    # standalone: python duplicate_audit.py roi_cache_224.npz
    z = np.load(sys.argv[1], allow_pickle=False)
    images = z["images"]
    BOUNDS = {"BUSBRA": (0, 1875), "BUSI_WHU": (1875, 2802), "BUSI": (2802, 3449)}
    coh = np.empty(images.shape[0], dtype=object)
    for k, (a, b) in BOUNDS.items(): coh[a:b] = k
    audit(images, coh, out_dir=os.path.dirname(sys.argv[1]) or ".")
