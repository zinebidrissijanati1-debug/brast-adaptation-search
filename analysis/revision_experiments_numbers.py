"""Numbers for the revised manuscript that come from the revision experiments.
Usage: python analysis/revision_experiments_numbers.py  [revision_experiments_dir pathology_input_test_dir]"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import paths

import sys, json, glob, os, numpy as np, pandas as pd
rx, pa = sys.argv[1:3] if len(sys.argv) > 2 else [str(paths.RX), str(paths.PA)]
pd.set_option("display.width", 220)
COH = ["BUSBRA", "BUSI_WHU", "BUSI"]
# ---------------- lesion-box sensitivity
R = pd.read_csv(f"{rx}/roi_sensitivity.csv")
order = R.condition.unique().tolist()
print("conditions:", order)
m = R.groupby(["condition", "model"]).auroc.mean().unstack()[sorted(R.model.unique())].reindex(order)
print("\nmean external AUROC over cohorts (seed 42):"); print(m.round(4).to_string())
print("\ndrop vs reference:"); print((m - m.iloc[0]).round(4).to_string())
pc = R.pivot_table(index=["condition"], columns=["model", "held_out"], values="auroc").reindex(order)
print("\nper cohort:"); print(pc.round(3).to_string())
nb = R[R.condition == order[-1]].groupby("model")[["sensitivity_malignant", "specificity_benign", "accuracy"]].mean()
rf = R[R.condition == order[0]].groupby("model")[["sensitivity_malignant", "specificity_benign", "accuracy"]].mean()
print("\nno box sens/spec/acc:"); print(nb.round(3).to_string()); print("reference:"); print(rf.round(3).to_string())
# ---------------- cost
rows = []
for f in sorted(glob.glob(f"{rx}/selection_*.json")):
    s = json.load(open(f))
    rows.append(dict(tag=s["tag"], held_out=s["held_out"], A=s["minutes_stageA"], B=s["minutes_stageB"],
                     total=s["minutes_stageA"] + s["minutes_stageB"], one_session=s["timed_in_one_session"]))
C = pd.DataFrame(rows); print("\nsearch timing:"); print(C.round(1).to_string(index=False))
sh = C[(C.tag.str.startswith("sh")) & C.one_session]
print(f"SH timed in one session: n={len(sh)}, min {sh.total.min():.1f}, max {sh.total.max():.1f}, mean {sh.total.mean():.1f}; "
      f"by cohort: " + ", ".join(f"{h}: " + "/".join(f"{v:.1f}" for v in sh[sh.held_out == h].total) for h in COH))
L = pd.read_csv(f"{rx}/latency_memory.csv"); print("\nlatency/memory:"); print(L.round(2).to_string(index=False))
P = pd.read_csv(f"{pa}/results.csv")
t = P[P.arm == "control"].groupby("held_out").minutes.agg(["min", "max", "mean"]) * 60
print("\nplain ConvNeXt-Tiny training+eval time per run (s), pathology test control arm:"); print(t.round(0).to_string())
print("all arms (s):"); print((P.groupby(["arm", "held_out"]).minutes.mean() * 60).round(0).unstack().to_string())
# ---------------- pathology-aware test descriptive
print("\norientation table:"); print(pd.read_csv(f"{pa}/lesion_orientation.csv").round(3).to_string(index=False))
plan = json.load(open(f"{pa}/analysis_plan.json")); print("\nplan written:", plan["written_before_first_training"])
print({k: plan[k] for k in ("fixed",)})
