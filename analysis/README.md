# Analysis scripts

All scripts read the files in `results/` (paths in `paths.py`) and write to
`analysis/output/`. They need only a CPU. Tested with Python 3.13, NumPy 2.5,
pandas 3.0, SciPy 1.18, scikit-learn 1.9, Matplotlib 3.11 and OpenCV 5.0.

| Script | Produces |
|---|---|
| `main_statistics.py` | Tables 4 and 5 (H1-H3, S1-S5): external AUROC per cohort, accuracy, ECE, operating points, five-seed ensembles, two-level bootstrap with Holm adjustment, seed-level and leave-one-seed-out tests |
| `figures_main.py` | Fig. 2 (ROC curves), Fig. 3 (selection signals), confusion matrices of the first seven models (Supplementary Table S5) |
| `selection_signals.py` | external AUROC of each selection rule (random, multi-objective, in-distribution, cross-cohort, oracle) and the Spearman correlations reported with Fig. 3 |
| `selection_sensitivity.py` | sensitivity of the multi-objective selection to weights, normalisation and candidate pool (Supplementary Table S4) |
| `supplementary_tables.py` | Supplementary Tables S1-S4, S6, S7, S11, S12 and the statistics of Supplementary Note 1 |
| `revision_experiments_numbers.py` | numbers on lesion-box errors and computational cost quoted in Results |
| `pathology_input_analysis.py` | pre-specified analysis of the pathology-aware input experiment (P1, P2 and exploratory comparisons) |
| `revision_supplement.py` | Supplementary Tables S5 (input variants), S8-S10, S13, S14 and Fig. S1 |
| `cohort_fingerprint.py` | image properties per crop and the cohort classifier (Table 2, Supplementary Table S7); needs `roi_cache_224.npz` |
| `duplicate_audit.py` | near-duplicate audit over all image pairs (Supplementary Table S6); needs `roi_cache_224.npz` |

`roi_cache_224.npz` (the 224 x 224 lesion crops) is not included because it is derived
from the image datasets; the first notebook cell writes it to `OUTPUT_DIR`.
`common.py` and `final_common.py` load the prediction files and check that every file
for a cohort lists the same images in the same order.
