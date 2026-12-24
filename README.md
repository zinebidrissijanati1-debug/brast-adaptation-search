# Backbone choice and ensembling, not automated adaptation search, improve cross-cohort breast ultrasound classification

Code, per-image predictions and analysis scripts for the article of the same title
by Zineb Idrissi Janati and Hakim El Fadili (LIASSE, ENSAF, Sidi Mohamed Ben Abdellah
University, Fez, Morocco).

The study asks whether an automated search over adaptations of ImageNet-pretrained
networks improves benign-versus-malignant classification of breast ultrasound lesions
on cohorts that were not used for development. Each of three public cohorts (BUS-BRA,
BUSI-WHU, BUSI; 3,449 lesion images) is held out in turn (leave-one-dataset-out), the
search is repeated inside each training partition, and every model is trained with
five seeds.

## Contents

| Folder | What it holds |
|---|---|
| `notebooks/` | The Google Colab notebooks that were run (training, search, evaluation). |
| `colab_cells/` | Clean copies of the main Colab cells, in the order they were run. |
| `analysis/` | Scripts that compute every number, table and figure of the article from the saved predictions (CPU only). |
| `results/` | Saved outputs of the notebooks: per-image predictions, search logs, configurations and result tables. |

## Data

The three cohorts are public and are not redistributed here:

- BUSI: Al-Dhabyani W. *et al.*, Data in Brief 28, 104863 (2020), https://doi.org/10.1016/j.dib.2019.104863
- BUS-BRA: Gómez-Flores W. *et al.*, Medical Physics 51, 3110-3123 (2024), https://doi.org/10.1002/mp.16812
- BUSI-WHU: Huang J. *et al.*, Mendeley Data V3 (2023), https://doi.org/10.17632/k6cpmwybk3.3

The first notebook cell (`colab_cells/01_perfold_leakage_free_search.py`) expects the
folder layouts described in its `index_busbra`, `index_busi_whu` and `index_busi`
functions and sets the paths in its CONFIG block.

## Reproducing the experiments (GPU)

The experiments ran on Google Colab with one NVIDIA T4 GPU. Run the first cell, then
the others in order in the same runtime; each cell is resumable and writes to
`OUTPUT_DIR` on Google Drive. `results/nas_breast_us_results_v2` is a copy of that
folder (without the image cache and the model checkpoint).

| Cell | Produces | Used for |
|---|---|---|
| `01_perfold_leakage_free_search.py` | lesion crops and image cache; Stage A/B search inside each training partition; LODO models | search logs, `perfold_configs.json`, predictions of the searched configurations |
| `02_convnext_tiny_baseline.py` | plain ConvNeXt-Tiny, learning rate 1e-4 | Tables 4-5 |
| `03_learning_rate_check.py` | ResNet-18 and EfficientNet-B0 at 1e-4 | Table 5 (S1, S4, S5), Supplementary Table S11 |
| `04_selection_signal_pilot.py` | finalists retrained and tested; cross-cohort validation | Fig. 3, Supplementary Tables S2 and S4 |
| `05_internal_vs_external.py` | internal out-of-fold predictions per cohort | Supplementary Table S3 |
| `06_revision_experiments.py` | repeated searches, random search, lesion-box errors, cost | Supplementary Tables S8-S10 |
| `07_pathology_input_test.py` | pre-specified pathology-aware input experiment | Tables 4-5 (P1, P2), Supplementary Tables S13-S14, Fig. S3 |

The design and analysis of the pathology-aware input experiment were written to
`results/nas_breast_us_results_v2/perfold_search/pathology_input_test/analysis_plan.json`
before its first training run; the cell refuses to run if the settings change.

## Reproducing the statistics (CPU, a few minutes)

```bash
pip install -r requirements.txt
bash analysis/run_all.sh          # or run any script in analysis/ on its own
```

Outputs are written to `analysis/output/`. See `analysis/README.md` for which script
produces which table, figure or number.

## Prediction files

Each `pred_<model>_<seed>_<held-out cohort>.npz` contains `logit` (temperature-scaled
logits, benign and malignant), `label` (0 benign, 1 malignant) and `index` (row of the
image manifest built by the first cell: BUS-BRA, then BUSI-WHU, then BUSI). All files
for a cohort share the same images in the same order.

## Licence

Code: MIT (see `LICENSE`). Result files in `results/`: CC BY 4.0 (see `results/LICENSE.txt`).

## Citation

Please cite the article and this archive (see `CITATION.cff`).

Parts of the code were drafted with the help of an AI assistant (Claude, Anthropic);
see the AI-use statement in the article.
