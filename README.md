# Forecasting a crop-residue index (NDTI) across Maharashtra

DS 340W (Penn State), Group 9: Harsh Rathi and Tianhao Wang.

Code, result files and the final report for forecasting the Normalized Difference Tillage Index (NDTI), a
Sentinel-2 residue-cover proxy, one to three dekads ahead on post-harvest cropland across Maharashtra. The
report is `report/DS340W_Group9_Final_Report.pdf`.

## Layout

| Path | Contents |
|---|---|
| `pipelines/mh_grid.py` | 0.25 degree statewide grid (479 cells), super-block split (seed 340) |
| `pipelines/ndti_plan.py` | block selection (cropland share at least 30%, per division) -> `results_v2/ndti_local/plan.json` |
| `pipelines/ndti_cube_v2.py` | dekadal Sentinel-2 cubes (Earth Search L2A, 12.8 km window per block, 20 m) |
| `pipelines/fetch_weather_v2.py`, `fetch_chirps.py` | ERA5-family daily weather (Open-Meteo) and CHIRPS (ClimateSERV) per block |
| `pipelines/final_eval.py` | baselines (persistence, non-green persistence, 6-dekad mean, seasonal persistence, climatology), ridge, quantile GBM and weather variants -> `results_v2/final/rows.csv`, `fit.json` |
| `pipelines/final_neural.py` | ConvLSTM and the official Earthformer, seeds 340-342 -> `neural_rows.csv`, `neural_runs.json` |
| `pipelines/final_analyze.py` | pooled metrics, block-level Wilcoxon tests, super-block bootstrap -> `summary.json`, `final_numbers.tex`, results figure |
| `pipelines/final_extra.py` | additional test-block checks, per-lead tests, calibration by lead, green-last terciles, training details -> `final_numbers_extra.tex`, `extra.json` |
| `report/` | LaTeX source and PDF; `report/scripts/` regenerates the report-only macros (`final_numbers_report.tex`), the pixel-level green-last split (`green_gain.py`) and both figures |
| `results_v2/final/` | per-unit result rows for every model and seed, run metadata, summaries and macro files |
| `results_v2/final/archive_earthformer_lr1e-3/` | archived first Earthformer configuration (diverged; excluded from all results) |
| `logs/` | evaluation, training and analysis logs of the final runs |
| `EXPERIMENT_PROTOCOL.md` | the protocol fixed before training |

Every number in the report is a LaTeX macro written by `final_analyze.py`, `final_extra.py` or
`report/scripts/report_macros.py` from the files in `results_v2/final/`.

## Reproducing

### 1. Environment

Python 3.13. From the repository root:

```bash
python -m venv .venv && source .venv/bin/activate      # or a conda environment with Python 3.13
pip install -r requirements.txt
# Earthformer (official repository, pinned commit), needed only by final_neural.py
git clone https://github.com/amazon-science/earth-forecasting-transformer.git ext/earthformer
git -C ext/earthformer checkout 7732b03
```

The neural models need a CUDA GPU (the reported runs used one 12 GB RTX 3060; six runs took about 26 GPU hours).
Everything else runs on CPU.

On NCSA Delta the environment used for the submitted runs is already built. For the CPU steps:

```bash
source /projects/bidp/hrathi1/cbg_biomass/venv/bin/activate
```

For the neural models (PyTorch 2.8 with CUDA), on a GPU node:

```bash
source /projects/bidp/hrathi1/cbg_biomass/venv_models/bin/activate
```

The quick check in Section 3 was run with the CPU environment on Delta and reproduced every macro.

### 2. Data location

The Sentinel-2 cubes, weather files and caches (about 18 GB) are not in the repository. All scripts read them from
one folder, set with an environment variable:

```bash
export DS340W_DATA=/path/to/ds340w_data      # default if unset: <repo>/local_data
```

**Data status at submission.** The processed data are staged on Delta in allocation `bidp` at
`/projects/bidp/hrathi1/ds340w_final/local_data`, readable by the allocation group. It holds the 426 block-season
Sentinel-2 cubes, the ERA5 and CHIRPS weather series, and the feature caches (about 18 GB). Set
`export DS340W_DATA=/projects/bidp/hrathi1/ds340w_final/local_data` to use it. If that path is unavailable:

- Section 3 reproduces every number in the report from the result files included here, with no data.
- Section 4 rebuilds the data from the open Sentinel-2, ERA5 and CHIRPS archives for exactly the blocks in
  `results_v2/ndti_local/plan.json`.

Expected layout inside `DS340W_DATA`:

| Folder | Contents | Written by |
|---|---|---|
| `harvest20/tasks.txt` | block and season pairs to download | `ndti_plan.py --tasks-only` |
| `harvest20v2/` | dekadal Sentinel-2 cubes `blk_<block>_<year>.npz` and cropland masks `wc_<block>.npy` | `ndti_cube_v2.py` |
| `weather/`, `weather_v2/` | daily weather per block | `fetch_chirps.py`, `fetch_weather_v2.py` |
| `cache_final/`, `neural_cache_v2/` | feature and tile caches | created by `final_eval.py`, `final_neural.py` |

The block selection (`results_v2/ndti_local/plan.json`) and the grid split are shipped, so the data can be rebuilt
for exactly the blocks in the report.

### 3. Quick check: every number in the report from the shipped result files (no data, no GPU, seconds)

```bash
pip install numpy==2.5.3 pandas==3.0.6 scipy==1.18.1 matplotlib==3.11.2   # or use the Delta CPU environment above
bash tools/check_reproduction.sh
```

The script reruns `final_analyze.py`, `final_extra.py` and `report/scripts/report_macros.py` and compares the
regenerated number macros with the shipped ones. Expected output ends with
`All report numbers reproduced exactly.` To redraw the results figure: `cd report/scripts && python fig_results.py`.

### 4. Full run from the data

```bash
cd pipelines
python ndti_plan.py --tasks-only            # writes $DS340W_DATA/harvest20/tasks.txt from the shipped plan.json
# skip the next two lines if DS340W_DATA already holds the cubes and weather files
N=5 bash ../tools/run_ndti_cubes_v2.sh "$DS340W_DATA/harvest20/tasks.txt"    # cubes (large download)
python fetch_weather_v2.py && python fetch_chirps.py
python final_eval.py                        # baselines, ridge, GBM and weather variants (CPU)
python final_neural.py --seeds 340 341 342 --epochs 12 --resume --skip-done   # ConvLSTM and Earthformer (GPU)
python final_analyze.py && python final_extra.py
cd ../report/scripts && python report_macros.py && python fig_results.py && python fig_study_area.py
cd .. && tectonic DS340W_Group9_Final_Report.tex
```

`final_analyze.py`, `final_extra.py`, `report_macros.py`, the figures and the report run from the shipped result
files alone. `green_gain.py` needs the test caches in `DS340W_DATA/cache_final/` and `models.pkl` (see below).
Re-selecting blocks from scratch (`python ndti_plan.py` without `--tasks-only`) needs a cropland-share file from
`ndti_local.py cropfrac` and is not needed to reproduce the report.

## Trained models

The trained models are attached to the
[`weights-v1` release](https://github.com/xyzmr114/ds340w/releases/tag/weights-v1) rather than committed:

- `convlstm_s34{0,1,2}_best.pt` and `earthformer_s34{0,1,2}_best.pt`: the checkpoints tested in the report
  (lowest validation pinball loss per run). Put them in `results_v2/final/neural_ckpt/`.
- `models.pkl`: the quantile GBMs, weather variants, ridge model and regional climatology from `final_eval.py`
  (scikit-learn 1.9.1). Put it in `results_v2/final/`.
- `SHA256SUMS.txt`: checksums for all of the above.

The release notes describe the checkpoint contents and show how to load them.

## Use of AI tools

Generative AI tools were used for copy editing, LaTeX formatting, and routine code assistance. The authors
designed the study, reviewed all outputs, and are responsible for the content.
