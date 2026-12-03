# Reproducibility materials

## Files

- `inputs/`: raw workbook, common 126/32 partition, 12-feature order and ten CV folds.
- `code/`: AutoGluon, four baseline, cached metric and SHAP plotting entry points.
- `results/<model>/`: saved baseline pipeline, final parameters, 200 CV trials and predictions.
- `autogluon_reference/`: executed AutoGluon source, log, environment and SHAP/prediction caches.
- `reports/`: final test/train/OOF metrics, parameters and recorded environment.
- `publication_figures/sources/`: Origin project and Python/JavaScript/SVG figure sources.
- `../image/`: all ten final manuscript figures.

## Environments

AutoGluon: Python 3.9.25; use `requirements_AutoGluon_reference.txt`.
Baselines: Python 3.13.5; use `requirements_baselines.txt`.
These are separate recorded environments. AutoGluon pandas import was 2.3.1;
its distribution metadata recorded 2.3.3. Both original records are retained.
Numerical plotting versions are in
`publication_figures/sources/Figures4_6/reference_reports/plotting_environment.json`.
Figure 1 requires Origin 2026. SVG rendering requires Node.js, sharp 0.35.5,
and the Times New Roman and Arial fonts. Rebuilding Figures 2/3 from JavaScript
also needs Python with Pillow; set `PYTHON` to the intended Python executable.

## Read saved results

Run from this directory:

```sh
python code/autogluon_verified_workflow.py verify-cache
python code/export_metrics.py --output-dir ../metrics_check
```

To predict with the paired complete AutoGluon model, in its recorded environment:

```sh
python code/autogluon_verified_workflow.py predict-saved-model --model-path ../AutoGluon_model_v1.0.0/model_seed20 --output-dir ../prediction_check
```

To render figures from saved numbers or SVGs:

```sh
python publication_figures/sources/Figures4_6/code/export_scientific_figures.py --output-dir ../figures4_6
python code/SHAP_cached_export_16cm_600dpi.py --output-dir ../figures7_9
node publication_figures/sources/render_svg.cjs ../figures2_3_10
```

Output directories for prediction/plotting must be new or empty.

## Optional fresh training

```sh
python code/create_fresh_run.py --dest ../baseline_fresh_run
python ../baseline_fresh_run/code/launch_all.py --init-points 20 --n-iter 180
python code/autogluon_verified_workflow.py train --output-dir ../autogluon_fresh_run
```

Saved baselines: split/CV/optimizer seeds 20, estimator seed 0, NumPy seed 42;
ten shuffled training folds, 20 initialization points + 180 Bayesian iterations,
minimum unweighted mean fold MAE. StandardScaler is fitted within each fold.
AutoGluon used R² selection, best_quality, ten bagging folds, one bagging set,
and zero additional main-fit stacking levels after dynamic stacking assessment.
Its final weights are LightGBM_r188_BAG_L1=0.625 and XGBoost_BAG_L1=0.375.
Kernel SHAP explains all 158 specimens, with 20 weighted training-set k-means
centres and nsamples=500. Additional fresh fits need not be numerically identical.

The scripts in `autogluon_reference/` are preserved execution evidence and retain
original machine paths; the portable entry point is `code/autogluon_verified_workflow.py`.
The model is a verified reproduction, as described in the repository README.
Figures 2/3 contain conceptual stacking text and illustrative graphics; actual fit
settings and SHAP ranks are recorded in the logs and Tables 5/Figures 8–9.
Figure 10 is a visual reconstruction; runnable GUI source was not recovered.
