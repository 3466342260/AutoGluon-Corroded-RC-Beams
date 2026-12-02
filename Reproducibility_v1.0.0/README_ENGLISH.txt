# Reproducibility materials — version 1.0.0

This local submission package was assembled on 2 December 2026. It contains the
accepted MAE-selected independent-baseline experiments and the verified 26-November
AutoGluon reproduction with cached predictions and SHAP values. The later R2-selected
baseline trial was not adopted and is not included. No training, tuning, model loading
or SHAP calculation was performed while preparing these archives.

## Start here

- `reports/Test_metrics_all_five_models.csv`: final five-model test metrics.
- `inputs/split_indices.json`: original saved 126/32 partition and 12-feature order.
- `code/autogluon_verified_workflow.py`: portable AutoGluon entry point.
- `code/baseline_common.py` and four `run_*.py` scripts: accepted baseline training implementation.
- `autogluon_reference/`: preserved original execution source, logs, metadata and caches.
- `results/`: four saved baseline pipelines, parameters, 200 CV candidate evaluations per model,
  train/test/OOF predictions and actual environment records.
- `publication_figures/`: latest ten images and the available Origin, Python and SVG/JavaScript sources.
- `PACKAGING_CHANGES.md`: exact packaging-only adaptations and remaining limitations.
- `provenance/`: historical comparison data and preserved original source readmes/plotting entries.

## Separate environments

AutoGluon: Python 3.9.25 and `requirements_AutoGluon_reference.txt`.
Independent baselines: Python 3.13.5 and `requirements_baselines.txt`.
These are recorded experiment environments, not versions inferred from the packaging runtime.
Retain the documented pandas import/distribution-metadata discrepancy (actual import 2.3.1,
model distribution metadata 2.3.3); see the original records. No dependencies were installed here.

## First verify preserved numbers (no training)

From this extracted folder, in the documented compatible environment:

    python code/autogluon_verified_workflow.py verify-cache

This reads cached predictions/SHAP and writes a verification report under `reports/`.
The package preparation also independently checked all five test metrics, saved split,
SHAP dimensions/additivity, all four trial counts, and saved-file checksums.

## Use the saved AutoGluon predictor

Extract the paired `AutoGluon_model_v1.0.0.zip` next to this extracted package.
Its predictor path is `../AutoGluon_model_v1.0.0/model_seed20`.
In the AutoGluon environment, using a new empty output directory:

    python code/autogluon_verified_workflow.py predict-saved-model --model-path ../AutoGluon_model_v1.0.0/model_seed20 --output-dir ../saved_model_prediction_check

The complete AutoGluon model is in that second archive; the four baseline model files
are already in this archive under `results/<model>/model_pipeline.joblib`.
Normal AutoGluon version checks remain enabled.

## Optional independent fresh experiments

Only use these commands if deliberately starting a new training run:

    python code/create_fresh_run.py --dest ../baseline_fresh_reproduction
    python ../baseline_fresh_reproduction/code/launch_all.py --init-points 20 --n-iter 180

The saved accepted baseline runs used the original saved split (seed 20), ten shuffled
training CV folds (seed 20), estimator seed 0, optimizer seed 20 and NumPy seed 42.
The objective was negative mean fold MAE: 20 initial points + 180 Bayesian iterations.
No specimen identifier is an input feature; source-row indices are retained for alignment.
Do not describe every random state as 20. Fresh fits need not be numerically identical
under different hardware, dependencies or time-budget completion of AutoGluon candidates.

## Figures and result tables

See `publication_figures/README.md`. Numerical figures reuse accepted cached data.
Table 4 improvements use full precision and are formatted to two decimals only for display.
Figures 2/3/10 are faithful diagram/interface reconstructions. Their illustrative text is
not additional evidence of fitted stacking layers, SHAP ranks or a working GUI.

## Provenance and limits

The original independent historical AutoGluon model snapshot was not recovered. The
included verified 26-Nov reproduction matches manuscript metric precision; saved test
predictions differ from the original cached manuscript CSV by less than 0.00001 kN.
The actual main fit had zero additional stacking levels after DyStack. The final weighted
ensemble combines LightGBM_r188_BAG_L1 (0.625) and XGBoost_BAG_L1 (0.375).
Old baseline predictions in `provenance/` are historical comparison inputs only and remain
because the revision-summary code reads them. They are not the accepted final test outputs.
New-vs-old baseline changes include multiple recorded corrections, not only identifier removal.
The executable application behind the original Figure 10 screenshot was not found; this
package contains the reconstructed visual, not a runnable prediction GUI implementation.

## Release metadata

This is a local prepared archive, not an online publication. No DOI or public URL has
been assigned. Authors/affiliations, reuse licenses and dataset-source attribution should
be finalized for the repository record before public release. No license grant is invented
by this packaging step. SHA256_manifest.json covers the included files except itself.
