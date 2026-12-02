AutoGluon-WE and independent baselines: supporting materials

Scope
This package provides the verified 26-Nov-2026 AutoGluon reproduction, its cached predictions and SHAP values, and four corrected independent baseline experiments run on 1-Dec-2026. The AutoGluon model and SHAP values were reused, not retrained or recomputed during the baseline correction. The independent historical model snapshot that generated the original manuscript predictions was not recovered. The saved reproduction matches all four reported test metrics to manuscript precision; its full-precision predictions differ from the original saved CSV by less than 0.00001 kN per test specimen.

Quick inspection
reports/Test_metrics_all_five_models.csv contains the final fixed-test metrics.
reports/Final_baseline_parameters.json and results/*/final_get_params.json contain selected and full final parameters.
results/*/trials.jsonl contains all 200 candidate evaluations, effective parameters and ten fold MAEs.
results/*/environment.json records actual imports for each new experiment.
autogluon_reference/preflight.json and model_metadata.json document the AutoGluon environment.
autogluon_reference/run.log is the original reproduction fit log.
autogluon_reference/saved_model_audit.json records the saved ensemble and bagging structure read with normal version checks.

Data
inputs/111.xlsx contains 158 observations, an identifier, 12 physical variables and the response.
inputs/train_data.csv and test_data.csv preserve the original 126/32 partition and source row indices.
inputs/split_indices.json gives the exact feature order and indices (split seed20). source_row_index is never used as an input.
All corrected independent baseline experiments use the same 12 physical variables.
No new train_test_split is drawn.

AutoGluon
The verified reproduction uses Python3.9.25, AutoGluon-Tabular/Core/Common/Features1.4.0, NumPy2.0.2, pandas2.3.1, scikit-learn1.6.1, XGBoost2.1.4, LightGBM4.6.0 and SHAP0.49.1.
Actual imported pandas was2.3.1 although model distribution metadata recorded2.3.3; the discrepancy is retained rather than silently filled with a current version.
The explicit recipe is regression, eval_metric=r2, presets=best_quality, num_bag_folds=10 and requested num_stack_levels=1. The1.4.0 preset provides a3600-s total fit budget and one bagging set. Dynamic stacking selected zero stacking levels for the main fit. WeightedEnsemble_L2 combines LightGBM_r188_BAG_L1(weight0.625) and XGBoost_BAG_L1(weight0.375). The saved learner/trainer random states are0; the global NumPy seed is42 and data split seed is20.
Kernel SHAP explains WeightedEnsemble_L2 for all158 rows using20 weighted k-means background representatives from training inputs and nsamples=500. Full values, background, weights, expected value and corresponding predictions are included.
The archived run_seed20.py and plot_figures.py preserve the executed local source for traceability; they contain original local preparation paths. Use code/autogluon_verified_workflow.py as the portable entry point.
The large AutoGluon predictor binary is not included in this code/data/cache ZIP. The existing local predictor remains at E:/科研1/computation 期刊投稿版/seed20_reproduction_20261126/model_seed20. It can be supplied separately if required. The original execution log records optional CatBoost/neural candidates failing and being skipped; adding optional learners or changing hardware/time availability may change fresh training results.

Independent baselines
The new baseline environment is Python3.13.5, NumPy2.1.3, pandas3.0.2, scikit-learn1.8.0, XGBoost3.2.0, LightGBM4.6.0 and bayesian-optimization3.2.1. This is a new experiment, not an assertion about unavailable historical baseline versions. No dependencies were installed or upgraded for this work.
Each model uses10-fold shuffled training CV(random_state20), model random_state0, optimizer random_state20, global NumPy seed42, and a fixed budget of20 random initialization points followed by180 Bayesian iterations. Each candidate is scored by negative mean fold MAE. The unconstrained bayes_opt3.2.1 default acquisition is UCB(kappa2.576).
The original search bounds are retained and stored in run_config.json. StandardScaler is fitted only within each fold's training subset and refitted on the full126 training rows in the final pipeline. The same int truncation and full selected parameter set are used in CV and final fitting. LightGBM subsample_freq was not changed from its default. Exact duplicate raw optimizer proposals are replaced by a deterministic optimizer random point so that the recorded budget represents200 actual CV evaluations.
Four CV threads and single-thread estimators avoid nested oversubscription. The final pipeline is chosen by training CV; test scores are computed only after the fixed search budget finishes. No additional search was chosen from new test performance.
Train metrics are in-sample fits; OOF metrics are separately labeled. Test metrics refer to the same32-row holdout. R2, Pearson_r, MSE and RMSE are separately labeled.

Run
Use separate environments listed in requirements_baselines.txt and requirements_AutoGluon_reference.txt.
Cache verification without fitting:
  python code/autogluon_verified_workflow.py verify-cache

Saved baseline results are preserved if completed markers already exist. For a new independent reproduction, create a fresh destination:
  python code/create_fresh_run.py --dest ../fresh_baseline_reproduction
  python ../fresh_baseline_reproduction/code/launch_all.py --init-points 20 --n-iter 180
  python ../fresh_baseline_reproduction/code/summarize_results.py
Use spaces in the command options: --init-points 20 --n-iter 180.
Individual baseline:
  python code/run_XGBoost.py --init-points 20 --n-iter 180

Predict with the existing AutoGluon1.4.0 model, using normal version checks:
  python code/autogluon_verified_workflow.py predict-saved-model --model-path <saved_predictor> --output-dir <new_empty_directory>

Optional fresh AutoGluon fit and SHAP calculation in a new output directory:
  python code/autogluon_verified_workflow.py train --output-dir <new_empty_directory> --compute-shap
This fresh-fit mode was not executed during the corrected baseline experiments. The archived original source and log remain the evidence for the saved AutoGluon run.

Files
Four trained baseline pipeline binaries are included, with XGBoost UBJ and LightGBM native model files. Their reload predictions were checked against the saved outputs. Figure7 PNG is3780pixels wide at600dpi(about16cm); PDF is included. Figure8/9 are unchanged copies of the previously verified AutoGluon SHAP exports. SHA256_manifest.json lists included file checksums.
Historical baseline prediction CSVs in provenance are used only for optional revision-difference reports, not for training or the new baseline test results. Obsolete baseline notebooks and small workflow-validation fits are retained only in the separate local work archive.

Interpretation
The manuscript text did not prescribe100 or2000 candidate evaluations. The new manuscript should report the actual200-evaluation budget. This budget does not guarantee a global optimum or equivalence to a2000-evaluation search. Additional CV diagnostics compare the first100 and all200 evaluations without evaluating the100-evaluation models on the holdout. This is a fixed-split experiment, not a test of statistical significance.

Export note: XGBoost completed its200-evaluation search and model fit before an export-only strict-JSON error on the default missing=np.nan value. The default is now represented as the string NaN in parameter JSON; the saved fitted model and unchanged search were reused. Final reload/CSV checks passed. See logs/final_status_after_export_recovery.json.
