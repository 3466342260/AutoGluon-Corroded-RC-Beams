# AutoGluon-Corroded-RC-Beams

Code, saved models, data and figures supporting *Shear Capacity Prediction for
Corroded Reinforced Concrete Beams Using Automated Machine Learning*.

| Directory | Contents |
|---|---|
| [Reproducibility_v1.0.0](Reproducibility_v1.0.0/) | Training and plotting code, 158-specimen dataset, saved 126/32 split, four baseline models, predictions, SHAP arrays, parameters and execution records |
| [AutoGluon_model_v1.0.0](AutoGluon_model_v1.0.0/) | Complete saved AutoGluon predictor and model metadata |
| [image](image/) | All ten manuscript figures as 600 dpi PNGs; PDF/TIFF alternatives in `vector_and_tiff/` |

Start with `Reproducibility_v1.0.0/README.md` for environment requirements and commands.
The four baselines use 12 physical features, the saved seed-20 split and 200
training-CV candidate evaluations per model, selected by mean fold MAE.
The later R²-selected trial is excluded.

The saved AutoGluon predictor is the verified 26 November 2026 reproduction.
Its test predictions match the historical manuscript cache within 0.00001 kN;
the original historical predictor snapshot was not recovered. The main fit used
zero additional stacking levels. Figures 2/3 are conceptual diagrams; Figure 10
is an interface illustration, for which executable application code was not found.

Dataset source: Lu et al., *Construction and Building Materials* 2018, 188,
1234–1248, https://doi.org/10.1016/j.conbuildmat.2018.08.123.
Training-environment records are retained in the experiment folders.
