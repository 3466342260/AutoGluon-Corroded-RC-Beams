# Saved AutoGluon predictor — paired package v1.0.0

The complete predictor is in `model_seed20/`: 576 original files, 622443073 bytes.
All model, learner, predictor, metadata, version and utility files are copied byte-for-byte.
Do not extract only WeightedEnsemble_L2: it depends on its underlying bagged learners.
This is the verified 26-Nov-2026 reproduction matching manuscript cached results, not the
unrecovered original independent historical model snapshot.

Use the recorded Python 3.9.25 / AutoGluon 1.4.0 environment. The model's version checks
remain enabled. Requirements and model metadata are included. Recorded pandas actual
import 2.3.1 versus distribution metadata 2.3.3 is explained in the paired code package.

Extract this ZIP and Reproducibility_v1.0.0.zip into one common parent folder. From inside
Reproducibility_v1.0.0, the saved-model prediction command is:

    python code/autogluon_verified_workflow.py predict-saved-model --model-path ../AutoGluon_model_v1.0.0/model_seed20 --output-dir ../saved_model_prediction_check

Choose a new empty output directory. This command predicts with the saved ensemble;
it does not retrain. Cache-only checking is also available in the paired package.
The two final ensemble weights are LightGBM_r188_BAG_L1=0.625 and XGBoost_BAG_L1=0.375.
The four independent baseline models are in the other package under results/.
MODEL_FILES_SHA256.json inventories every predictor file. No model was loaded during
packaging; checks establish byte integrity and consistency with existing run records.
This is a local prepared archive; no DOI or public URL has yet been assigned.
