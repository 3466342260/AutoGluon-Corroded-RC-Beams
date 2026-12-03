# Saved AutoGluon predictor

`model_seed20/` contains the complete predictor: 576 files, 622443073 bytes.
All original predictor bytes are preserved. The final WeightedEnsemble_L2 requires
the underlying bagged learners; retain the entire directory.

Use Python 3.9.25 and AutoGluon 1.4.0 with the recorded requirements. Load through
the paired reproducibility entry point; normal AutoGluon version checks stay enabled.
See `../Reproducibility_v1.0.0/README.md` for the prediction command.

This is the verified 26 November 2026 reproduction. Test predictions agree with
the historical manuscript cache within 0.00001 kN. The original historical
predictor snapshot was not recovered. `model_identity.json` records its identity;
`MODEL_FILES_SHA256.json` lists every predictor file and checksum.
