"""AutoGluon support entry point with separate cache, prediction and fresh-fit modes.

The original executed 26-Nov-2026 source and logs are in autogluon_reference/.
This portable entry point uses those saved data partitions. It has not retrained
AutoGluon during the independent-baseline correction experiment.
"""
from pathlib import Path
import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
import sys

os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def data():
    import pandas as pd
    split = json.loads((ROOT / 'inputs' / 'split_indices.json').read_text(encoding='utf-8-sig'))
    features = split['feature_order']
    train = pd.read_csv(ROOT / 'inputs' / 'train_data.csv', index_col='source_row_index')
    test = pd.read_csv(ROOT / 'inputs' / 'test_data.csv', index_col='source_row_index')
    assert train.shape == (126, 13) and test.shape == (32, 13) and len(features) == 12
    assert train.index.tolist() == split['train_indices']
    assert test.index.tolist() == split['test_indices']
    assert train.columns.tolist() == features + ['V (kN)']
    assert '序号' not in features and 'source_row_index' not in features
    return train, test, features, split


def scores(y, predicted):
    import numpy as np
    y = np.asarray(y, dtype=float)
    p = np.asarray(predicted, dtype=float)
    residual = y - p
    mse = float(np.mean(residual ** 2))
    return {'R2': float(1 - np.sum(residual ** 2) / np.sum((y - np.mean(y)) ** 2)),
            'MAE_kN': float(np.mean(np.abs(residual))), 'MSE_kN2': mse,
            'RMSE_kN': float(np.sqrt(mse)),
            'MAPE_percent': float(np.mean(np.abs(residual / y)) * 100)}


def verify_cache():
    import numpy as np
    import pandas as pd
    train, test, features, _ = data()
    cache = ROOT / 'autogluon_reference' / 'cache'
    explained = pd.read_csv(cache / 'X_explain.csv', index_col='source_row_index')
    values = np.load(cache / 'shap_values.npy', allow_pickle=False)
    expected = np.load(cache / 'shap_expected_value.npy', allow_pickle=False)
    predicted = np.load(cache / 'shap_predictions_X_explain.npy', allow_pickle=False)
    assert values.shape == (158, 12) and explained.columns.tolist() == features
    assert explained.index.tolist() == list(range(158))
    assert np.isfinite(values).all()
    error = float(np.max(np.abs(values.sum(axis=1) + expected - predicted)))
    assert error < 1e-8
    manuscript = pd.read_csv(ROOT / 'inputs' / 'AutoGluon_test_predictions.csv')
    assert np.allclose(manuscript['True'], test['V (kN)'], atol=1e-12, rtol=0)
    result = {'mode': 'cache_only_no_model_execution', 'test': scores(manuscript['True'], manuscript['Predicted']),
              'train_n': len(train), 'test_n': len(test), 'feature_count': len(features),
              'SHAP_shape': list(values.shape), 'SHAP_additivity_max_abs_error': error,
              'source_scope': 'Original manuscript prediction CSV plus verified 26-Nov-2026 SHAP reproduction',
              'historical_model_snapshot_recovered': False}
    write_json(ROOT / 'reports' / 'AutoGluon_cache_verification.json', result)
    print(json.dumps(result, ensure_ascii=False))


def fresh_output(path):
    output = Path(path).resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError('Output directory is not empty; select a new directory. Existing artifacts are preserved.')
    output.mkdir(parents=True, exist_ok=True)
    return output


def save_predictions(predictor, output, train, test, features):
    import numpy as np
    import pandas as pd
    result = {}
    for name, frame in (('train', train), ('test', test)):
        p = np.asarray(predictor.predict(frame[features], model='WeightedEnsemble_L2')).flatten()
        y = frame['V (kN)'].to_numpy(dtype=float)
        pd.DataFrame({'source_row_index': frame.index, 'True': y, 'Predicted': p,
                      'Residual': y - p, 'Absolute Residual': np.abs(y - p)}).to_csv(
            output / (name + '_predictions.csv'), index=False, encoding='utf-8-sig', float_format='%.17g')
        result[name] = scores(y, p)
    write_json(output / 'metrics.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['verify-cache', 'predict-saved-model', 'train'], nargs='?', default='verify-cache')
    parser.add_argument('--model-path', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--compute-shap', action='store_true', help='Optional expensive calculation after a fresh fit.')
    args = parser.parse_args()
    if args.mode == 'verify-cache':
        verify_cache()
        return
    if args.output_dir is None:
        parser.error('--output-dir is required for model prediction or fresh training')
    from autogluon.tabular import TabularPredictor
    import autogluon.tabular
    assert autogluon.tabular.__version__ == '1.4.0', 'Use the documented AutoGluon 1.4.0 environment.'
    import numpy as np
    import pandas as pd
    train, test, features, split = data()
    output = fresh_output(args.output_dir)
    if args.mode == 'predict-saved-model':
        if args.model_path is None:
            parser.error('--model-path is required')
        # Version checks are intentionally left enabled.
        predictor = TabularPredictor.load(str(args.model_path))
    else:
        np.random.seed(42)
        # Same explicit fit arguments as the executed 26-Nov-2026 reproduction.
        # best_quality 1.4.0 supplies 3600 s and one bagging set; DyStack may
        # reduce the requested stacking level. Consult the resulting fit log.
        predictor = TabularPredictor(label='V (kN)', eval_metric='r2', path=str(output / 'model')).fit(
            train_data=train, presets='best_quality', num_bag_folds=10,
            num_stack_levels=1, verbosity=2)
        write_json(output / 'split_indices.json', split)
    assert 'WeightedEnsemble_L2' in predictor.model_names()
    result = save_predictions(predictor, output, train, test, features)
    if args.compute_shap:
        if args.mode != 'train':
            parser.error('--compute-shap is supported only for a fresh training run; existing caches are otherwise reused')
        import shap
        explained = pd.concat([train, test]).sort_index()[features]
        background = shap.kmeans(train[features], 20)

        def model_predict(array):
            frame = pd.DataFrame(array, columns=features)
            return np.asarray(predictor.predict(frame, model='WeightedEnsemble_L2')).flatten()

        explainer = shap.KernelExplainer(model_predict, background)
        values = explainer.shap_values(explained, nsamples=500)
        values = values[0] if isinstance(values, list) else values
        np.save(output / 'shap_values.npy', np.asarray(values))
        np.save(output / 'shap_expected_value.npy', np.asarray(explainer.expected_value))
        np.save(output / 'shap_predictions_X_explain.npy', model_predict(explained.to_numpy()))
        np.savez_compressed(output / 'shap_background.npz', data=background.data, weights=background.weights)
        explained.to_csv(output / 'X_explain.csv', index_label='source_row_index', encoding='utf-8-sig')
    print(json.dumps({'mode': args.mode, 'output': str(output), 'metrics': result}, ensure_ascii=False))


if __name__ == '__main__':
    main()
