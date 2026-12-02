"""Reproducible independent baselines on AutoGluon's saved seed-20 split.

No AutoGluon fitting or SHAP computation takes place in this module.
The objective is the original mean of ten fold-wise MAEs, negated for BO.
"""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_key, '1')
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path
import platform
import random
import sys
import time
import traceback
import warnings
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

import joblib
import numpy as np
import pandas as pd
from bayes_opt import BayesianOptimization
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

ROOT = Path(__file__).resolve().parents[1]
MODELS = ('XGBoost', 'LightGBM', 'GBDT', 'RandomForest')
LABEL = 'V (kN)'
MODEL_SEED = 0
CV_SEED = 20
OPTIMIZER_SEED = 20
NUMPY_SEED = 42
BOUNDS = {
    'XGBoost': {'n_estimators': (100, 500), 'learning_rate': (0.01, 0.5),
                'max_depth': (5, 20), 'min_child_weight': (1, 5), 'subsample': (0.7, 1.0)},
    'LightGBM': {'max_depth': (3, 8), 'n_estimators': (100, 500),
                 'learning_rate': (0.01, 0.3), 'min_child_weight': (1, 10),
                 'subsample': (0.7, 1.0)},
    'GBDT': {'max_depth': (5, 10), 'n_estimators': (100, 500),
             'learning_rate': (0.01, 0.3), 'min_samples_leaf': (1, 10),
             'min_samples_split': (2, 10), 'subsample': (0.7, 1.0)},
    'RandomForest': {'max_depth': (5, 20), 'n_estimators': (100, 500),
                     'min_samples_split': (2, 10), 'min_samples_leaf': (1, 10),
                     'max_features': (0.7, 1.0)},
}


def stamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        # For example XGBoost's missing=np.nan sentinel in get_params().
        # This string records the default without emitting non-standard JSON.
        return 'NaN' if np.isnan(value) else ('Infinity' if value > 0 else '-Infinity')
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(jsonable(value), ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment():
    modules = {}
    for name in ('numpy', 'pandas', 'sklearn', 'xgboost', 'lightgbm',
                 'bayes_opt', 'joblib', 'openpyxl', 'scipy', 'matplotlib', 'threadpoolctl'):
        mod = importlib.import_module(name)
        modules[name] = {'version': getattr(mod, '__version__', None),
                         'file': getattr(mod, '__file__', None)}
    return {'recorded_at': stamp(), 'python': sys.version, 'executable': sys.executable,
            'platform': platform.platform(), 'modules': modules,
            'bayesian_optimization': importlib.metadata.version('bayesian-optimization'),
            'scope': 'New independent-baseline experiment; not historical baseline versions.'}


def inputs(root=ROOT):
    root = Path(root)
    meta = json.loads((root / 'inputs' / 'split_indices.json').read_text(encoding='utf-8-sig'))
    assert meta['seed'] == 20
    features = meta['feature_order']
    assert len(features) == 12 and len(set(features)) == 12
    assert not any(s in features for s in ('序号', '编号', 'index', 'ID', 'source_row_index'))
    train = pd.read_csv(root / 'inputs' / 'train_data.csv', index_col='source_row_index')
    test = pd.read_csv(root / 'inputs' / 'test_data.csv', index_col='source_row_index')
    assert train.shape == (126, 13) and test.shape == (32, 13)
    assert train.index.tolist() == meta['train_indices']
    assert test.index.tolist() == meta['test_indices']
    assert set(train.index).isdisjoint(test.index)
    assert set(train.index) | set(test.index) == set(range(158))
    assert train.columns.tolist() == features + [LABEL]
    assert test.columns.tolist() == features + [LABEL]
    assert not train.isna().any().any() and not test.isna().any().any()
    assert np.isfinite(train.to_numpy()).all() and np.isfinite(test.to_numpy()).all()
    assert (train[LABEL] > 0).all() and (test[LABEL] > 0).all()
    folds = []
    kfold = KFold(n_splits=10, shuffle=True, random_state=CV_SEED)
    for i, (fit, val) in enumerate(kfold.split(train)):
        folds.append({'fold': i + 1, 'fit_positions': fit.tolist(), 'val_positions': val.tolist(),
                      'fit_source_indices': train.index[fit].tolist(),
                      'val_source_indices': train.index[val].tolist()})
    return train, test, features, folds


def effective_params(model, raw):
    params = dict(raw)
    # Preserve the original search function's int truncation; use it in final fit too.
    for name in ('n_estimators', 'max_depth', 'min_samples_split', 'min_samples_leaf'):
        if name in params:
            params[name] = int(params[name])
    if model == 'XGBoost':
        params['min_child_weight'] = int(params['min_child_weight'])
    params['random_state'] = MODEL_SEED
    if model in ('XGBoost', 'LightGBM', 'RandomForest'):
        params['n_jobs'] = 1  # Four folds run concurrently; avoids nested oversubscription.
    if model == 'XGBoost':
        params['objective'] = 'reg:squarederror'
    elif model == 'LightGBM':
        params['verbose'] = -1
    elif model == 'GBDT':
        params['verbose'] = 0
    return params


def pipeline(model, raw):
    cls = {'XGBoost': XGBRegressor, 'LightGBM': LGBMRegressor,
           'GBDT': GradientBoostingRegressor, 'RandomForest': RandomForestRegressor}[model]
    return Pipeline([('scaler', StandardScaler()), ('regressor', cls(**effective_params(model, raw)))])


def metrics(y, predicted):
    y = np.asarray(y, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    assert y.shape == predicted.shape and np.isfinite(predicted).all()
    mse = mean_squared_error(y, predicted)
    return {'n': len(y), 'R2': float(r2_score(y, predicted)),
            'MAE_kN': float(mean_absolute_error(y, predicted)), 'MSE_kN2': float(mse),
            'RMSE_kN': float(np.sqrt(mse)),
            'MAPE_percent': float(np.mean(np.abs((y - predicted) / y)) * 100),
            'Pearson_r': float(np.corrcoef(y, predicted)[0, 1])}


def prediction_frame(frame, predicted):
    y = frame[LABEL].to_numpy(dtype=float)
    pred = np.asarray(predicted, dtype=float)
    return pd.DataFrame({'source_row_index': frame.index, 'True': y, 'Predicted': pred,
                         'Residual': y - pred, 'Absolute Residual': np.abs(y - pred)})


def write_csv(path, frame):
    frame.to_csv(path, index=False, encoding='utf-8-sig', float_format='%.17g')


def fit_fold(model, raw, x, y, fold):
    fit = fold['fit_positions']
    val = fold['val_positions']
    est = pipeline(model, raw)
    # The scaler is fitted to this fold's training portion only.
    est.fit(x.iloc[fit], y.iloc[fit])
    predicted = est.predict(x.iloc[val])
    return {'fold': fold['fold'], 'MAE_kN': float(mean_absolute_error(y.iloc[val], predicted)),
            'val_positions': val, 'predicted': np.asarray(predicted, dtype=float).tolist()}


def checkpoint_optimizer(opt, path):
    temporary = path.with_name(path.name + '.tmp')
    opt.save_state(temporary)
    temporary.replace(path)


def train_model(model, init_points=20, n_iter=180, workers=4, root=ROOT, verify=False):
    root = Path(root)
    assert model in MODELS and init_points > 0 and n_iter >= 0
    output = root / ('verification_runs' if verify else 'results') / model
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'COMPLETE.json').exists():
        existing = json.loads((output / 'COMPLETE.json').read_text(encoding='utf-8'))
        if not verify:
            config = existing['configuration']
            assert config['init_points'] == init_points and config['bayesian_iterations'] == n_iter, 'Existing budget differs; create a fresh run directory.'
            assert all(digest(root / 'inputs' / name) == checksum for name, checksum in config['input_sha256'].items()), 'Input files changed; existing results cannot be reused.'
        print(f'{model}: existing completed result preserved: {output}', flush=True)
        return existing
    np.random.seed(NUMPY_SEED)
    random.seed(NUMPY_SEED)
    train, test, features, folds = inputs(root)
    x, y = train[features], train[LABEL]
    full_config = {
        'model': model, 'feature_order': features, 'target': LABEL,
        'data_split_seed': 20, 'split_method': 'read original saved AutoGluon indices; no new split',
        'train_n': len(train), 'test_n': len(test), 'numpy_seed': NUMPY_SEED,
        'model_seed': MODEL_SEED, 'cv_seed': CV_SEED, 'optimizer_seed': OPTIMIZER_SEED,
        'cv_n_splits': 10, 'cv_shuffle': True, 'objective': 'negative mean fold MAE',
        'init_points': init_points, 'bayesian_iterations': n_iter,
        'total_evaluations': init_points + n_iter, 'bounds': BOUNDS[model],
        'integer_conversion': 'int truncation in both CV and final fit',
        'preprocessing': 'StandardScaler fitted inside each fold; final scaler on all 126 training rows',
        'cv_workers': workers, 'estimator_n_jobs': 1, 'gp_blas_threads': 2,
        'acquisition': 'bayes_opt 3.2.1 default unconstrained UCB(kappa=2.576)',
        'test_used_in_search': False, 'verification_only': verify,
        'input_sha256': {name: digest(root / 'inputs' / name) for name in
                         ('train_data.csv', 'test_data.csv', 'split_indices.json')},
    }
    config_path = output / 'run_config.json'
    if config_path.exists():
        assert json.loads(config_path.read_text(encoding='utf-8')) == jsonable(full_config), 'Configuration changed; use a separate output directory.'
    else:
        write_json(config_path, full_config)
    write_json(output / 'environment.json', environment())
    write_json(output / 'cv_folds.json', folds)
    trial_log = output / 'trials.jsonl'
    state_path = output / 'optimizer_state.json'
    started = time.time()
    trace = []
    pending = {}
    pool = ThreadPoolExecutor(max_workers=workers)

    def objective(**raw):
        tick = time.time()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            evaluated = list(pool.map(lambda fold: fit_fold(model, raw, x, y, fold), folds))
        scores = [f['MAE_kN'] for f in evaluated]
        score = float(np.mean(scores))
        assert np.isfinite(score)
        pending.clear()
        pending.update({'raw_params': raw, 'effective_params': effective_params(model, raw),
                        'fold_MAE_kN': scores, 'mean_CV_MAE_kN': score,
                        'fit_cv_seconds': time.time() - tick,
                        'warnings': sorted(set(str(w.message) for w in caught))})
        return -score

    opt = BayesianOptimization(f=objective, pbounds=BOUNDS[model],
                               random_state=OPTIMIZER_SEED, verbose=0)
    initial_file = output / 'initial_random_points.json'
    if state_path.exists():
        opt.load_state(state_path)
        initial = json.loads(initial_file.read_text(encoding='utf-8'))
        records = [json.loads(s) for s in trial_log.read_text(encoding='utf-8').splitlines() if s]
        trace = records[:len(opt.space)]
        # A crash between append and checkpoint can leave an uncommitted last record.
        trial_log.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in trace), encoding='utf-8')
        assert len(trace) == len(opt.space)
    else:
        # Same upfront random queue as BayesianOptimization.maximize(init_points=...).
        initial = opt.random_sample(init_points)
        write_json(initial_file, initial)
    completed = len(opt.space)
    print(json.dumps({'model': model, 'stage': 'search_started', 'completed': completed,
                      'target': init_points + n_iter, 'time': stamp()}, ensure_ascii=False), flush=True)
    try:
        with threadpool_limits(limits=2, user_api='blas'):
            for i in range(completed, init_points + n_iter):
                phase = 'initial_random' if i < init_points else 'bayesian'
                tick = time.time()
                write_json(output / 'progress.json', {'model': model, 'stage': 'suggesting' if phase == 'bayesian' else 'evaluating',
                    'completed': len(opt.space), 'total': init_points + n_iter,
                    'phase': phase, 'time': stamp(), 'pid': os.getpid(),
                    'best_CV_MAE_kN': -opt.max['target'] if opt.max else None})
                raw = initial[i] if phase == 'initial_random' else opt.suggest()
                # The package otherwise silently returns a cached target for an exact
                # duplicate. Count actual CV evaluations, replacing such proposals.
                duplicate_proposals = 0
                seen = {tuple(row) for row in opt.space.params}
                while tuple(float(raw[k]) for k in opt.space.keys) in seen:
                    duplicate_proposals += 1
                    raw = opt.random_sample(1)[0]
                suggest_seconds = time.time() - tick
                opt.probe(raw, lazy=False)
                record = {'trial': i + 1, 'phase': phase, 'completed_at': stamp(),
                          'suggest_seconds': suggest_seconds, 'exact_duplicate_proposals_replaced': duplicate_proposals, **pending,
                          'wall_seconds': time.time() - tick}
                trace.append(record)
                with trial_log.open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(jsonable(record), ensure_ascii=False) + '\n')
                checkpoint_optimizer(opt, state_path)
                write_json(output / 'progress.json', {'model': model, 'stage': 'search', 'completed': i + 1,
                    'total': init_points + n_iter, 'phase': phase, 'time': stamp(), 'pid': os.getpid(),
                    'best_CV_MAE_kN': -opt.max['target'], 'last_trial_seconds': record['wall_seconds'],
                    'elapsed_this_process_seconds': time.time() - started})
                if i < 3 or (i + 1) % 10 == 0 or i + 1 == init_points + n_iter:
                    print(json.dumps({'model': model, 'trial': i + 1, 'phase': phase,
                          'best_CV_MAE_kN': -opt.max['target'], 'seconds': record['wall_seconds'],
                          'elapsed': time.time() - started, 'time': stamp()}), flush=True)
        assert len(opt.space) == init_points + n_iter
        best_raw = dict(opt.max['params'])
        best_effective = effective_params(model, best_raw)
        write_json(output / 'best_parameters.json', {'raw_search_params': best_raw,
                   'effective_final_params': best_effective, 'mean_CV_MAE_kN': -opt.max['target']})
        write_json(output / 'progress.json', {'model': model, 'stage': 'final_fit', 'time': stamp(),
                   'completed': len(opt.space), 'total': init_points + n_iter})
        resumed_saved_model = (output / 'model_pipeline.joblib').exists()
        if resumed_saved_model:
            final = joblib.load(output / 'model_pipeline.joblib')
            actual_params = final.named_steps['regressor'].get_params()
            assert all(actual_params[key] == value for key, value in best_effective.items())
            assert final.named_steps['scaler'].n_samples_seen_ == len(train)
            assert final.feature_names_in_.tolist() == features
            print('Reusing saved final model after an interrupted export; search and parameters unchanged.', flush=True)
        else:
            final = pipeline(model, best_raw)
            final.fit(x, y)
        if verify:
            # Workflow verification is strictly training-only. Do not inspect holdout scores.
            joblib.dump(final, output / 'model_pipeline.joblib', compress=3)
            restored = joblib.load(output / 'model_pipeline.joblib')
            assert np.array_equal(final.predict(x), restored.predict(x))
            result = {'model': model, 'verification_only': True,
                      'test_evaluated': False, 'trials': len(opt.space),
                      'CV_MAE_kN': -opt.max['target'], 'reload_predictions_identical': True,
                      'completed_at': stamp(), 'seconds': time.time() - started}
            write_json(output / 'COMPLETE.json', result)
            write_json(output / 'progress.json', {'stage': 'verified_training_only', **result})
            print('VERIFIED ' + json.dumps(result), flush=True)
            return result
        # The independent test is evaluated only after parameter selection is complete.
        train_pred = final.predict(x)
        test_pred = final.predict(test[features])
        joblib.dump(final, output / 'model_pipeline.joblib', compress=3)
        restored = joblib.load(output / 'model_pipeline.joblib')
        assert np.array_equal(np.asarray(test_pred), np.asarray(restored.predict(test[features])))
        if model == 'XGBoost':
            final.named_steps['regressor'].save_model(output / 'regressor.ubj')
        if model == 'LightGBM':
            final.named_steps['regressor'].booster_.save_model(str(output / 'regressor.txt'))
        write_json(output / 'final_get_params.json', final.get_params(deep=True) | {
            'regressor': repr(final.named_steps['regressor']), 'scaler': repr(final.named_steps['scaler'])})
        write_csv(output / 'train_predictions.csv', prediction_frame(train, train_pred))
        write_csv(output / 'test_predictions.csv', prediction_frame(test, test_pred))
        refolds = list(pool.map(lambda fold: fit_fold(model, best_raw, x, y, fold), folds))
        oof = np.full(len(train), np.nan)
        for fold in refolds:
            oof[fold['val_positions']] = fold['predicted']
        assert np.isfinite(oof).all()
        assert abs(np.mean([f['MAE_kN'] for f in refolds]) + opt.max['target']) < 1e-9
        write_csv(output / 'train_OOF_predictions.csv', prediction_frame(train, oof))
        result = {'model': model, 'completed_at': stamp(), 'configuration': full_config,
                  'train': metrics(y, train_pred), 'test': metrics(test[LABEL], test_pred),
                  'OOF': metrics(y, oof), 'selected_mean_fold_CV_MAE_kN': -opt.max['target'],
                  'best_parameters': best_effective, 'total_completed_evaluations': len(opt.space),
                  'initial_evaluations': min(init_points, len(opt.space)),
                  'bayesian_evaluations': max(0, len(opt.space) - init_points),
                  'elapsed_this_process_seconds': time.time() - started,
                  'saved_model_reload_predictions_identical': True,
                  'resumed_final_from_saved_model': resumed_saved_model,
                  'model_sha256': digest(output / 'model_pipeline.joblib')}
        if (output / 'ERROR.json').exists():
            write_json(output / 'ERROR_RESOLUTION.json', {
                'resolved_at': stamp(), 'search_repeated': False,
                'final_parameters_changed': False, 'saved_final_model_reused': resumed_saved_model,
                'detail': 'XGBoost missing=np.nan default now represented as string NaN in strict parameter JSON; model calculations unchanged.'})
        write_json(output / 'metrics.json', result)
        write_json(output / 'COMPLETE.json', result)
        write_json(output / 'progress.json', {'model': model, 'stage': 'complete',
                   'completed': len(opt.space), 'total': init_points + n_iter, 'time': stamp(), 'test': result['test']})
        print('COMPLETE ' + json.dumps(result, ensure_ascii=False), flush=True)
        return result
    except BaseException:
        write_json(output / 'ERROR.json', {'time': stamp(), 'traceback': traceback.format_exc(),
                   'completed': len(opt.space)})
        raise
    finally:
        pool.shutdown(wait=True)


def model_cli(default_model=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=MODELS, default=default_model, required=default_model is None)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--init-points', type=int, default=20)
    parser.add_argument('--n-iter', type=int, default=180)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--verify', action='store_true', help='Separate small workflow validation; never final experiment.')
    args = parser.parse_args()
    train_model(args.model, args.init_points, args.n_iter, args.workers, args.root, args.verify)


if __name__ == '__main__':
    model_cli()
