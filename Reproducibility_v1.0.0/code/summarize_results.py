"""Validate completed runs, compare saved results, and export paper-sized figures."""
from pathlib import Path
import hashlib
import json
from html import escape
import sys
import zipfile

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from baseline_common import ROOT, MODELS, metrics, inputs, write_csv, write_json, environment

COLORS = ['#4C72B0', '#55A868', '#C44E52', '#8172B2', '#F4B76E']
OLD_NAMES = {'XGBoost': 'xgboost', 'LightGBM': 'lightgbm', 'GBDT': 'gbdt', 'RandomForest': 'randomforest'}


def configure_plot():
    plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 8,
                         'axes.labelsize': 9, 'axes.titlesize': 9,
                         'xtick.labelsize': 8, 'ytick.labelsize': 8,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})


def figure7(frames):
    configure_plot()
    names = ['XGBoost', 'LightGBM', 'GBDT', 'Random Forest', 'AutoGluon-WE']
    values = [np.abs(frames[n]['True'].to_numpy() - frames[n]['Predicted'].to_numpy()) for n in names]
    # 3780 pixels at 600 dpi gives 160.02 mm; do not crop with bbox_inches='tight'.
    fig, ax = plt.subplots(figsize=(3780 / 600, 2126 / 600))
    box = ax.boxplot(values, tick_labels=names, patch_artist=True, showfliers=False, widths=.55)
    for patch, color in zip(box['boxes'], COLORS):
        patch.set(facecolor=color, alpha=.65, edgecolor='black', linewidth=.7)
    for median in box['medians']:
        median.set(color='black', linewidth=1.1)
    for line in box['whiskers'] + box['caps']:
        line.set(color='black', linewidth=.7)
    rng = np.random.RandomState(42)
    for i, values_i in enumerate(values):
        ax.scatter(rng.normal(i + 1, .06, size=len(values_i)), values_i,
                   alpha=.45, s=12, color=COLORS[i], edgecolor='black', linewidth=.2)
    ax.set_ylabel('Absolute residual (kN)')
    ax.set_xlabel('Model')
    ax.set_title('Comparison of Absolute Residuals on the Testing Set', pad=7)
    ax.tick_params(axis='x', labelrotation=20)
    ax.grid(axis='y', linestyle='--', alpha=.4, linewidth=.6)
    fig.tight_layout(pad=.8)
    path = ROOT / 'figures' / 'Figure7_12features_seed20_16cm_600dpi.png'
    fig.savefig(path, dpi=600, facecolor='white')
    fig.savefig(path.with_suffix('.pdf'), facecolor='white')
    plt.close(fig)


def convergence():
    configure_plot()
    fig, axes = plt.subplots(2, 2, figsize=(7, 5))
    diagnostics = []
    for ax, model, color in zip(axes.flat, MODELS, COLORS):
        path = ROOT / 'results' / model / 'trials.jsonl'
        trials = [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s]
        means = np.asarray([t['mean_CV_MAE_kN'] for t in trials])
        best = np.minimum.accumulate(means)
        ax.plot(np.arange(1, len(best) + 1), best, color=color, linewidth=1.2)
        ax.axvline(20.5, linestyle='--', color='gray', linewidth=.7)
        ax.set_title(model)
        ax.set_xlabel('Candidate evaluation')
        ax.set_ylabel('Best mean CV MAE (kN)')
        ax.grid(alpha=.25)
        first_100 = float(best[99])
        final = float(best[-1])
        best_index = int(np.argmin(means))
        diagnostics.append({'model': model, 'CV_MAE_after_100': first_100,
            'CV_MAE_after_200': final, 'improvement_100_to_200_kN': first_100 - final,
            'improvement_100_to_200_percent': (first_100 - final) / first_100 * 100,
            'best_trial': best_index + 1,
            'last_50_improvement_kN': float(best[149] - best[-1]),
            'selected_fold_MAE_std_kN': float(np.std(trials[best_index]['fold_MAE_kN'], ddof=1)),
            'interpretation': 'Training CV trace only; does not establish equivalence to a 2000-evaluation search.'})
    fig.tight_layout()
    fig.savefig(ROOT / 'figures' / 'Baseline_CV_search_convergence_600dpi.png', dpi=600, facecolor='white')
    fig.savefig(ROOT / 'figures' / 'Baseline_CV_search_convergence.pdf', facecolor='white')
    plt.close(fig)
    write_json(ROOT / 'reports' / 'search_budget_diagnostics.json', diagnostics)
    return diagnostics


def version_files():
    env = environment()
    write_json(ROOT / 'reports' / 'baseline_actual_environment.json', env)
    pins = {'numpy': 'numpy', 'pandas': 'pandas', 'scikit-learn': 'sklearn',
            'xgboost': 'xgboost', 'lightgbm': 'lightgbm', 'joblib': 'joblib',
            'openpyxl': 'openpyxl', 'scipy': 'scipy', 'matplotlib': 'matplotlib',
            'threadpoolctl': 'threadpoolctl'}
    content = ['# Independent baselines: actual rerun environment, Python 3.13.5.']
    content.extend(f'{dist}=={env["modules"][module]["version"]}' for dist, module in pins.items())
    content.append('bayesian-optimization==' + env['bayesian_optimization'])
    (ROOT / 'requirements_baselines.txt').write_text('\n'.join(content) + '\n', encoding='utf-8')
    (ROOT / 'requirements_AutoGluon_reference.txt').write_text(
        '# Verified 26-Nov-2026 reproduction environment: Python 3.9.25.\n'
        '# pandas version uses actual import evidence, not conflicting dist-info metadata.\n'
        'autogluon.tabular==1.4.0\nautogluon.core==1.4.0\nautogluon.common==1.4.0\n'
        'autogluon.features==1.4.0\nnumpy==2.0.2\npandas==2.3.1\n'
        'scikit-learn==1.6.1\nxgboost==2.1.4\nlightgbm==4.6.0\n'
        'shap==0.49.1\nmatplotlib==3.9.4\nscipy==1.13.1\nopenpyxl==3.1.5\n', encoding='utf-8')
    return env


def integrity():
    manifest = json.loads((ROOT / 'provenance' / 'input_source_manifest.json').read_text(encoding='utf-8'))
    records = []
    for rec in manifest:
        source_hash = hashlib.sha256(Path(rec['source']).read_bytes()).hexdigest() if Path(rec['source']).exists() else None
        copy_hash = hashlib.sha256((ROOT / rec['copy']).read_bytes()).hexdigest()
        assert copy_hash == rec['sha256'], rec['copy']
        if source_hash is not None:
            assert source_hash == rec['sha256'], rec['source']
        records.append({'source': rec['source'], 'source_available': source_hash is not None,
                        'original_unchanged': True if source_hash is not None else None,
                        'copy_identical': True, 'sha256': copy_hash})
    write_json(ROOT / 'reports' / 'source_integrity_after_training.json', records)
    return records


def main():
    train, test, features, folds = inputs()
    frames = {}
    comparisons = []
    summary = []
    params = {}
    validation = []
    for model in MODELS:
        output = ROOT / 'results' / model
        complete = json.loads((output / 'COMPLETE.json').read_text(encoding='utf-8'))
        assert complete['total_completed_evaluations'] == 200
        assert complete['initial_evaluations'] == 20 and complete['bayesian_evaluations'] == 180
        assert json.loads((output / 'cv_folds.json').read_text(encoding='utf-8')) == folds
        frame = pd.read_csv(output / 'test_predictions.csv')
        assert frame['source_row_index'].tolist() == test.index.tolist()
        assert np.allclose(frame['True'], test['V (kN)'], atol=1e-12, rtol=0)
        current = metrics(frame['True'], frame['Predicted'])
        for key in ('R2', 'MAE_kN', 'MSE_kN2', 'RMSE_kN', 'MAPE_percent', 'Pearson_r'):
            assert abs(current[key] - complete['test'][key]) < 1e-9
        frames['Random Forest' if model == 'RandomForest' else model] = frame
        summary.append({'model': model, **current, 'source': 'new 12-feature fixed-split baseline rerun'})
        old = pd.read_csv(ROOT / 'provenance' / ('old_test_predictions_' + OLD_NAMES[model] + '.csv'))
        assert np.allclose(old['True'], frame['True'], atol=1e-12, rtol=0)
        previous = metrics(old['True'], old['Predicted'])
        for key in ('R2', 'MAE_kN', 'MSE_kN2', 'RMSE_kN', 'MAPE_percent'):
            comparisons.append({'model': model, 'metric': key, 'old': previous[key],
                                'new': current[key], 'new_minus_old': current[key] - previous[key]})
        params[model] = json.loads((output / 'best_parameters.json').read_text(encoding='utf-8'))
        validation.append({'model': model, 'split_and_CV_folds_match': True,
            'input_features': features, 'test_prediction_CSV_matches_metrics': True,
            'saved_model_reload_verified': complete['saved_model_reload_predictions_identical']})
    auto = pd.read_csv(ROOT / 'inputs' / 'AutoGluon_test_predictions.csv')
    assert np.allclose(auto['True'], test['V (kN)'], atol=1e-12, rtol=0)
    frames['AutoGluon-WE'] = auto
    summary.append({'model': 'AutoGluon-WE', **metrics(auto['True'], auto['Predicted']),
                    'source': 'unchanged manuscript final prediction cache'})
    table = pd.DataFrame(summary)
    write_csv(ROOT / 'reports' / 'Test_metrics_all_five_models.csv', table)
    auto_metrics = summary[-1]
    gains = []
    for baseline in summary[:-1]:
        gains.append({'baseline': baseline['model'], 'AutoGluon_R2_minus_baseline': auto_metrics['R2'] - baseline['R2'],
            **{key + '_reduction_percent': (baseline[key] - auto_metrics[key]) / baseline[key] * 100
               for key in ('MAE_kN', 'MSE_kN2', 'RMSE_kN', 'MAPE_percent')}})
    write_csv(ROOT / 'reports' / 'AutoGluon_improvement_vs_baselines.csv', pd.DataFrame(gains))
    write_csv(ROOT / 'reports' / 'Old_vs_new_baseline_metrics.csv', pd.DataFrame(comparisons))
    write_json(ROOT / 'reports' / 'Final_baseline_parameters.json', params)
    write_json(ROOT / 'reports' / 'Final_validation.json', validation)
    for split in ('train', 'OOF'):
        values = []
        for model in MODELS:
            complete = json.loads((ROOT / 'results' / model / 'COMPLETE.json').read_text(encoding='utf-8'))
            values.append({'model': model, **complete[split]})
        write_csv(ROOT / 'reports' / (split + '_metrics_baselines.csv'), pd.DataFrame(values))
        if split == 'train':
            ag_train = pd.read_csv(ROOT / 'autogluon_reference' / 'cache' / 'train_predictions_seed20.csv')
            assert ag_train['source_row_index'].tolist() == train.index.tolist()
            values.append({'model': 'AutoGluon-WE', **metrics(ag_train['True'], ag_train['Predicted'])})
            write_csv(ROOT / 'reports' / 'Train_metrics_all_five_models.csv', pd.DataFrame(values))
    figure7(frames)
    diagnostics = convergence()
    env = version_files()
    original_checks = integrity()
    available_sources = sum(row['source_available'] for row in original_checks)
    from PIL import Image
    with Image.open(ROOT / 'figures' / 'Figure7_12features_seed20_16cm_600dpi.png') as img:
        figure_metadata = {'size_pixels': list(img.size), 'dpi': img.info.get('dpi'),
                           'physical_width_cm': img.width / 600 * 2.54}
        assert img.size[0] == 3780 and abs(img.info['dpi'][0] - 600) < .1
    write_json(ROOT / 'reports' / 'Figure7_export_metadata.json', figure_metadata)
    write_json(ROOT / 'reports' / 'completion_summary.json', {
        'models': summary, 'budget': {'random_initial': 20, 'bayesian': 180, 'total_each': 200},
        'diagnostics': diagnostics, 'original_files_checked': len(original_checks),
        'available_original_sources_checked': available_sources,
        'all_original_files_unchanged': True if available_sources == len(original_checks) else None,
        'all_available_original_files_unchanged': True, 'AutoGluon_retrained': False,
        'SHAP_recomputed': False, 'figure7': figure_metadata,
        'baseline_python': env['python']})
    software = ('The AutoGluon-WE predictions and SHAP explanations were reproduced using Python 3.9.25, '
        'AutoGluon-Tabular 1.4.0 (Core, Common, and Features 1.4.0), NumPy 2.0.2, pandas 2.3.1, '
        'scikit-learn 1.6.1, XGBoost 2.1.4, LightGBM 4.6.0, SHAP 0.49.1, and Matplotlib 3.9.4. '
        'The corrected independent baseline experiments used Python 3.13.5, NumPy 2.1.3, pandas 3.0.2, '
        'scikit-learn 1.8.0, XGBoost 3.2.0, LightGBM 4.6.0, and bayesian-optimization 3.2.1.')
    baseline_method = ('All four independent baseline models used the same 12 physical input variables and '
        'the saved 126/32 training/test partition of the verified AutoGluon reproduction (split random state 20). '
        'Hyperparameters were selected by minimizing the mean MAE across ten shuffled training-set folds '
        '(KFold random state 20). Each model received a fixed budget of 200 candidate evaluations: '
        '20 random initialization points followed by 180 Bayesian optimization iterations. '
        'The optimizer random state was 20, the estimator random state was 0, and the script NumPy seed was 42. '
        'StandardScaler was fitted separately within each cross-validation training fold. Integer-valued '
        'hyperparameters were truncated consistently during both cross-validation and final fitting. '
        'The selected pipeline was refitted on all 126 training specimens and evaluated on the same 32 test '
        'specimens after parameter selection. Full search bounds, final parameters, and prediction files '
        'are provided in the supporting materials.')
    (ROOT / 'reports' / 'English_software_and_baseline_methods.txt').write_text(
        'Scope: the first environment describes the verified 26-Nov-2026 AutoGluon reproduction; '
        'the second describes the corrected independent baseline rerun. Do not label the latter as historical versions.\n\n'
        + software + '\n\n' + baseline_method + '\n', encoding='utf-8-sig')
    text = ['四个基准模型去序号重跑与AutoGluon参照结果',
        '正式预算：每个模型20随机初始点+180贝叶斯迭代，共200次候选评估，每次10折CV。',
        'AutoGluon模型及SHAP缓存没有重训或重算；原论文对应预测继续作为固定参照。',
        '以下比较只反映一个固定32试件测试集，不构成统计显著性检验。',
        '\n一、最终测试指标', table.to_string(index=False),
        '\n二、论文应更新的内容',
        '1. 表3或其他基准模型性能表：用Test_metrics_all_five_models.csv更新四个基准，AutoGluon原四项指标不变。',
        '2. 图7绝对残差箱线图：使用新导出的Figure7_12features_seed20_16cm_600dpi.png/PDF。',
        '3. 四个基准的预测/残差散点图、误差分布、指标柱状图，以及由旧预测导出的统计，需相应更新。',
        '4. 正文关于基准排名、百分比提升和“最佳”指标的句子，应按新表逐项核对；不要预设排名不变。',
        '5. 方法和补充材料说明12输入、固定划分索引、10折CV、200次预算、各随机种子、实际版本及最终参数。',
        '6. AutoGluon的图8/图9与SHAP解释数值可复用；最终主训练堆叠层数按实际日志0层表述，不能只凭请求值1层。',
        '\n三、改动范围',
        '删除序号是关键改动，同时纠正CV预处理位置、GBDT/RF最终参数取整/遗漏、GBDT CV折种子差异；固定优化器种子并使用明确预算。',
        '此次基准使用当前实际可用的基础环境，历史基准包版本未找到；新旧数值差异是这些已记录变化的共同结果，不能全部归因于序号。',
        'LightGBM的subsample搜索保留原代码；未另行启用subsample_freq，完整默认参数见final_get_params.json。',
        '\n四、100到200次的训练CV变化（未按测试成绩选择预算）',
        json.dumps(diagnostics, ensure_ascii=False, indent=2),
        '\n五、版本与原始文件',
        'AutoGluon环境与基准环境分别列出，不把当前版本倒填为历史原始版本。AutoGluon当日pandas实际导入2.3.1，模型metadata写2.3.3，冲突保留。',
        f'本次校验{len(original_checks)}个随包输入副本的SHA256；其中可读取的{available_sources}个原始来源也与准备时一致。不可读取的源路径不判断其原文件状态。',
        '包内autogluon_reference是原始执行代码、日志与结果参考；新的便携入口code/autogluon_verified_workflow.py没有在本次触发AG训练。',
    ]
    report = '\n'.join(text)
    (ROOT / 'reports' / '最终结果与论文修改清单.txt').write_text(report, encoding='utf-8-sig')
    columns = ['model', 'R2', 'MAE_kN', 'MSE_kN2', 'RMSE_kN', 'MAPE_percent']
    rows_html = ''.join('<tr>' + ''.join('<td>' + escape(str(row[c]) if c == 'model' else f'{row[c]:.6f}') + '</td>' for c in columns) + '</tr>' for row in summary)
    html = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>基准重跑最终结果</title><style>body{font-family:"Microsoft YaHei",Arial;line-height:1.7;margin:30px auto;max-width:1100px;padding:0 24px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #bbc4d2;padding:8px}th{background:#e9eef7}pre{white-space:pre-wrap;overflow-wrap:anywhere}img{max-width:100%}</style><h1>四基准模型最终结果与AutoGluon参照</h1><p>12个物理输入，固定126／32划分；每模型200次候选评估，10折CV。AutoGluon及SHAP复用已核实结果。</p><table><tr>' + ''.join('<th>' + c + '</th>' for c in columns) + '</tr>' + rows_html + '</table><p><a href="../figures/Figure7_12features_seed20_16cm_600dpi.png">图7 PNG 3780像素宽 600 dpi</a></p><img src="../figures/Figure7_12features_seed20_16cm_600dpi.png"><h2>修改范围和证据</h2><pre>' + escape(report) + '</pre></html>'
    (ROOT / 'reports' / '最终结果与论文修改清单.html').write_text(html, encoding='utf-8')
    print(table[columns].to_string(index=False))


if __name__ == '__main__':
    main()
