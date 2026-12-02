AutoGluon 与四个独立基准模型 复现支撑材料

此目录以已核实的 AutoGluon 种子20模型为主要参照。2026-12-01对四个独立基准模型另存代码并重新调参训练。
原始模型、原始数据、原Notebook、旧预测和论文图片均保留。AutoGluon没有在此次重跑中重新训练，SHAP也没有重新计算。

1. 先看什么
reports/最终结果与论文修改清单.html：最终指标、新旧差异和应修改的论文项目。
reports/Test_metrics_all_five_models.csv：四个新基准与AutoGluon固定参照的测试指标。
reports/English_software_and_baseline_methods.txt：实际版本与训练方法英文文字。
figures/Figure7_12features_seed20_16cm_600dpi.png：新箱线图，3780像素宽，600 dpi，约16 cm宽；另有PDF。

2. 审稿人核对 AutoGluon 的主要入口
code/autogluon_verified_workflow.py：便携入口，默认verify-cache只核对保存预测及SHAP加和，不训练。
autogluon_reference/preflight.json：2026-11-26实际导入版本。
autogluon_reference/model_metadata.json：模型保存时的组件版本和包元数据。
autogluon_reference/run.log：完整实际训练日志。best_quality提供3600 s预算；请求1层堆叠，DyStack后主训练实际0层。
autogluon_reference/run_config.json：显式设置。
autogluon_reference/cache：完整SHAP、背景、权重、expected_value、解释集、预测、重要性和对照结果。
autogluon_reference/run_seed20.py 与plot_figures.py：归档的原执行源码，用于追溯；含原本机路径和历史文件准备步骤，不是便携运行入口。

AutoGluon最终WeightedEnsemble_L2：LightGBM_r188_BAG_L1权重0.625，XGBoost_BAG_L1权重0.375。
划分种子20，NumPy种子42；保存learner/trainer随机状态0。不要将所有随机状态统称为20。
当前可追溯的完整模型是2026-11-26复现模型；原论文独立历史完整模型快照未找回。原论文final预测缓存与该复现全精度预测逐项差值小于0.00001 kN。
AG当日pandas实际导入2.3.1，但模型metadata记录2.3.3；两个dist-info共存的冲突保留，要求文件依据实际导入2.3.1。
本目录没有重复复制约600 MB的AutoGluon模型本体。已保存模型位于原投稿目录的seed20_reproduction_20261126/model_seed20；代码数据缓存包可以核对结果或执行新的独立复现。

3. 四个基准的正式设置
XGBoost、LightGBM、GBDT、RandomForest均使用同一12个物理特征，不使用序号。source_row_index仅用于行身份核对。
直接读取AutoGluon已保存126/32划分索引，没有重新draw train_test_split。
共同10折KFold：shuffle=True，random_state=20。回归器random_state=0；优化器random_state=20；全局NumPy种子42。
每模型20个随机初始点+180次贝叶斯迭代，共200个实际候选评估，每个候选10折，目标为各折MAE的算术平均取负。
搜索边界保留原四本Notebook；四个正式搜索相互独立。StandardScaler保留但放在Pipeline内，只在每折训练部分拟合。
CV和最终拟合通过同一个参数转换函数int截断整数参数，最终拟合使用全部选定参数。
先完成固定预算选择，之后拟合全部126行并计算32行测试指标；未依据新测试成绩改变预算或选参。
CV线程并行，单个回归器n_jobs=1；此项控制计算资源，避免嵌套线程竞争。
BayesianOptimization采用已安装3.2.1的默认UCB(kappa=2.576)，保留默认GP设置；精确重复的原始提议以同一优化器随机点替代，确保200次实际CV计算，替代次数逐条记录。
LightGBM保留原subsample参数设置，未增加subsample_freq；完整实际默认参数见results/LightGBM/final_get_params.json。

4. 基准代码与记录
code/baseline_common.py：数据断言、统一CV、参数转换、优化、保存与指标计算。
code/run_XGBoost.py、run_LightGBM.py、run_GBDT.py、run_RandomForest.py：四个独立入口。
code/launch_all.py：按统一预算启动四个模型。
notebooks：四个模型的可执行Notebook入口，与同一公共模块一致。
results/各模型/trials.jsonl：每次提议的原始参数、有效参数、10个折MAE、目标、耗时与警告。
results/各模型/optimizer_state.json：优化器断点。
results/各模型/best_parameters.json：实际最终参数与CV分数。
results/各模型/final_get_params.json：最终管道及回归器完整参数，包括库默认值。
results/各模型/model_pipeline.joblib：包括已拟合标准化器的模型；XGB另有UBJ，LGB另有原生文本模型。
results/各模型/train_predictions.csv、test_predictions.csv、train_OOF_predictions.csv：含原行号的预测。
results/各模型/environment.json：该次实际导入版本和解释器。
results/各模型/metrics.json、COMPLETE.json：训练、OOF和测试指标，以及完整搜索计数和重载核对。
logs：完整标准输出及错误输出。
verification_runs：独立的小预算流程验证，只使用训练数据；不属于正式200次搜索，不计算测试指标。
provenance：历史原Notebook、旧基准预测及SHA256追溯；这些不是本次最终模型的运行入口。

5. 软件环境分开
AutoGluon参照：Python3.9.25，见requirements_AutoGluon_reference.txt及当日preflight。
四基准重跑：Python3.13.5，见requirements_baselines.txt及各模型environment.json。
这些文件记录实际使用的环境；不能将新的基准版本冒称原论文历史基准版本。此任务没有升级或安装任何依赖。

6. 运行示例
核对已保存AutoGluon预测和SHAP（不训练）：
  python code/autogluon_verified_workflow.py verify-cache

基准结果随包存在时，入口会保留并返回完成结果。若要从头复现，创建新工作区：
  python code/create_fresh_run.py --dest ../baseline_fresh_reproduction
  python ../baseline_fresh_reproduction/code/launch_all.py --init-points 20 --n-iter 180

单独运行一个基准：
  python code/run_XGBoost.py --init-points 20 --n-iter 180

核对已保存AG模型的预测（在AG1.4.0原兼容环境运行；不关闭版本检查）：
  python code/autogluon_verified_workflow.py predict-saved-model --model-path <saved_model_seed20> --output-dir <new_empty_directory>

另行完整训练AG（可选、耗时，须在AG环境运行；本次未执行）：
  python code/autogluon_verified_workflow.py train --output-dir <new_empty_directory> --compute-shap

新训练即使配方一致，也可能因硬件、时间预算内完成的候选、依赖可用性产生数值差异。原执行日志记录CatBoost和神经网络候选因依赖异常跳过；不要把安装在环境中的库都写成最终成功集成成员。

7. 论文修改范围
四基准新指标、图7、其他基准预测/残差图，以及比较排名、提升百分比等文字需按新结果核对。AG主模型的预测、图8/9 SHAP缓存继续使用已核实版本。
当前新实验同时纠正了输入、CV预处理、参数转换和预算/优化器种子等问题，且使用当前已记录的基准环境；新旧差异不能全部归因于删除序号。
原文只规定10折CV+贝叶斯优化，没有明确100或2000次数。新稿应如实补充本次200次预算。该预算不是最优参数或测试准确率的保证。

补充：autogluon_reference/figures中的图8、图9是既有16cm宽600 dpi图片的逐字节副本，未重绘。
全部正式结果完成后可运行 python code/summarize_results.py 重新生成汇总与图7。

XGBoost导出说明：200次搜索和模型拟合完成后，完整参数JSON因库默认missing=np.nan发生一次导出错误；现已把该默认值在参数JSON中记为字符串NaN，复用保存模型完成导出。未改模型参数、未重做搜索。详见ERROR_RESOLUTION.json及logs/final_status_after_export_recovery.json。
