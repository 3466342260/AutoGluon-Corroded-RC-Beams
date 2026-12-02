"""Fresh seed-20 reproduction in an isolated output directory.

Retains the original 12-feature cleaning, AutoGluon 1.4.0 best_quality,
10 bagging folds, one requested stacking level, r2 metric, numpy seed 42,
kmeans(20) background and Kernel SHAP nsamples=500. No existing model is
overwritten. Predictions, partitions and full SHAP arrays are persisted.
"""
from pathlib import Path
import os, sys, json, time, hashlib, shutil, traceback, datetime

ROOT=Path(__file__).resolve().parent
SOURCE=Path(r'E:\训练结果')
for name in ['inputs','cache','figures','tmp','mplconfig','numba_cache']:(ROOT/name).mkdir(exist_ok=True)
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['MPLBACKEND']='Agg'
os.environ['MPLCONFIGDIR']=str(ROOT/'mplconfig')
os.environ['NUMBA_CACHE_DIR']=str(ROOT/'numba_cache')
os.environ['TEMP']=str(ROOT/'tmp')
os.environ['TMP']=str(ROOT/'tmp')
os.environ['RAY_TMPDIR']=str(ROOT/'tmp')
os.environ['JOBLIB_TEMP_FOLDER']=str(ROOT/'tmp')
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')
START=time.time()

def write_json(path,data):
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,default=str),encoding='utf-8')

def status(stage,**kwargs):
    rec={'stage':stage,'time_shanghai':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
         'elapsed_seconds':time.time()-START,**kwargs}
    write_json(ROOT/'status.json',rec)
    print('STATUS',json.dumps(rec,ensure_ascii=False),flush=True)

def prepare():
    names=['111.xlsx','autogluon shap6.23.ipynb','autogluon final.ipynb','箱线图-2.ipynb',
        '测试结果-xgboost.csv','测试结果-lightgbm.csv','测试结果-gbdt.csv','测试结果-randomforest.csv',
        '测试结果-autogluon-weightedensemble-final.csv','AutoGluon_SHAP_feature_importance_final.csv']
    records=[]
    for name in names:
        src=SOURCE/name;dest=ROOT/'inputs'/name
        if not dest.exists():shutil.copyfile(src,dest)
        digest=hashlib.sha256(src.read_bytes()).hexdigest()
        assert digest==hashlib.sha256(dest.read_bytes()).hexdigest(),name+' source changed since snapshot'
        records.append({'source':str(src),'snapshot':str(dest),'sha256':digest})
    write_json(ROOT/'source_manifest.json',records)

def metrics(y,p):
    import numpy as np
    r=np.asarray(y)-np.asarray(p)
    return {'R2':float(1-np.sum(r*r)/np.sum((np.asarray(y)-np.mean(y))**2)),
        'MAE':float(np.mean(abs(r))),'RMSE':float(np.sqrt(np.mean(r*r))),
        'MAPE_percent':float(np.mean(abs(r/np.asarray(y)))*100)}

def main():
    prepare();status('importing_libraries')
    import warnings
    warnings.filterwarnings('ignore')
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from autogluon.tabular import TabularPredictor
    from plot_figures import boxplot,shap_plots,PAPER_ORDER
    np.random.seed(42)
    df=pd.read_excel(ROOT/'inputs'/'111.xlsx',engine='openpyxl')
    df.columns=[str(c).strip().replace('（','(').replace('）',')').replace(' ','') for c in df.columns]
    df=df.drop(columns=[c for c in ['序号','编号','index','Index','ID','id'] if c in df])
    df=df.rename(columns={'V(kN)':'V (kN)','b(mm)':'b (mm)','h(mm)':'h (mm)','d(mm)':'d (mm)',
        'a/d':'a / d','ηw(%)':'eta_w (%)','ηl(%)':'eta_l (%)','ρl(%)':'rho_l (%)','ρv':'rho_v',
        "f'c(MPa)":"f'c (MPa)",'fy(MPa)':'fy (MPa)','fyv(MPa)':'fyv (MPa)','s(mm)':'s (mm)'})
    target='V (kN)'
    assert len(df)==158 and df.shape[1]==13
    assert not df.isna().any().any()
    train,test=train_test_split(df,test_size=.2,random_state=20)
    X_train=train.drop(columns=[target]);y_train=train[target]
    X_test=test.drop(columns=[target]);y_test=test[target]
    X_explain=df.drop(columns=[target]).copy()
    train.to_csv(ROOT/'cache'/'train_data.csv',index=True,index_label='source_row_index',encoding='utf-8-sig')
    test.to_csv(ROOT/'cache'/'test_data.csv',index=True,index_label='source_row_index',encoding='utf-8-sig')
    X_explain.to_csv(ROOT/'cache'/'X_explain.csv',index=True,index_label='source_row_index',encoding='utf-8-sig')
    split={'seed':20,'train_indices':train.index.tolist(),'test_indices':test.index.tolist(),'feature_order':list(X_explain.columns)}
    write_json(ROOT/'cache'/'split_indices.json',split)
    old=pd.read_csv(ROOT/'inputs'/'测试结果-autogluon-weightedensemble-final.csv')
    assert np.allclose(y_test.to_numpy(),old['True'].to_numpy(),atol=1e-10,rtol=0)
    frames={}
    for model,fn in [('XGBoost','测试结果-xgboost.csv'),('LightGBM','测试结果-lightgbm.csv'),
        ('GBDT','测试结果-gbdt.csv'),('Random Forest','测试结果-randomforest.csv'),
        ('AutoGluon-WE','测试结果-autogluon-weightedensemble-final.csv')]:
        frames[model]=pd.read_csv(ROOT/'inputs'/fn)
        assert np.allclose(frames[model]['True'],y_test.to_numpy(),atol=1e-10,rtol=0)
    boxplot(frames,ROOT/'figures'/'Figure7_original_predictions_600dpi.png')
    write_json(ROOT/'run_config.json',{'data_seed':20,'numpy_seed':42,'label':target,'eval_metric':'r2',
        'fit_kwargs':{'presets':'best_quality','num_bag_folds':10,'num_stack_levels':1,'verbosity':2},
        'model_for_figures':'WeightedEnsemble_L2','shap':{'background':'kmeans on training data','background_size':20,
        'explained_rows':158,'features':12,'nsamples':500},'notes':[
        'No training time limit added; original fit arguments retained.',
        'WeightedEnsemble_L2 fixed to the manuscript model; test leaderboard never used to change selection.',
        'Model and data seed 17 originals untouched; all newly trained artifacts live here.',
        'Figure8_actual_rank follows original summary_plot sorting; paper_order is a separate formatting version.']})
    marker=ROOT/'cache'/'training_complete.json'
    model_path=ROOT/'model_seed20'
    if marker.exists():
        info=json.loads(marker.read_text(encoding='utf-8'))
        model_path=Path(info['model_path'])
        status('loading_completed_seed20_model',model_path=str(model_path))
        predictor=TabularPredictor.load(str(model_path))
    else:
        if model_path.exists() and any(model_path.iterdir()):
            raise RuntimeError('Partial model exists without training_complete marker; preserve it and choose a new attempt directory.')
        status('training_seed20',model_path=str(model_path),train_rows=len(train),test_rows=len(test))
        t=time.time()
        predictor=TabularPredictor(label=target,eval_metric='r2',path=str(model_path)).fit(
            train_data=train,presets='best_quality',num_bag_folds=10,num_stack_levels=1,verbosity=2)
        write_json(marker,{'model_path':str(model_path),'training_seconds':time.time()-t})
    if 'WeightedEnsemble_L2' not in predictor.model_names():
        raise RuntimeError('WeightedEnsemble_L2 not trained. No substitute model will be selected.')
    model='WeightedEnsemble_L2'
    predictor.leaderboard(silent=True).to_csv(ROOT/'cache'/'leaderboard_validation.csv',index=False,encoding='utf-8-sig')
    train_pred=np.asarray(predictor.predict(X_train,model=model)).flatten()
    test_pred=np.asarray(predictor.predict(X_test,model=model)).flatten()
    for name,y,p in [('train',y_train,train_pred),('test',y_test,test_pred)]:
        residual=y.to_numpy()-p
        pd.DataFrame({'source_row_index':y.index,'True':y.to_numpy(),'Predicted':p,
            'Residual':residual,'Absolute Residual':abs(residual)}).to_csv(ROOT/'cache'/(name+'_predictions_seed20.csv'),index=False,encoding='utf-8-sig')
    comparison={'model':model,'train':metrics(y_train,train_pred),'test':metrics(y_test,test_pred),
        'old_cached_test':metrics(old['True'],old['Predicted']),
        'test_prediction_max_abs_difference_vs_old_cache':float(np.max(abs(test_pred-old['Predicted'].to_numpy()))),
        'test_prediction_mean_abs_difference_vs_old_cache':float(np.mean(abs(test_pred-old['Predicted'].to_numpy())))}
    comparison['all_test_predictions_match_old_cache_at_1e-4']=bool(np.allclose(test_pred,old['Predicted'],atol=1e-4,rtol=0))
    write_json(ROOT/'cache'/'prediction_comparison.json',comparison)
    print('PREDICTION_COMPARISON',json.dumps(comparison,ensure_ascii=False),flush=True)
    frames['AutoGluon-WE']=pd.read_csv(ROOT/'cache'/'test_predictions_seed20.csv')
    boxplot(frames,ROOT/'figures'/'Figure7_seed20_rerun_600dpi.png')
    import shap
    shapfile=ROOT/'cache'/'shap_values.npy'
    if shapfile.exists():
        values=np.load(shapfile);status('loading_saved_shap_values')
    else:
        status('preparing_shap_background')
        background=shap.kmeans(X_train,20)
        np.savez_compressed(ROOT/'cache'/'shap_background.npz',data=background.data,weights=background.weights)
        def model_predict(x):
            x_df=pd.DataFrame(x,columns=X_explain.columns)
            return np.asarray(predictor.predict(x_df,model=model)).flatten()
        explainer=shap.KernelExplainer(model_predict,background)
        status('computing_shap',explained_rows=len(X_explain),nsamples=500)
        t=time.time()
        values=explainer.shap_values(X_explain,nsamples=500)
        if isinstance(values,list):values=values[0]
        values=np.asarray(values)
        assert values.shape==(158,12)
        np.save(shapfile,values)
        np.save(ROOT/'cache'/'shap_expected_value.npy',np.asarray(explainer.expected_value))
        np.save(ROOT/'cache'/'shap_predictions_X_explain.npy',model_predict(X_explain.to_numpy()))
        write_json(ROOT/'cache'/'shap_complete.json',{'seconds':time.time()-t,'shape':list(values.shape),
            'expected_value':np.asarray(explainer.expected_value).tolist(),'feature_order':list(X_explain.columns),
            'sample_row_indices':X_explain.index.tolist(),'nsamples':500})
    importance=pd.DataFrame({'Feature':X_explain.columns,'mean_abs_SHAP':abs(values).mean(axis=0)}).sort_values('mean_abs_SHAP',ascending=False)
    importance.to_csv(ROOT/'cache'/'SHAP_feature_importance_seed20.csv',index=False,encoding='utf-8-sig')
    paper_vals=[19.2492,13.7744,9.4943,8.8526,8.2328,6.8343,6.4047,6.1500,2.6360,2.5575,2.0728,.5633]
    lookup=importance.set_index('Feature')['mean_abs_SHAP']
    pd.DataFrame({'Feature':PAPER_ORDER,'manuscript_mean_abs_SHAP':paper_vals,
        'rerun_mean_abs_SHAP':[float(lookup[n]) for n in PAPER_ORDER]}).to_csv(ROOT/'cache'/'SHAP_comparison_with_manuscript.csv',index=False,encoding='utf-8-sig')
    status('plotting_shap_figures',actual_feature_rank=importance['Feature'].tolist())
    shap_plots(values,X_explain,ROOT/'figures')
    print('SHAP_IMPORTANCE\n'+importance.to_string(index=False),flush=True)
    manifest=json.loads((ROOT/'source_manifest.json').read_text(encoding='utf-8'))
    assert all(hashlib.sha256(Path(x['source']).read_bytes()).hexdigest()==x['sha256'] for x in manifest)
    status('complete',test_metrics=comparison['test'],matches_old_prediction_cache=comparison['all_test_predictions_match_old_cache_at_1e-4'],
        shap_top_features=importance['Feature'].head(5).tolist(),outputs=str(ROOT/'figures'))

if __name__=='__main__':
    try:main()
    except BaseException as e:
        status('failed',error=repr(e));traceback.print_exc();raise
