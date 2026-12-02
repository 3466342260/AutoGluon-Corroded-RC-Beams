"""Export publication figures from accepted saved data; never train a model."""
from pathlib import Path
import json,sys,hashlib,argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Polygon
from PIL import Image
sys.stdout.reconfigure(encoding='utf-8')
ROOT=Path(__file__).resolve().parents[1]
FIG=ROOT/'figures';REP=ROOT/'reports'
plt.rcParams.update({'font.family':'Times New Roman','font.size':10,'mathtext.fontset':'stix',
    'axes.labelsize':11,'axes.titlesize':11,'xtick.labelsize':9,'ytick.labelsize':9,
    'pdf.fonttype':42,'ps.fonttype':42})
BAR_COLORS=['#3553A4','#74A9CF','#BFE3EA','#F4B76E']

def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def save(fig,name):
    fig.savefig(FIG/(name+'.png'),dpi=600,facecolor='white')
    fig.savefig(FIG/(name+'.pdf'),facecolor='white')
    plt.close(fig)

def scores(f):
    y=f['True'].to_numpy();p=f['Predicted'].to_numpy();e=y-p
    return {'R2':float(1-np.sum(e**2)/np.sum((y-y.mean())**2)),
      'MAE_kN':float(np.mean(abs(e))),'MSE_kN2':float(np.mean(e**2)),
      'RMSE_kN':float(np.sqrt(np.mean(e**2))),'MAPE_percent':float(np.mean(abs(e/y))*100)}

def scientific_figures(table,gains,auto_train,auto_test):
    # Figure4 reproduces the original geometry, colors, error bands and saved points.
    fig,ax=plt.subplots(figsize=(6.3,6.3));fig.subplots_adjust(left=.12,right=.98,bottom=.11,top=.94)
    ax.scatter(auto_train['True'],auto_train['Predicted'],s=22,alpha=.7,label='Training',color='#1f77b4')
    ax.scatter(auto_test['True'],auto_test['Predicted'],s=26,alpha=.8,label='Testing',color='#ff7f0e')
    limit=max(auto_train[['True','Predicted']].to_numpy().max(),auto_test[['True','Predicted']].to_numpy().max())*1.1
    line=np.linspace(0,limit,200)
    for factor,style,label in ((1,'-','y = x'),(1.1,'--','y = x ±10%'),(.9,'--',None),(1.2,'-.','y = x ±20%'),(.8,'-.',None)):
        ax.plot(line,factor*line,'k'+style,lw=1.0,label=label)
    a=table.loc['AutoGluon-WE']
    message=f"$R^2$ = {a.R2:.4f}\n$RMSE$ = {a.RMSE_kN:.4f} kN\n$MAE$ = {a.MAE_kN:.4f} kN\n$MAPE$ = {a.MAPE_percent:.4f}%"
    ax.text(.58*limit,.28*limit,message,va='top',fontsize=10)
    ax.set(xlim=(0,limit),ylim=(0,limit),xlabel='Experimental value (kN)',ylabel='Predicted value (kN)',title='AutoGluon Weighted Ensemble')
    ax.legend(loc='upper left',fontsize=9);save(fig,'Figure4_AutoGluon_predictions_600dpi')
    # Figure5 uses original panel/model order and the original four colors.
    fig,axes=plt.subplots(2,2,figsize=(6.3,4.75));fig.subplots_adjust(left=.095,right=.985,bottom=.12,top=.95,hspace=.48,wspace=.25)
    names=['XGBoost','LightGBM','GBDT','Random Forest']
    for ax,(key,title) in zip(axes.flat,[('R2_improvement_percent',r'$R^2$ Improvement'),('MAE_reduction_percent','MAE Improvement'),('MAPE_reduction_percent','MAPE Improvement'),('RMSE_reduction_percent','RMSE Improvement')]):
        values=gains[key].to_numpy();bars=ax.bar(names,values,color=BAR_COLORS,edgecolor='black',linewidth=.5)
        ax.set_title(title,fontsize=10);ax.set_ylabel('Improvement (%)' if key.startswith('R2') else 'Reduction (%)',fontsize=9)
        ax.tick_params(axis='x',labelrotation=18,labelsize=8);ax.tick_params(axis='y',labelsize=8)
        ax.grid(axis='y',linestyle='--',alpha=.35,linewidth=.5);ax.set_ylim(0,max(values)*1.16)
        for bar,val in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,val+max(values)*.018,f'{val:.2f}%',ha='center',va='bottom',fontsize=8)
    save(fig,'Figure5_Metric_improvements_updated_600dpi')
    # Figure6 retains twelve bins and the exact unchanged AutoGluon test cache.
    fig=plt.figure(figsize=(6.3,4.8));gs=fig.add_gridspec(2,2,width_ratios=[4,1],height_ratios=[1,4],wspace=.05,hspace=.05,left=.12,right=.97,bottom=.13,top=.98)
    hx=fig.add_subplot(gs[0,0]);ax=fig.add_subplot(gs[1,0]);hy=fig.add_subplot(gs[1,1],sharey=ax)
    pred=auto_test['Predicted'].to_numpy();e=auto_test['True'].to_numpy()-pred
    ax.scatter(pred,e,s=28,alpha=.75,color='#1f77b4');ax.axhline(0,color='brown',ls='--',lw=1.1)
    ax.set_xlabel('Predicted value (kN)');ax.set_ylabel('Residual (kN)')
    hx.hist(pred,bins=12,alpha=.6,color='#1f77b4');hx.tick_params(labelbottom=False);hx.set_ylabel('Count',fontsize=9)
    hy.hist(e,bins=12,orientation='horizontal',alpha=.6,color='#1f77b4');hy.tick_params(labelleft=False);hy.set_xlabel('Count',fontsize=9)
    for box in (hx,hy):box.spines['right'].set_visible(False);box.spines['top'].set_visible(False)
    save(fig,'Figure6_AutoGluon_residuals_600dpi')

def main():
    global FIG,REP
    parser=argparse.ArgumentParser(description='Export Figures 4-6 from accepted cached results; no training.')
    parser.add_argument('--output-dir',required=True,help='New empty output directory')
    args=parser.parse_args()
    output=Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):raise RuntimeError('Output directory must be empty')
    FIG=output/'figures';REP=output/'reports'
    FIG.mkdir(parents=True,exist_ok=True);REP.mkdir(parents=True,exist_ok=True)
    table=pd.read_csv(ROOT/'inputs/Test_metrics_all_five_models.csv').set_index('model')
    auto_train=pd.read_csv(ROOT/'inputs/train_predictions_seed20.csv');auto_test=pd.read_csv(ROOT/'inputs/AutoGluon_test_predictions.csv')
    frames={name:pd.read_csv(ROOT/'inputs'/f'{name}_test_predictions.csv') for name in ('XGBoost','LightGBM','GBDT','RandomForest')}
    frames['AutoGluon-WE']=auto_test
    statistics=[]
    for name,f in frames.items():
        for key,val in scores(f).items():assert abs(val-table.loc[name,key])<1e-9,(name,key)
        e=abs(f['True'].to_numpy()-f['Predicted'].to_numpy());q=np.quantile(e,[.25,.5,.75])
        statistics.append({'model':name,'Q1':q[0],'median':q[1],'Q3':q[2],'IQR':q[2]-q[0],'maximum':float(max(e)),'mean':float(e.mean())})
    pd.DataFrame(statistics).to_csv(REP/'Figure7_boxplot_statistics.csv',index=False,encoding='utf-8-sig',float_format='%.17g')
    gains=[];a=table.loc['AutoGluon-WE']
    for name in ('XGBoost','LightGBM','GBDT','RandomForest'):
        b=table.loc[name]
        gains.append({'model':name,'R2_improvement_percent':float((a.R2-b.R2)/b.R2*100),
          **{short+'_reduction_percent':float((b[key]-a[key])/b[key]*100) for short,key in [('MAE','MAE_kN'),('RMSE','RMSE_kN'),('MAPE','MAPE_percent')]}})
    gains=pd.DataFrame(gains)
    gains.to_csv(REP/'Table4_improvements_full_precision.csv',index=False,encoding='utf-8-sig',float_format='%.17g')
    table.to_csv(REP/'Table3_test_metrics_full_precision.csv',encoding='utf-8-sig',float_format='%.17g')
    scientific_figures(table,gains,auto_train,auto_test)
    inventory=[]
    for p in sorted(FIG.glob('*.png')):
        with Image.open(p) as im:inventory.append({'file':p.name,'pixels':list(im.size),'dpi':im.info.get('dpi'),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    dump(REP/'figure_file_inventory.json',inventory)
    dump(REP/'plotting_environment.json',{'python':sys.version,'executable':sys.executable,'matplotlib':matplotlib.__version__,'pandas':pd.__version__,'numpy':np.__version__,'no_model_training':True,'cached_metrics_verified':True})
    print(gains.to_string(index=False));print(pd.DataFrame(statistics).to_string(index=False))
    print('Figures 4-6 exported from preserved results; no model or SHAP execution.')

if __name__=='__main__':main()
