"""Export publication figures from accepted saved data; never train a model."""
from pathlib import Path
import json,sys,hashlib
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

def diagram_axes(size):
    fig,ax=plt.subplots(figsize=size);fig.subplots_adjust(0,0,1,1);ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off');return fig,ax
def box(ax,x,y,w,h,label,fill='#eef4fc',edge='#28558a',fs=8,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.006,rounding_size=0.01',facecolor=fill,edgecolor=edge,lw=.65))
    ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=fs,fontweight='bold' if bold else 'normal')
def arrow(ax,p,q,color='#222222',lw=.8):ax.annotate('',xy=q,xytext=p,arrowprops={'arrowstyle':'-|>','lw':lw,'color':color,'shrinkA':2,'shrinkB':2})

def framework_figures():
    fig,ax=diagram_axes((6.3,4.0))
    box(ax,.015,.91,.97,.07,'AutoGluon framework for shear capacity prediction',fill='#214f85',fs=10,bold=True)
    # White title over original dark-blue palette.
    ax.texts[-1].set_color('white')
    box(ax,.015,.49,.21,.37,'Research background\n\nCorroded RC beams\nGeometry, material,\nreinforcement and\ncorrosion effects',fs=8)
    box(ax,.015,.08,.21,.34,'Experimental database\n\n158 beam tests\n12 physical inputs\nTarget: V (kN)',fs=8)
    x=.27;w=.46
    labels=[('Candidate learners\nLightGBM, XGBoost, CatBoost,\nRF, ExtraTrees, KNN and neural networks','#e6f0ff'),
            ('Dynamic stacking assessment\nMain fit: zero additional stacking levels','#ece4fa'),
            ('10-fold bagging\nOut-of-fold predictions and internal R²\nTraining data only','#dbeaff'),
            ('Final weighted ensemble\nLightGBM 0.625 + XGBoost 0.375\nWeightedEnsemble_L2','#e1f1de')]
    for y,(label,color) in zip((.70,.50,.30,.10),labels):box(ax,x,y,w,.145,label,fill=color,fs=7.8)
    for yy in (.70,.50,.30):arrow(ax,(.50,yy),(.50,yy-.055))
    arrow(ax,(.226,.66),(.27,.77));arrow(ax,(.226,.25),(.27,.57))
    box(ax,.78,.49,.205,.37,'Kernel SHAP\n\n20 training-based\nk-means centres\n158 explained cases\nnsamples = 500',fs=7.8)
    box(ax,.78,.08,.205,.34,'Prediction interface\n\nSingle-case and\nbatch assessment\nusing the saved\nAutoGluon model',fs=7.8)
    arrow(ax,(.73,.17),(.78,.25))
    ax.plot([.736,.755,.755],[.22,.22,.675],color='#222222',lw=.8)
    arrow(ax,(.755,.675),(.78,.675))
    save(fig,'Figure2_Framework_verified_600dpi')
    # The six-stage vertical workflow retains the original blue/red comparison.
    fig,ax=diagram_axes((3.88,5.82))
    layers=[(.87,.095,'Data preparation\n158 specimens; retain 12 physical inputs; remove identifiers'),
            (.745,.085,'Saved seed-20 split\n126 training specimens / 32 test specimens')]
    for y,h,label in layers:box(ax,.06,y,.88,h,label,fill='#f4f4f4',edge='#333333',fs=7.4)
    arrow(ax,(.5,.87),(.5,.83));arrow(ax,(.5,.745),(.5,.70))
    box(ax,.035,.36,.45,.33,'Conventional ML baselines\n\nXGBoost · LightGBM\nGBDT · Random Forest\n\n10-fold CV + Bayesian search\nMean fold MAE selection\n20 random + 180 Bayesian points',fill='#eaf3ff',fs=7.2)
    box(ax,.515,.36,.45,.33,'AutoGluon\n\nTabularPredictor: best_quality\n10-fold bagging; DyStack\nMain fit: 0 extra stack levels\n\nOut-of-fold R² selection\nWeightedEnsemble_L2',fill='#fff0ee',edge='#b53030',fs=7.2)
    ax.plot([.5,.5,.26],[.71,.705,.705],color='#333',lw=.7);arrow(ax,(.26,.705),(.26,.69));arrow(ax,(.5,.705),(.74,.69))
    box(ax,.06,.23,.88,.085,'Final parameters and models fixed\nSelection based on training-set internal validation',fill='#f4f4f4',edge='#333',fs=7.5)
    arrow(ax,(.26,.36),(.5,.315));arrow(ax,(.74,.36),(.5,.315))
    box(ax,.06,.115,.88,.08,'Evaluation on the same saved test set\nR², MAE, RMSE and MAPE',fill='#f4f4f4',edge='#333',fs=7.5)
    arrow(ax,(.5,.23),(.5,.195))
    box(ax,.06,.015,.88,.065,'SHAP analysis of the final AutoGluon ensemble',fill='#f4f4f4',edge='#333',fs=7.5)
    arrow(ax,(.5,.115),(.5,.08))
    save(fig,'Figure3_Workflow_verified_600dpi')

def main():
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
    scientific_figures(table,gains,auto_train,auto_test);framework_figures()
    inventory=[]
    for p in sorted(FIG.glob('*.png')):
        with Image.open(p) as im:inventory.append({'file':p.name,'pixels':list(im.size),'dpi':im.info.get('dpi'),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    dump(REP/'figure_file_inventory.json',inventory)
    dump(REP/'plotting_environment.json',{'python':sys.version,'executable':sys.executable,'matplotlib':matplotlib.__version__,'pandas':pd.__version__,'numpy':np.__version__,'no_model_training':True,'cached_metrics_verified':True})
    print(gains.to_string(index=False));print(pd.DataFrame(statistics).to_string(index=False))
    print('Five figures redrawn; accepted cached Figure1,7,8,9 retained; Figure10 unresolved source preserved.')

if __name__=='__main__':main()
