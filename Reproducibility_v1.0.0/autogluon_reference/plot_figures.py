"""Plot saved predictions/SHAP only. Never trains or recomputes SHAP."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COLORS=['#4C72B0','#55A868','#C44E52','#8172B2','#F4B76E']
PAPER_ORDER=['b (mm)','a / d','h (mm)','s (mm)','eta_w (%)','fyv (MPa)',
             'd (mm)','rho_v','fy (MPa)','f′c(MPa)','rho_l (%)','eta_l (%)']
LABELS={
    'b (mm)':r'$b$ (mm)', 'a / d':r'$a/d$', 'h (mm)':r'$h$ (mm)',
    's (mm)':r'$s$ (mm)', 'eta_w (%)':r'$\eta_{\mathrm{w}}$ (%)',
    'fyv (MPa)':r'$f_{\mathrm{yv}}$ (MPa)', 'd (mm)':r'$d$ (mm)',
    'rho_v':r'$\rho_{\mathrm{v}}$', 'fy (MPa)':r'$f_{\mathrm{y}}$ (MPa)',
    'f′c(MPa)':r"$f'_{\mathrm{c}}$ (MPa)", 'rho_l (%)':r'$\rho_{\mathrm{l}}$ (%)',
    'eta_l (%)':r'$\eta_{\mathrm{l}}$ (%)'
}

def settings():
    plt.rcParams.update({'font.family':'Times New Roman','font.size':8,
        'axes.labelsize':8,'axes.titlesize':10,'xtick.labelsize':7,'ytick.labelsize':7,
        'axes.unicode_minus':False,'mathtext.fontset':'custom',
        'mathtext.rm':'Times New Roman','mathtext.it':'Times New Roman:italic',
        'mathtext.bf':'Times New Roman:bold','savefig.dpi':600,'figure.dpi':120,
        'pdf.fonttype':42,'ps.fonttype':42})

def save(fig,path):
    fig.savefig(path,dpi=600,facecolor='white')
    fig.savefig(Path(path).with_suffix('.pdf'),facecolor='white')
    plt.close(fig)

def boxplot(frames,outpath):
    settings()
    names=list(frames)
    vals=[np.abs(frames[n]['True'].to_numpy()-frames[n]['Predicted'].to_numpy()) for n in names]
    fig,ax=plt.subplots(figsize=(170/25.4,90/25.4))
    box=ax.boxplot(vals,tick_labels=names,patch_artist=True,showfliers=False,widths=.55)
    for patch,color in zip(box['boxes'],COLORS):
        patch.set(facecolor=color,alpha=.65,edgecolor='black',linewidth=.7)
    for med in box['medians']:med.set(color='black',linewidth=1.1)
    for line in box['whiskers']+box['caps']:line.set(color='black',linewidth=.7)
    rng=np.random.RandomState(42)
    for i,y in enumerate(vals):
        ax.scatter(rng.normal(i+1,.06,size=len(y)),y,alpha=.45,s=12,color=COLORS[i],edgecolor='black',linewidth=.2)
    ax.set_ylabel('Absolute residual (kN)');ax.set_xlabel('Model')
    ax.set_title('Comparison of Absolute Residuals on the Testing Set',pad=7)
    ax.tick_params(axis='x',labelrotation=20)
    ax.grid(axis='y',linestyle='--',alpha=.4,linewidth=.6)
    fig.tight_layout(pad=.8)
    save(fig,outpath)

def shap_plots(values,X,outdir):
    import shap
    settings()
    np.random.seed(42)  # Deterministic beeswarm vertical jitter; SHAP values stay unchanged.
    outdir=Path(outdir)
    # Save the original algorithm's importance ordering for the reproduction check.
    shap.summary_plot(values,X,feature_names=[LABELS[x] for x in X.columns],
        max_display=len(X.columns),show=False,plot_size=(150/25.4,125/25.4))
    fig=plt.gcf();ax=plt.gca()
    ax.set_title('SHAP Beeswarm Plot',fontsize=10,pad=8)
    ax.set_xticks(np.arange(-25,176,25))
    for item in fig.findobj(matplotlib.text.Text):item.set_fontsize(8)
    fig.tight_layout(pad=.7)
    save(fig,outdir/'Figure8_seed20_actual_rank_600dpi.png')

    # Also supply the manuscript's requested fixed feature order, retaining numbers.
    order=[list(X.columns).index(n) for n in PAPER_ORDER]
    shap.summary_plot(values[:,order],X.iloc[:,order],
        feature_names=[LABELS[n] for n in PAPER_ORDER],sort=False,
        max_display=len(order),show=False,plot_size=(150/25.4,125/25.4))
    fig=plt.gcf();plt.gca().set_title('SHAP Beeswarm Plot',fontsize=10,pad=8)
    plt.gca().set_xticks(np.arange(-25,176,25))
    for item in fig.findobj(matplotlib.text.Text):item.set_fontsize(8)
    fig.tight_layout(pad=.7)
    save(fig,outdir/'Figure8_seed20_paper_order_600dpi.png')

    keys=['b (mm)','a / d','h (mm)','s (mm)','eta_w (%)','d (mm)']
    ticks={'b (mm)':np.arange(120,261,20),'a / d':np.arange(1,4.6,.5),
        'h (mm)':np.arange(200,601,100),'s (mm)':np.arange(100,301,50),
        'eta_w (%)':np.arange(0,101,20),'d (mm)':np.arange(150,501,50)}
    fig,axes=plt.subplots(2,3,figsize=(180/25.4,115/25.4))
    for ax,key in zip(axes.flat,keys):
        i=list(X.columns).index(key)
        ax.scatter(X[key].to_numpy(),values[:,i],s=10,alpha=.75,
            color='#1f77b4',edgecolor='black',linewidth=.2)
        ax.axhline(0,color='gray',linestyle='--',linewidth=.6)
        ax.set_xlabel(LABELS[key]);ax.set_ylabel('SHAP value of '+LABELS[key])
        ax.set_xticks(ticks[key])
        # Repeated titles above the dependence panels deliberately omitted.
        ax.grid(axis='both',linestyle='--',alpha=.3,linewidth=.5)
        ax.tick_params(labelsize=6.5)
    fig.tight_layout(pad=.6,w_pad=1.1,h_pad=1.2)
    save(fig,outdir/'Figure9_seed20_dependence_600dpi.png')

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',default=str(Path(__file__).resolve().parent))
    args=parser.parse_args();root=Path(args.run_dir)
    frames={}
    for model,filename in [('XGBoost','测试结果-xgboost.csv'),('LightGBM','测试结果-lightgbm.csv'),
        ('GBDT','测试结果-gbdt.csv'),('Random Forest','测试结果-randomforest.csv'),
        ('AutoGluon-WE','测试结果-autogluon-weightedensemble-final.csv')]:
        frames[model]=pd.read_csv(root/'inputs'/filename)
    boxplot(frames,root/'figures'/'Figure7_original_predictions_600dpi.png')
    pred=root/'cache'/'test_predictions_seed20.csv'
    if pred.exists():
        frames['AutoGluon-WE']=pd.read_csv(pred)
        boxplot(frames,root/'figures'/'Figure7_seed20_rerun_600dpi.png')
    shapfile=root/'cache'/'shap_values.npy'
    if shapfile.exists():shap_plots(np.load(shapfile),pd.read_csv(root/'cache'/'X_explain.csv',index_col=0),root/'figures')
