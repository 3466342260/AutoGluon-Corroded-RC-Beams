# Native 600 dpi export at 16 cm manuscript placement width.
# Replots saved numbers; never resamples old images or trains/evaluates models.
from pathlib import Path
import os, json, hashlib, shutil, zipfile, argparse, datetime
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['MPLBACKEND']='Agg'
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parent/'mplconfig_16cm'))
os.environ.setdefault('NUMBA_CACHE_DIR',str(Path(__file__).resolve().parent/'numba_cache_16cm'))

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
    'rho_v':r'$\rho_{\mathrm{v}}$ (%)', 'fy (MPa)':r'$f_{\mathrm{y}}$ (MPa)',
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
    fig.savefig(Path(path).with_suffix('.tif'),dpi=600,facecolor='white',pil_kwargs={'compression':'tiff_lzw'})
    plt.close(fig)

def configure_plot():
    plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 8,
                         'axes.labelsize': 9, 'axes.titlesize': 9,
                         'xtick.labelsize': 8, 'ytick.labelsize': 8,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})


def boxplot(frames,outpath):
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
    path = Path(outpath)
    fig.savefig(path, dpi=600, facecolor='white')
    fig.savefig(path.with_suffix('.pdf'), facecolor='white')
    plt.close(fig)


def shap_plots(values,X,outdir):
    import shap
    settings()
    np.random.seed(42)  # Deterministic beeswarm vertical jitter; SHAP values stay unchanged.
    outdir=Path(outdir)
    # Save the original algorithm's importance ordering for the reproduction check.
    shap.summary_plot(values,X,feature_names=[LABELS[x] for x in X.columns],
        max_display=len(X.columns),show=False,plot_size=(6.3,6.3*125/150))
    fig=plt.gcf();ax=plt.gca()
    ax.set_title('SHAP Beeswarm Plot',fontsize=10,pad=8)
    ax.set_xticks(np.arange(-25,176,25))
    for item in fig.findobj(matplotlib.text.Text):item.set_fontsize(8)
    fig.tight_layout(pad=.7)
    save(fig,outdir/'Figure8_SHAP_Beeswarm_16cm_600dpi.png')

    keys=['b (mm)','a / d','h (mm)','s (mm)','eta_w (%)','d (mm)']
    ticks={'b (mm)':np.arange(120,261,20),'a / d':np.arange(1,4.6,.5),
        'h (mm)':np.arange(200,601,100),'s (mm)':np.arange(100,301,50),
        'eta_w (%)':np.arange(0,101,20),'d (mm)':np.arange(150,501,50)}
    fig,axes=plt.subplots(2,3,figsize=(6.3,6.3*115/180))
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
    save(fig,outdir/'Figure9_SHAP_Dependence_16cm_600dpi.png')



def main():
    parser=argparse.ArgumentParser(description='Render current Figures 7-9 from saved data; no model execution or SHAP recomputation.')
    parser.add_argument('--output-dir',required=True,help='A new empty output directory')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    out=Path(args.output_dir).resolve()
    if out.exists() and any(out.iterdir()):
        raise RuntimeError('Output directory must be empty; existing outputs are preserved.')
    out.mkdir(parents=True,exist_ok=True)
    frames={}
    for model,label in [('XGBoost','XGBoost'),('LightGBM','LightGBM'),('GBDT','GBDT'),('RandomForest','Random Forest')]:
        frames[label]=pd.read_csv(root/'results'/model/'test_predictions.csv')
    frames['AutoGluon-WE']=pd.read_csv(root/'inputs/AutoGluon_test_predictions.csv')
    truth=frames['AutoGluon-WE']['True'].to_numpy()
    assert all(len(f)==32 and np.allclose(f['True'],truth,rtol=0,atol=1e-10) for f in frames.values())
    cache=root/'autogluon_reference/cache'
    values=np.load(cache/'shap_values.npy',allow_pickle=False)
    X=pd.read_csv(cache/'X_explain.csv',index_col='source_row_index')
    assert values.shape==(158,12) and X.shape==(158,12)
    boxplot(frames,out/'Figure7_Boxplot_16cm_600dpi.png')
    shap_plots(values,X,out)
    print('Exported current Figures 7-9 from preserved predictions and SHAP values. No model was trained or loaded.')

if __name__=='__main__':main()
