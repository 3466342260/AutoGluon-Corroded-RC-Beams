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
    fig.savefig(Path(path).with_suffix('.tif'),dpi=600,facecolor='white',pil_kwargs={'compression':'tiff_lzw'})
    plt.close(fig)

def boxplot(frames,outpath):
    settings()
    names=list(frames)
    vals=[np.abs(frames[n]['True'].to_numpy()-frames[n]['Predicted'].to_numpy()) for n in names]
    fig,ax=plt.subplots(figsize=(6.3,6.3*90/170))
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


SOURCE_RUN='E:\\科研1\\computation 期刊投稿版\\seed20_reproduction_20261126'
FINAL_DIR='E:\\科研1\\computation 期刊投稿版\\投稿图片_16cm宽_600dpi原始文件_2026-11-26_213754'
ZIP_NAME='Figures7-9_16cm_600dpi_originals_2026-11-26_213754.zip'

def hash_file(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def main():
    from PIL import Image
    parser=argparse.ArgumentParser(description='Export Figures 7-9 from saved numbers at 16 cm / 600 dpi.')
    parser.add_argument('--output-dir',default=FINAL_DIR)
    parser.add_argument('--source-run-dir',default=SOURCE_RUN)
    args=parser.parse_args()
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    root=Path(args.source_run_dir)
    sources=[root/'cache'/'test_predictions_seed20.csv',root/'cache'/'shap_values.npy',root/'cache'/'X_explain.csv']
    inputs={str(p):hash_file(p) for p in sources}
    frames={}
    for model,filename in [('XGBoost','测试结果-xgboost.csv'),('LightGBM','测试结果-lightgbm.csv'),('GBDT','测试结果-gbdt.csv'),('Random Forest','测试结果-randomforest.csv')]:
        src=root/'inputs'/filename;inputs[str(src)]=hash_file(src);frames[model]=pd.read_csv(src)
    frames['AutoGluon-WE']=pd.read_csv(sources[0])
    assert all(np.allclose(f['True'],frames['AutoGluon-WE']['True'],rtol=0,atol=1e-10) for f in frames.values())
    values=np.load(sources[1]);X=pd.read_csv(sources[2],index_col=0)
    assert values.shape==(158,12) and len(X)==158
    boxplot(frames,out/'Figure7_Boxplot_16cm_600dpi.png')
    shap_plots(values,X,out)
    records=[]
    for p in sorted(out.glob('Figure*')):
        rec={'file':p.name,'bytes':p.stat().st_size,'sha256':hash_file(p)}
        if p.suffix.lower() in ['.png','.tif']:
            with Image.open(p) as im:
                rec.update(pixels=list(im.size),dpi=[float(v) for v in im.info.get('dpi',[])],effective_dpi_at_16cm=im.width*2.54/16)
                assert im.width>=3780,rec
                assert rec['dpi'] and min(rec['dpi'])>=599.9,rec
        records.append(rec)
    assert len(list(out.glob('*.png')))==3 and len(list(out.glob('*.tif')))==3 and len(list(out.glob('*.pdf')))==3
    assert all(hash_file(p)==digest for p,digest in inputs.items())
    metadata={'export_time_shanghai':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
        'placement_width_cm':16,'minimum_raster_width_pixels':3780,'render_dpi':600,
        'effective_dpi_at_16cm':3780*2.54/16,'old_images_resampled':False,'models_retrained':False,
        'shap_recomputed':False,'input_files_unchanged':True,'input_sha256':inputs,'files':records}
    (out/'原图像素与完整性校验.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    notes="""图7至图9 16 cm宽 600 dpi 原始导出文件

三张图均从已保存的预测与SHAP数值重新渲染，没有放大旧PNG，没有重新训练模型或计算SHAP。
每张PNG和TIFF均为3780像素宽，原生以600 dpi渲染；按16 cm宽排版的有效分辨率约600.075 dpi。
三张图分别同时提供PNG、LZW无损TIFF和矢量PDF。
保留数值、颜色和特征顺序；Times New Roman、变量上下标及依赖图标题处理沿用已核对版本。

传输与排版：
请将整个ZIP作为文件上传/发送。接收方解压后直接插入原始PNG或TIFF，并设为16 cm宽。
不要复制聊天中的预览图、截图或另存预览缩图；预览可能被缩为2048像素宽。
2048像素按16 cm宽排版只有约325.12 dpi。
只改DPI标签或放大2048像素旧图，不能替代本次从原数值重新渲染。
原图像素与完整性校验.json列出了尺寸、分辨率和SHA256，可用于确认传输后文件没有变动。

本次仅处理图7、图8、图9。图1至图6和图10没有重新导出。
"""
    (out/'原图传输与排版说明.txt').write_text(notes,encoding='utf-8-sig')
    code_dest=out/Path(__file__).name
    if Path(__file__).resolve()!=code_dest.resolve():shutil.copy2(__file__,code_dest)
    archive=out.parent/ZIP_NAME
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file():z.write(p,Path(out.name)/p.name)
    print(json.dumps({'output_dir':str(out),'zip':str(archive),'verification':metadata},ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
