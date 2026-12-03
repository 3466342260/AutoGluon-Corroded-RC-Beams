"""Export full-precision metrics from saved predictions, without loading models."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
def scores(frame):
    y=frame['True'].to_numpy(dtype=float)
    p=frame['Predicted'].to_numpy(dtype=float)
    e=y-p
    return {'n':len(y),'R2':float(1-(e**2).sum()/((y-y.mean())**2).sum()),
            'MAE_kN':float(abs(e).mean()),'MSE_kN2':float((e**2).mean()),
            'RMSE_kN':float(np.sqrt((e**2).mean())),
            'MAPE_percent':float(abs(e/y).mean()*100)}
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    out=args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise RuntimeError('Choose a new or empty output directory.')
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for model in ('XGBoost','LightGBM','GBDT','RandomForest'):
        rows.append({'model':model,**scores(pd.read_csv(ROOT/'results'/model/'test_predictions.csv'))})
    rows.append({'model':'AutoGluon-WE',**scores(pd.read_csv(ROOT/'inputs/AutoGluon_test_predictions.csv'))})
    table=pd.DataFrame(rows)
    table.to_csv(out/'Test_metrics_all_five_models.csv',index=False,float_format='%.17g')
    auto=rows[-1];gains=[]
    for baseline in rows[:-1]:
        gains.append({'baseline':baseline['model'],
            'R2_improvement_percent':(auto['R2']-baseline['R2'])/baseline['R2']*100,
            **{k+'_reduction_percent':(baseline[k]-auto[k])/baseline[k]*100
               for k in ('MAE_kN','RMSE_kN','MAPE_percent')}})
    pd.DataFrame(gains).to_csv(out/'Table4_improvements_full_precision.csv',index=False,float_format='%.17g')
    print(table.to_string(index=False))
if __name__=='__main__':main()
