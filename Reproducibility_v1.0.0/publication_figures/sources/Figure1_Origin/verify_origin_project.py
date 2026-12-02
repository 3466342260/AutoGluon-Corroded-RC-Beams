"""Verify the saved native Origin project by reopening it in Origin."""
from pathlib import Path
import json, traceback
import originpro as op
ROOT=Path(__file__).resolve().parent
DEST=ROOT/'review_files'
try:
    op.open(str(DEST/'Figure1_Histograms_Origin_review.opju'))
    data=op.find_sheet('w','[PlotData]Numeric158')
    audit=json.loads((ROOT/'data_audit.json').read_text(encoding='utf8'))
    rows=[r for r in audit['files'][0]['sheets'][0]['rows'] if isinstance(r[0],(int,float))]
    cols=[data.to_list(i) for i in range(14)]
    assert all(len(c)==158 for c in cols)
    assert all(float(rows[r][c])==cols[c][r] for r in range(158) for c in range(14))
    graph=op.find_graph('Figure1')
    assert len(graph)==12
    plots=[]
    for i,layer in enumerate(graph):
        plots.append(dict(panel=i+1,source=layer.get_str('plot1.name'),type=layer.get_int('plot1.pid'),unit=layer.get_int('unit'),bin_begin=layer.get_float('plot1.boxchart.binBegin'),bin_end=layer.get_float('plot1.boxchart.binEnd'),bin_size=layer.get_float('plot1.boxchart.binSize'),font=layer.get_int('x.label.font'),font_size=layer.get_float('x.label.pt')))
    assert all(p['type']==219 for p in plots)
    assert 'PlotData_D' in plots[2]['source'],plots[2]
    assert 'PlotData_M' in plots[11]['source'],plots[11]
    for g in op.graph_list('p'):
        if g.name!='Figure1':g.show=False
    for name in ['Book1','PlotData']:
        b=op.find_book('w',name)
        if b:b.show=False
    graph.activate()
    graph.lt_exec('win -z %H;')
    op.save(str(DEST/'Figure1_Histograms_Origin_review.opju'))
    report=dict(reopened_native_project=True,cached_numeric_values_match=True,cached_shape=[158,14],histogram_layers=12,plots=plots)
    (DEST/'Native_project_reopen_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print('NATIVE_PROJECT_VERIFIED: 158 x 14 cells, 12 histogram layers, h uses D and d uses M')
except Exception:
    (ROOT/'origin_project_verify_error.txt').write_text(traceback.format_exc(),encoding='utf8')
    print(traceback.format_exc())
