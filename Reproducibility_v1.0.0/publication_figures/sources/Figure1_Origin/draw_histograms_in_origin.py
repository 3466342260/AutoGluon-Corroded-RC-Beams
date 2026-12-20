"""Run inside Origin 2026 with: run -pyf "<absolute path to this file>"

All plots are native Origin type-219 histograms. No model fitting or image
resampling is used. Outputs stay in this review folder until user approval.
"""
from pathlib import Path
from decimal import Decimal
import json, math, traceback, hashlib
import originpro as op

ROOT = Path(__file__).resolve().parent
DEST = ROOT/'review_files'
DEST.mkdir(exist_ok=True)

# column in the source workbook (zero-based), symbol, unit, bin start/end/step,
# x major tick increment, y upper limit and increment. Fixed bin widths follow
# the supplied original figure. The h panel now uses h, rather than d.
SPECS = [
    (1, r'\i(f)\+(′)\-(c)', 'MPa', 20,46,2,5,65,10),
    (2, r'\i(b)', 'mm', 120,260,10,20,60,10),
    (3, r'\i(h)', 'mm', 180,620,20,100,50,10),
    (4, r'\i(ρ)\-(l)', '%', 1.2,3.4,.2,.5,40,10),
    (5, r'\i(ρ)\-(v)', '%', .1,.95,.05,.2,35,5),
    (6, r'\i(f)\-(y)', 'MPa', 200,750,50,100,60,10),
    (7, r'\i(f)\-(yv)', 'MPa', 260,640,20,100,50,10),
    (8, r'\i(s)', 'mm', 80,320,20,50,70,10),
    (9, r'\i(a)/\i(d)', '', 1,4.8,.2,1,50,10),
    (10,r'\i(η)\-(l)', '%', 0,28,2,5,120,20),
    (11,r'\i(η)\-(w)', '%', 0,100,5,20,65,10),
    (12,r'\i(d)', 'mm', 120,540,20,100,55,10),
]

def log(message):
    with (ROOT/'origin_drawing_progress.txt').open('a',encoding='utf8') as f:
        f.write(message+'\n')
    print(message)

def independent_counts(values, start, end, step):
    lo, hi, inc = map(lambda x:Decimal(str(x)), (start,end,step))
    n = int((hi-lo)/inc)
    counts=[0]*n
    for value in values:
        v=Decimal(str(value))
        assert lo<=v<hi, (value,start,end)
        idx=int((v-lo)//inc)
        counts[idx]+=1
    return counts

def style_layer(gl, spec):
    col,symbol,unit,start,end,step,xtick,yend,ytick=spec
    gl.activate()
    gl.set_xlim(start,end,xtick)
    gl.set_ylim(0,yend,ytick)
    gl.axis('x').title = symbol + (f' ({unit})' if unit else '')
    gl.axis('y').title = 'Count'
    gl.lt_exec('''layer.fixed=1;layer.factor=1;
        layer.color=color(255,255,255);
        layer.x.rescale=1;layer.y.rescale=1;
        layer.x.showgrids=0;layer.y.showgrids=0;
        layer.x.opposite=1;layer.y.opposite=1;
        layer.x.ticks=10;layer.y.ticks=10;
        layer.x.minorticks=1;layer.y.minorticks=1;
        layer.x.thickness=0.6;layer.y.thickness=0.6;
        layer.x.ticklength=3;layer.y.ticklength=3;
        layer.x.mticklength=1.5;layer.y.mticklength=1.5;
        layer.x.label.font=font(Times New Roman);
        layer.y.label.font=font(Times New Roman);
        layer.x.label.pt=7;layer.y.label.pt=7;
        layer.x.label.color=1;layer.y.label.color=1;
        xb.font=font(Times New Roman);yl.font=font(Times New Roman);
        xb.fsize=8;yl.fsize=8;xb.color=1;yl.color=1;
        xb.rotate=0;yl.rotate=90;''')
    p=gl.plot_list()[0]
    p.color='#8080FF'
    p.transparency=0
    p.set_cmd('-pfb color(128,128,255)','-pbc color(255,255,255)','-pbw 0.15')
    legend=gl.label('legend')
    legend.text=r'\l(1) '+symbol
    legend.set_float('fsize',7)
    legend.set_int('showframe',1)
    gl.lt_exec('legend.font=font(Times New Roman);legend.color=1;')
    # Origin text object position and dimensions are in layer data coordinates.
    legend.set_float('x',end-(end-start)*.025-legend.get_float('dx')/2)
    legend.set_float('y',yend-yend*.04-legend.get_float('dy')/2)

try:
    log('START: Origin native histogram rendering')
    audit=json.loads((ROOT/'data_audit.json').read_text(encoding='utf8'))
    src=audit['files'][0]
    refrows=[r for r in src['sheets'][0]['rows'] if isinstance(r[0],(int,float))]
    assert len(refrows)==158
    # Use the actual imported Origin sheet and verify every numeric cell.
    original=op.find_sheet('w','[Book1]corr_beam')
    if not original:
        original=op.new_sheet('w',lname='Imported histogram Excel source')
        original.from_file(str(ROOT/'inputs'/'111.xlsx'))
    cols=[original.to_list(i) for i in range(14)]
    assert all(len(v)==158 for v in cols)
    assert all(float(refrows[r][c])==cols[c][r] for r in range(158) for c in range(14))
    # Store a self-contained numeric snapshot in the native project, independent
    # of the Excel data connector and its save/exclude-imported-data settings.
    data=op.new_sheet('w',lname='Histogram data 158 specimens')
    data.get_book().name='PlotData'
    data.name='Numeric158'
    data.cols=14
    for i,values in enumerate(cols):
        data.from_list(i,values,lname=src['sheets'][0]['header'][i])
    panels=[]
    native=[]
    for i,spec in enumerate(SPECS,1):
        col,symbol,unit,start,end,step,xtick,yend,ytick=spec
        g=op.new_graph(lname=f'Histogram {i:02d}',template='hist')
        g.name=f'Hist{i:02d}'
        g.lt_exec('page.nodark=1;page.basecolor=color(255,255,255);page.revcolor=0;page.aa=1;page.legendupdatemode=2;')
        gl=g[0]
        p=gl.add_plot(data,coly=col,type=219)
        gl.activate()
        gl.lt_exec(f'layer.plot1.boxchart.binBegin={start};layer.plot1.boxchart.binEnd={end};layer.plot1.boxchart.binSize={step};')
        p.set_cmd(f'-hbb {start}',f'-hbe {end}',f'-hbs {step}')
        gl.rescale()
        style_layer(gl,spec)
        gl.lt_exec('openBinWks nRecalculate:=2;')
        b=op.find_sheet('w')
        centers=b.to_list(0)
        counts=b.to_list(1)
        expected=independent_counts(cols[col],start,end,step)
        assert [int(x) for x in counts]==expected, (i,counts,expected)
        assert sum(counts)==158,(i,sum(counts))
        native.append(dict(panel=i,source_column=col+1,source_name=src['sheets'][0]['header'][col],symbol=symbol,unit=unit,n=158,minimum=min(cols[col]),maximum=max(cols[col]),bin_begin=start,bin_end=end,bin_size=step,centers=centers,counts=counts,independent_counts=expected,bin_sheet=str(b),graph=g.name))
        panels.append(g.name)
        log(f'PANEL {i:02d}: count sum 158, native counts verified')
    graphs='\n'.join(panels)
    op.lt_exec(f'''merge_graph option:=specified graphs:="{graphs}" row:=4 col:=3 dir:=horz keep:=1
        aspectratio:=0 unit:=inch width:=6.3 height:=5.5
        scalemode:=fixed fixfactor:=1 labeltext:=none;''')
    merged=op.find_graph()
    merged.name='Figure1'
    merged.lname='Figure 1 Parameter histograms corrected h'
    merged.lt_exec('page.nodark=1;page.basecolor=color(255,255,255);page.revcolor=0;page.aa=1;page.legendupdatemode=2;')
    assert len(merged)==12
    for i,gl in enumerate(merged):
        # Axes frames on a fixed 4 x 3 grid, percentages of the graph page.
        gl.set_int('unit',1)
        gl.set_float('left',7.5+(i%3)*32)
        gl.set_float('top',3.5+(i//3)*24)
        gl.set_float('width',25.8)
        gl.set_float('height',16.8)
        style_layer(gl,SPECS[i])
    merged.activate()
    stem='Figure1_Histograms_Origin_16cm_600dpi_review'
    for kind in ('png','tif'):
        merged.lt_exec(f'''expGraph type:={kind} path:="{DEST}" filename:="{stem}"
            tr1.unit:=0 tr1.width:=6.3 tr2.{kind}.dotsperinch:=600;''')
        log(f'EXPORTED: {kind}')
    # A vector version is also kept for journal production.
    merged.save_fig(str(DEST/(stem+'.pdf')),type='pdf')
    log('EXPORTED: pdf')
    op.save(str(DEST/'Figure1_Histograms_Origin_review.opju'))
    report=dict(source_path=src['path'],source_sha256=src['sha256'],n=158,source_numeric_values_match_training=True,
        excluded_non_data_row='Excel row 2 is a descriptive Chinese header, not a specimen',
        corrected_panel='h: use source Excel column D (180–610 mm), not d column M (130–521 mm)',
        graph='Figure1',layout='4 rows x 3 columns',color='#8080FF',font='Times New Roman',
        requested_width_in=6.3,requested_height_in=5.5,dpi=600,expected_pixels=[3780,3300],panels=native)
    (DEST/'Origin_histogram_counts_and_settings.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    log('DONE: project and exports saved in review workspace only')
except Exception:
    (ROOT/'origin_drawing_error.txt').write_text(traceback.format_exc(),encoding='utf8')
    log('ERROR: '+traceback.format_exc())
