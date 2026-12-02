/**
 * Faithful vector reconstruction of the user-supplied Figure 2 reference.
 * Preserves its conceptual multilayer stacking and illustrative SHAP panel.
 * These are reference-figure content, not a claim about the verified main fit.
 * No models, training data, or scientific result caches are modified or run.
 */
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const {execFileSync}=require('node:child_process');
const sharp=require('C:/Users/Wzq/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/sharp');
const ROOT=__dirname;
const PY='C:/Users/Wzq/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe';
const S=[],fits=[];
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
function add(s){S.push(s);}
function rect(x,y,w,h,fill,stroke='none',r=0,sw=.7,extra=''){add('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="'+r+'" fill="'+fill+'" stroke="'+stroke+'" stroke-width="'+sw+'" '+extra+'/>');}
function line(x1,y1,x2,y2,c='#1f518b',sw=.7,extra=''){add('<line x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'" stroke="'+c+'" stroke-width="'+sw+'" '+extra+'/>');}
function circle(x,y,r,c,stroke='none',sw=.5){add('<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'" stroke="'+stroke+'" stroke-width="'+sw+'"/>');}
function text(x,y,s,size=10,color='#080b11',weight='normal',anchor='start',max=0,style='normal',family='Times New Roman'){
 let fit='';
 if(max){const id=fits.length;fits.push({x,size,text:s,max,weight,style,family});fit=' data-fit="'+id+'"';}
 add('<text x="'+x+'" y="'+y+'" font-size="'+size+'" fill="'+color+'" font-weight="'+weight+'" text-anchor="'+anchor+'" font-style="'+style+'" font-family="'+family+'"'+fit+'>'+esc(s)+'</text>');
}
function raw(x,y,s,size=10,color='#080b11',more=''){add('<text x="'+x+'" y="'+y+'" font-size="'+size+'" fill="'+color+'" xml:space="preserve" '+more+'>'+s+'</text>');}
function math(x,y,base,sub='',size=10,anchor='start',color='#080b11'){
 raw(x,y,'<tspan font-style="italic">'+base+'</tspan>'+(sub?'<tspan font-style="italic" baseline-shift="sub" font-size="'+(size*.7)+'">'+sub+'</tspan>':''),size,color,'text-anchor="'+anchor+'"');
}
function lines(x,y,arr,size=10,gap=10.5,weight='normal',max=0){arr.forEach((s,i)=>text(x,y+i*gap,s,size,'#090c13',weight,'start',max));}
function panel(x,y,w,h){rect(x,y,w,h,'#ffffff','#2f568c',8,.7);}
function header(x,y,w,h,s,size=11){rect(x,y,w,h,'url(#dark)','none',3);text(x+w/2,y+h*.69,s,size,'#ffffff','bold','middle',w-8);}
function arrowRight(x,y,w=18,h=14){
 add('<path d="M '+x+' '+(y-h*.24)+' h '+(w-h*.46)+' v -'+h*.26+' l '+h*.46+' '+h*.5+' l -'+h*.46+' '+h*.5+' v -'+h*.26+' H '+x+' Z" fill="url(#arrow)"/>');
}
function arrowDown(x,y,len=18,w=10,fill='url(#arrow)'){
 add('<path d="M '+(x-w*.22)+' '+y+' h '+w*.44+' v '+(len-w*.45)+' h '+w*.28+' l -'+w*.5+' '+w*.45+' l -'+w*.5+' -'+w*.45+' h '+w*.28+' Z" fill="'+fill+'"/>');
}
let seed=20261202;
function rand(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;}
function beam(x,y,w,h,load=true){
 rect(x,y,w,h,'url(#concrete)','#111',0,.9);
 // Deterministic vector speckles and rust marks, with no original raster embedded.
 for(let i=0;i<72;i++){const xx=x+3+rand()*(w-6),yy=y+2+rand()*(h-4);circle(xx,yy,.16+rand()*.36,['#94968f','#8b8c84','#b7b8b2','#797d77'][i%4]);}
 for(let i=0;i<16;i++){const xx=x+w*.21+rand()*w*.17;line(xx,y+.5,xx+.2,y+1+rand()*3,'#b1865e',.25+rand()*.25);}
 const p=(px,py)=>(x+px*w)+' '+(y+py*h);
 add('<path d="M '+p(.38,.04)+' L '+p(.40,.20)+' L '+p(.45,.30)+' L '+p(.45,.43)+' L '+p(.48,.55)+' L '+p(.49,.71)+' L '+p(.51,.82)+' L '+p(.52,1)+' M '+p(.69,0)+' L '+p(.68,.17)+' L '+p(.63,.33)+' L '+p(.63,.48)+' L '+p(.59,.59)+' L '+p(.58,.76)+' L '+p(.56,1)+' M '+p(.63,.48)+' L '+p(.69,.53)+' L '+p(.72,.66)+' L '+p(.77,.72)+' M '+p(.78,.45)+' L '+p(.79,.60)+' L '+p(.84,.72)+' L '+p(.83,.85)+' L '+p(.87,1)+'" fill="none" stroke="#242421" stroke-width="'+Math.max(.35,w*.0045)+'"/>');
 add('<path d="M '+(x+8)+' '+(y+h)+' l -7 8 h 14 Z M '+(x+w-8)+' '+(y+h)+' l -7 8 h 14 Z" fill="#a8aaa5" stroke="#111" stroke-width=".65"/>');
 if(load){for(const xx of [x+w*.33,x+w*.69]){line(xx,y-20,xx,y-5,'#111',1.5);add('<path d="M '+(xx-3.5)+' '+(y-6)+' h 7 l -3.5 5 Z" fill="#111"/>');math(xx+5,y-12,'V','',11);}}
}
function tree(x,y,s=12,c='#0873d4'){
 add('<path d="M '+x+' '+(y-s*.7)+' l -'+s*.28+' '+s*.34+' h '+s*.12+' l -'+s*.25+' '+s*.35+' h '+s*.24+' v '+s*.25+' h '+s*.16+' v -'+s*.25+' h '+s*.24+' l -'+s*.25+' -'+s*.35+' h '+s*.12+' Z" fill="'+c+'"/>');
}
function forest(x,y){tree(x,y,12);tree(x-5,y+6,8);tree(x+5,y+6,8);}
function modelCard(y,label){
 rect(342,y,80,28,'#ffffff','#58a7fb',4,.6,'stroke-dasharray="2.2 1.8"');
 forest(356,y+14);forest(380,y+14);text(403,y+18,'⋯',15,'#205d9d','bold','middle');text(425,y+17,label,8.8);
}
function yhat(x,y,sub,size=11){raw(x,y,'<tspan font-style="italic">ŷ</tspan><tspan baseline-shift="sub" font-size="'+size*.7+'">'+sub+'</tspan>',size,'#0b0b15','text-anchor="middle"');}

add('<svg xmlns="http://www.w3.org/2000/svg" width="5490" height="2814" viewBox="0 0 915 469"><defs>');
add('<linearGradient id="dark" x2="0" y2="1"><stop stop-color="#164c8a"/><stop offset="1" stop-color="#1e5896"/></linearGradient>');
add('<linearGradient id="topDark" x2="0" y2="1"><stop stop-color="#1c4c82"/><stop offset="1" stop-color="#123f74"/></linearGradient>');
add('<linearGradient id="blue" x2="0" y2="1"><stop stop-color="#eff6ff"/><stop offset="1" stop-color="#e7f1fc"/></linearGradient>');
add('<linearGradient id="bag" x2="0" y2="1"><stop stop-color="#eaf3ff"/><stop offset="1" stop-color="#dceafa"/></linearGradient>');
add('<linearGradient id="purple" x2="0" y2="1"><stop stop-color="#f6f1fc"/><stop offset="1" stop-color="#eee8f9"/></linearGradient>');
add('<linearGradient id="green" x2="0" y2="1"><stop stop-color="#f3fbef"/><stop offset="1" stop-color="#e3f2df"/></linearGradient>');
add('<linearGradient id="orange" x2="0" y2="1"><stop stop-color="#fff1dc"/><stop offset="1" stop-color="#ffecd0"/></linearGradient>');
add('<linearGradient id="arrow"><stop stop-color="#a7c6ed"/><stop offset="1" stop-color="#2c69a8"/></linearGradient>');
add('<linearGradient id="bottom" x2="0" y2="1"><stop stop-color="#d8eaff"/><stop offset="1" stop-color="#bed9f8"/></linearGradient>');
add('<linearGradient id="concrete" x2="0" y2="1"><stop stop-color="#b2b1aa"/><stop offset="1" stop-color="#c5c6c0"/></linearGradient>');
add('<linearGradient id="pink" x2="0" y2="1"><stop stop-color="#f55192"/><stop offset="1" stop-color="#fc659f"/></linearGradient>');
add('<filter id="shadow" x="-10%" y="-20%" width="120%" height="150%"><feDropShadow dx="0" dy="1" stdDeviation=".7" flood-color="#728da7" flood-opacity=".35"/></filter>');
add('</defs><g font-family="Times New Roman" stroke-linejoin="round" stroke-linecap="round">');
rect(0,0,915,469,'#fff');
rect(3,4,910,33,'url(#topDark)','none',8);
text(458,25,'Methodology Framework: An AutoGluon-Based Predictive Approach for the Shear Capacity of Corroded RC Beams',15.1,'white','bold','middle',893);

// Left column.
panel(3,45,192,217);header(9,52,180,20,'Research Background & Motivation',11);
beam(19,100,161,27,true);
rect(19,144,5,5,'#0b0d15');
lines(27,152,['The shear capacity of corroded RC','beams is affected by multiple','coupled factors (section size,','material properties, reinforcement','parameters, shear span ratio, and','corrosion degree).'],10.5,10.3,'normal',159);
rect(19,212,5,5,'#0b0d15');
lines(27,220,['Traditional machine learning','suffers from strong dependence','on manual model selection and','hyperparameter tuning.'],10.5,10.3,'normal',159);
panel(3,270,192,165);header(9,277,109,17,'Experimental Data',11);
rect(29,302,21,19,'#9dcef7','#245f9c',0,.65);
for(const yy of [302,309,316,321])add('<ellipse cx="39.5" cy="'+yy+'" rx="10.5" ry="3" fill="'+(yy===302?'#b7ddfb':'#9dcef7')+'" stroke="#245f9c" stroke-width=".65"/>');
line(29,302,29,321,'#245f9c',.65);line(50,302,50,321,'#245f9c',.65);
rect(64,298,113,27,'#cce3f8','#a8cdf1',4,.6);
text(120.5,310,'Corroded RC beam',10.4,'#111','bold','middle');text(120.5,321,'test dataset',10.4,'#111','bold','middle');
rect(19,329,5,5,'#0b0d15');text(27,337,'Input variables (multiple factors)',10.8,'#080b11','normal','start',158);
const dr=[['Section dimensions (', 'b, h', ', etc.)'],['Material properties (','f','etc.'],['Reinforcement parameters (','rho','etc.'],['Shear span ratio (','lambda',')'],['Reinforcement corrosion degree (','eta',', etc.)']];
for(let i=0;i<5;i++)rect(21,341+i*12.3,165,12.5,'#d8e9fa','#8db9e3',2,.45);
raw(28,350,'Section dimensions (<tspan font-style="italic">b, h</tspan>, etc.)',10.1);
raw(28,362.3,'Material properties (<tspan font-style="italic">f′</tspan><tspan baseline-shift="sub" font-size="7">c</tspan>, <tspan font-style="italic">f</tspan><tspan baseline-shift="sub" font-size="7">y</tspan>, etc.)',10.1);
raw(28,374.6,'Reinforcement parameters (<tspan font-style="italic">ρ</tspan><tspan baseline-shift="sub" font-size="7">l</tspan>, <tspan font-style="italic">ρ</tspan><tspan baseline-shift="sub" font-size="7">v</tspan>, etc.)',9.7);
raw(28,386.9,'Shear span ratio (<tspan font-style="italic">λ</tspan>)',10.1);
raw(28,399.2,'Reinforcement corrosion degree (<tspan font-style="italic">η</tspan>, etc.)',9.7);
rect(19,407,5,5,'#0b0d15');text(27,413,'Output variable',10.8);
rect(20,415,166,14,'#ffe3e4','#ffb0b5',3,.45);
raw(103,425.5,'<tspan font-weight="bold">Shear capacity </tspan><tspan font-style="italic" font-weight="bold">V</tspan><tspan baseline-shift="sub" font-style="italic" font-size="7.5">u</tspan>',10.5,'#111','text-anchor="middle"');

// Main modelling panel and logo.
rect(214,45,488,363,'#fff','#91b7ee',11,.7);
header(220,53,476,26,'AutoGluon Automatic Ensemble Learning Modeling',14.2);
rect(227,91,112,32,'url(#blue)','#3c70ba',16,.6);
circle(247,107,11.5,'#1f66b0');
line(239,114,255,114,'#fff',.65);line(239,114,239,102,'#fff',.65);
for(let i=0;i<4;i++){rect(242+i*3.2,111-i*2.5,1.4,3+i*2.5,'#fff');}
add('<path d="M 241 108 l 4 -3 l 3 1 l 5 -6 M 250 100 h 3 v 3" fill="none" stroke="white" stroke-width=".7"/>');
text(264,111,'AutoGluon',13,'#105fa9','bold','start',69,'normal','Arial');
rect(350,95,337,24,'url(#orange)','#ffca82',4,.5);
text(518.5,110,'Automated model selection, hyperparameter tuning, and ensemble construction',10.5,'#111','normal','middle',326);
line(221,131,695,131,'#cadffc',.7);
arrowRight(195,155,19,14);arrowRight(195,337,19,14);

// Four reference columns.
rect(222,143,98,196,'url(#blue)','#c4d9f2',10,.7);
rect(222,143,98,32,'#dceafb','none',10);
text(271,158,'Candidate Learners',10.8,'#111','bold','middle',92);text(271,170,'(Model Training)',10.8,'#111','bold','middle',92);
['LightGBM','XGBoost','CatBoost','Random Forest','Extra Trees','KNN','Neural Network'].forEach((s,i)=>{
 rect(232,180+i*19.7,78,16.8,'#f9fcff','#7295bd',3,.65);text(271,192.1+i*19.7,s,10.1,'#111','normal','middle',74);
});
text(271,329,'⋯',13,'#111','normal','middle');
rect(334,143,124,197,'url(#bag)','none',10);
rect(334,143,124,32,'#d0e2fa','none',10);
text(396,158,'Bagging Ensemble',10.8,'#111','bold','middle');text(396,170,'(Base Level)',10.8,'#111','bold','middle');
modelCard(183,'Model 1');modelCard(220,'Model 2');modelCard(289,'Model k');
for(let i=0;i<3;i++)circle(380,263+i*5,1.0,'#111');
arrowRight(320,238,14,13);arrowRight(458,238,14,13);
rect(471,143,119,197,'url(#purple)','#c7b7ea',10,.65);
rect(471,143,119,32,'#e6ddf7','none',10);
text(530.5,158,'Multi-layer Stacking',10.8,'#111','bold','middle',112);text(530.5,170,'(Higher Level)',10.8,'#111','bold','middle');
text(530.5,194,'Level 1 (Base Models)',10.1,'#111','normal','middle',109);
rect(478,198,105,29,'#fffaff','#bda6e6',6,.65);
for(const x of [493,521,567])circle(x,212.5,9.4,'#e9e0f9','#bba6e2',.55);
yhat(493,216,'1',11);yhat(521,216,'2',11);text(544,215,'⋯',13,'#111','bold','middle');yhat(567,216,'k',11);
arrowDown(531,231,14,10,'#8c96d9');
rect(490,247,82,21,'#d4c4ed','#ad92d5',4,.65);text(531,260.5,'Meta-Learner',10.0,'#111','normal','middle');
arrowDown(531,272,14,10,'#8c96d9');
rect(478,288,105,45,'#f9f5ff','#c4aceb',6,.6);text(530.5,301,'Level 2 (Stacked Model)',9.7,'#111','normal','middle',100);
rect(506,309,48,19,'#e0d5f2','#c3b0e7',7,.6);yhat(530,321.5,'stack',12);
arrowRight(590,238,14,13);
rect(603,143,91,197,'url(#green)','#c6d8c0',10,.7);
rect(603,143,91,32,'#d9ecd3','none',10);
text(648.5,158,'Weighted Fusion',10.8,'#111','bold','middle');text(648.5,170,'(Final Model)',10.8,'#111','bold','middle');
rect(611,189,76,52,'#fcfefb','#a9cda2',6,.65);
raw(615,218,'<tspan font-style="italic">ŷ</tspan><tspan baseline-shift="sub" font-size="6.5">final</tspan><tspan> = </tspan>',9.5);
text(653,220,'∑',19,'#111','normal','middle');text(653,202,'M',7.5,'#111','normal','middle',0,'italic');text(653,229,'i=1',7.1,'#111','normal','middle');
raw(663,218,'<tspan font-style="italic">w</tspan><tspan baseline-shift="sub" font-size="6.7">i</tspan><tspan> · </tspan><tspan font-style="italic">ŷ</tspan><tspan baseline-shift="sub" font-size="6.7">i</tspan>',9.6);
rect(611,256,76,69,'#fcfefb','#a9cda2',6,.65);
text(634,289,'∑',20,'#111','normal','middle');text(634,270,'M',7.7,'#111','normal','middle',0,'italic');text(634,298,'i=1',7.2,'#111','normal','middle');
raw(645,287,'<tspan font-style="italic">w</tspan><tspan baseline-shift="sub" font-size="7">i</tspan> = 1',11);
raw(648.5,314,'<tspan font-style="italic">w</tspan><tspan baseline-shift="sub" font-size="7">i</tspan> ≥ 0',11,'#111','text-anchor="middle"');
add('<path d="M 231 370 h 77 l 10 12 l -10 11 h -77 Z" fill="url(#dark)"/>');
text(273,385,'Model Output',11.5,'#fff','bold','middle');
rect(324,370,363,24,'#e8f0fa','#4678b4',5,.65);text(505.5,386,'Final predictive model for the shear capacity of corroded RC beams',12,'#111','normal','middle',350);
arrowDown(459,408,27,22);

// Right SHAP illustration (reference content, not measured values).
panel(721,45,192,217);header(727,52,179,20,'SHAP Interpretability Analysis',11.2);
rect(738,81,5,5,'#0b0d15');lines(746,88,['Quantify the contribution of','input variables to the prediction','results.'],10.8,11.0,'normal',157);
rect(738,118,5,5,'#0b0d15');lines(746,125,['Analyze the global and local','influences of key factors.'],10.8,11.0,'normal',157);
const bx=758,by=228,bw=137;
line(bx,146,bx,by,'#1a1a1a',.55);line(bx,by,bx+bw,by,'#1a1a1a',.55);
const labels=[['η',''],['λ',''],['ρ','v'],['f','c'],['ρ','l'],['…','']];
const bars=[.190,.145,.116,.063,.045,.004];
bars.forEach((v,i)=>{const y=150+i*12.2;math(751,y+7,labels[i][0],labels[i][1],10.6,'end');rect(bx+1,y,v/.2*bw,9,['#f54d8d','#f8619b','#fa78a9','#fb8bb5','#fc9fc1','#ffa8ca'][i]);});
for(let i=0;i<5;i++){const x=bx+i*bw/4;line(x,by,x,by+3,'#111',.5);text(x,240,(i*.05).toFixed(2),8.2,'#111','normal','middle');}
text(826.5,253,'Mean |SHAP value|',9.7,'#111','normal','middle');
arrowRight(702,155,19,14);

// Prediction-system miniature.
panel(721,270,192,165);header(727,277,179,20,'Prediction System Development',11.2);
rect(737,306,160,100,'#2166a5','#174a7a',5,.9);rect(742,312,150,87,'#fff','#80a0c0',1,.5);
rect(744,313,146,27,'#dcecfb');
text(817,324,'Shear Capacity Prediction System',8.4,'#111','bold','middle',141);
text(817,333,'for Corroded RC Beams',8.4,'#111','bold','middle');
rect(744,340,54,57,'#f0f7fe');
beam(749,360,44,9,false);
text(803,351,'b (mm):',7.8);rect(834,342,50,9,'#fff','#a2bde0',1,.55);
text(803,365,'h (mm):',7.8);rect(834,356,50,9,'#fff','#a2bde0',1,.55);
text(803,378,'…',9);rect(834,369,50,9,'#fff','#a2bde0',1,.55);
text(803,392,'…',9);rect(819,385,65,11,'#0080c8','none',3);text(851.5,393,'Predict',8.4,'#fff','bold','middle');
circle(817,403,1.5,'#98b3d0');
add('<path d="M 805 407 h 25 l 2 14 h -29 Z" fill="#a1b6cb" stroke="#295185" stroke-width=".7"/>');
add('<path d="M 792 421 h 53 q 5 0 5 6 h -65 q 0 -6 7 -6 Z" fill="#9aadc9" stroke="#295185" stroke-width=".7"/>');
arrowRight(702,337,19,14);

// Bottom statement.
rect(3,442,910,23,'url(#bottom)','#77a6dc',10,.7,'filter="url(#shadow)"');
text(458,458.5,'A data-driven, automated, accurate, and interpretable framework for predicting the shear capacity of corroded RC beams.',13.2,'#070b0f','bold','middle',886);
add('</g></svg>');

// Measure text using the same installed font files; SVG textLength is not used.
const metricCode=[
 'import sys,json',
 'from PIL import ImageFont',
 'a=json.load(sys.stdin);out=[];cache={}',
 'for q in a:',
 ' f=(\"arialbd.ttf\" if q[\"weight\"]==\"bold\" else \"arial.ttf\") if q[\"family\"]==\"Arial\" else (\"timesbi.ttf\" if q[\"weight\"]==\"bold\" and q[\"style\"]==\"italic\" else \"timesbd.ttf\" if q[\"weight\"]==\"bold\" else \"timesi.ttf\" if q[\"style\"]==\"italic\" else \"times.ttf\")',
 ' k=(f,round(q[\"size\"]*20))',
 ' if k not in cache: cache[k]=ImageFont.truetype(\"C:/Windows/Fonts/\"+f,k[1])',
 ' out.append(cache[k].getlength(q[\"text\"])/20)',
 'json.dump(out,sys.stdout)'
].join('\n');
const widths=JSON.parse(execFileSync(PY,['-B','-c',metricCode],{input:JSON.stringify(fits),encoding:'utf8'}));
let svg=S.join('\n');
fits.forEach((q,i)=>{const a=Math.min(1,q.max/widths[i]);svg=svg.replace(' data-fit="'+i+'"',a<1?' transform="matrix('+a+' 0 0 1 '+(q.x*(1-a))+' 0)"':'');});
const svgName='Figure2_Framework_recreated_reference_vector.svg';
const pngName='Figure2_Framework_recreated_reference_600dpi_5490x2814.png';
fs.writeFileSync(path.join(ROOT,svgName),svg);
(async()=>{
 await sharp(Buffer.from(svg)).png({compressionLevel:9}).withMetadata({density:600}).toFile(path.join(ROOT,pngName));
 await sharp(Buffer.from(svg)).resize(1830,938).png().toFile(path.join(ROOT,'preview_1830x938.png'));
 const m=await sharp(path.join(ROOT,pngName)).metadata();
 if(m.width!==5490||m.height!==2814||m.density!==600)throw Error('Invalid dimensions');
 const sha=p=>crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
 fs.writeFileSync(path.join(ROOT,'reconstruction_manifest.json'),JSON.stringify({
  created_local_date:'2026-12-02',source_reference:'C:/Users/Wzq/AppData/Local/Temp/codex-clipboard-db436e3d-de91-4e80-87b2-466bb82836f7.png',
  larger_same_version_reference:'C:/Users/Wzq/Documents/ChatGPT/w/submission_second_20261201/provenance/original_figure_2.png',
  method:'New vector reconstruction; no original raster embedded and no raster upscaling',
  scope:'User-requested faithful copy of the reference conceptual diagram; multilayer stacking and SHAP illustrative bars retained from reference, not claims about verified final training',
  scientific_caveat:'Verified main AutoGluon fit used zero additional stacking levels; reference illustrative SHAP labels/order differ from actual Table 5 and Figures 8/9.',
  output_pixels:[5490,2814],dpi:600,effective_dpi_at_16cm:5490/(16/2.54),manuscript_not_modified:true,
  renderer_versions:sharp.versions,svg_sha256:sha(path.join(ROOT,svgName)),png_sha256:sha(path.join(ROOT,pngName))
 },null,2));
 console.log(JSON.stringify({png:path.join(ROOT,pngName),svg:path.join(ROOT,svgName),width:m.width,height:m.height,density:m.density}));
})().catch(e=>{console.error(e);process.exitCode=1;});
