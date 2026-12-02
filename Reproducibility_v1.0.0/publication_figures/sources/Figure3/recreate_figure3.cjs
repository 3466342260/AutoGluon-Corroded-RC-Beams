/**
 * Native vector reconstruction of the workflow diagram supplied on 2026-12-02.
 * Reference wording/layout retained. No data/model fitting or SHAP computation.
 */
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const {execFileSync}=require('node:child_process');
const sharp=require('C:/Users/Wzq/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/sharp');
const PY='C:/Users/Wzq/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe';
const ROOT=__dirname,S=[],fits=[];
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const add=s=>S.push(s);
function rect(x,y,w,h,fill,stroke,r=0,sw=.8,more=''){
 add('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="'+r+'" fill="'+fill+'" stroke="'+stroke+'" stroke-width="'+sw+'" '+more+'/>');
}
function line(x1,y1,x2,y2,color='#171717',sw=.9,more=''){
 add('<line x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'" stroke="'+color+'" stroke-width="'+sw+'" '+more+'/>');
}
function text(x,y,s,size=12,weight='normal',color='#080808',max=0){
 let more='';
 if(max){const id=fits.length;fits.push({x,size,text:s,max,weight});more=' data-fit="'+id+'"';}
 add('<text x="'+x+'" y="'+y+'" text-anchor="middle" font-size="'+size+'" font-weight="'+weight+'" fill="'+color+'"'+more+'>'+esc(s)+'</text>');
}
function raw(x,y,s,size=12,color='#080808'){
 add('<text x="'+x+'" y="'+y+'" text-anchor="middle" font-size="'+size+'" fill="'+color+'" xml:space="preserve">'+s+'</text>');
}
function down(x,y1,y2,sw=.9){
 line(x,y1,x,y2-6,'#171717',sw);
 add('<path d="M '+(x-3.4)+' '+(y2-7)+' L '+x+' '+y2+' L '+(x+3.4)+' '+(y2-7)+' Z" fill="#080808"/>');
}
function layer(y,h,labels,cy){
 rect(16,y,86.5,h,'url(#layer)','#c77c32',4.1,.8);
 const start=y+h/2-(labels.length-1)*8.4+4.2;
 labels.forEach((s,i)=>text(59.25,start+i*16.8,s,13.0,'bold','#0a0a0a',77));
 add('<circle cx="108" cy="'+cy+'" r="2.8" fill="#080808"/>');
 line(111,cy,167.4,cy,'#313131',.8,'stroke-dasharray="2.7 2.6"');
}
function grey(x,y,w,h){rect(x,y,w,h,'url(#grey)','#222222',3.1,1.0);}

add('<svg xmlns="http://www.w3.org/2000/svg" width="3780" height="5670" viewBox="0 0 582 873"><defs>');
add('<linearGradient id="grey" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#f8f8f8"/><stop offset="1" stop-color="#eeeeee"/></linearGradient>');
add('<linearGradient id="layer" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#fff9ee"/><stop offset="1" stop-color="#fff0dc"/></linearGradient>');
add('<linearGradient id="blueArea" x2="0" y2="1"><stop stop-color="#f8fcff"/><stop offset="1" stop-color="#eff8ff"/></linearGradient>');
add('<linearGradient id="blueCard" x2="1" y2="1"><stop stop-color="#e8f4ff"/><stop offset="1" stop-color="#deeeff"/></linearGradient>');
add('<linearGradient id="blueSearch" x2="0" y2="1"><stop stop-color="#dceaff"/><stop offset="1" stop-color="#e0efff"/></linearGradient>');
add('<linearGradient id="redArea" x2="0" y2="1"><stop stop-color="#fff9f4"/><stop offset="1" stop-color="#fff2ed"/></linearGradient>');
add('<linearGradient id="redCard" x2="0" y2="1"><stop stop-color="#fff9f5"/><stop offset="1" stop-color="#ffe9e0"/></linearGradient>');
add('<linearGradient id="redSearch" x2="0" y2="1"><stop stop-color="#fffefb"/><stop offset="1" stop-color="#fff2e8"/></linearGradient>');
add('</defs><g font-family="Times New Roman" stroke-linecap="round" stroke-linejoin="round">');
rect(0,0,582,873,'#ffffff','none');

// The dashed layer guide is drawn behind the orange labels.
line(58.7,85.8,58.7,828.3,'#555555',.8,'stroke-dasharray="3.4 2.6"');
layer(25.4,60.8,['Data Layer'],54.8);
layer(118.3,57.0,['Data Partition','Layer'],146.6);
layer(204.5,57.0,['Model Training','Layer'],232.3);
layer(560.3,64.5,['Model Selection','Layer'],593.1);
layer(657.4,66.5,['Evaluation','Layer'],690.4);
layer(761.8,66.5,['Interpretation','Layer'],794.5);

// Data and shared training stages.
grey(167.5,21.7,393.2,66.7);
text(364.1,44.0,'Data Collection & Preprocessing',14.2,'bold','#080808',378);
text(364.1,60.8,'Data cleaning, missing-value handling,',12.0);
text(364.1,75.2,'feature screening, normalization.',12.0);
down(363.2,88.4,118.4);

grey(167.5,119.5,393.2,55.4);
text(364.1,143.4,'Data Splitting',14.2,'bold');
text(364.1,159.1,'80% Training Set / 20% Independent Test Set',12.0);
down(363.2,174.9,204.7);

grey(167.5,205.5,393.2,50.6);
text(364.1,227.6,'Model Training and Internal Validation',14.2,'bold','#080808',377);
text(364.1,244.1,'Training on the training set with cross-validation and model selection',12.0,'normal','#080808',378);
line(363.2,256.1,363.2,273.0);
line(223.7,273.0,465.5,273.0);
down(223.7,273.0,291.8);down(465.5,273.0,291.8);

// Left blue reference branch.
rect(109.5,292.5,227.5,236.7,'url(#blueArea)','#3779ff',4.8,1.0,'stroke-dasharray="6 4"');
text(223.25,314.0,'Traditional Machine Learning',13.7,'bold','#00248b',214);
text(223.25,331.4,'(Baseline Models)',13.7,'bold','#00248b');
const cards=[
 {x:120.5,w:44.7,label:['XGBoost']},
 {x:171.5,w:45.0,label:['LightGBM']},
 {x:223.1,w:52.5,label:['Random','Forest']},
 {x:283.1,w:44.9,label:['GBDT']}
];
cards.forEach(c=>{
 rect(c.x,346.3,c.w,91.3,'url(#blueCard)','#4479ff',6.2,.85);
 const y=c.label.length===1?396.1:389.4;
 c.label.forEach((s,i)=>text(c.x+c.w/2,y+i*13.5,s,10.7,'normal','#080808',c.w-5));
});
rect(119.5,447.2,210.4,75.2,'url(#blueSearch)','#4479ff',4.3,.85);
text(224.7,467.0,'10-fold Cross-Validation +',12.2,'bold','#00248b',198);
text(224.7,481.8,'Bayesian Optimization',12.2,'bold','#00248b',198);
text(224.7,498.2,'Hyperparameter tuning and',11.5);
text(224.7,512.5,'model training',11.5);

// Right red reference branch. Reference stacking wording is intentionally retained.
rect(353.5,292.5,212.5,236.7,'url(#redArea)','#ff5454',4.8,.9,'stroke-dasharray="6 4"');
text(459.75,314.0,'Automated Machine Learning',13.7,'bold','#f00000',201);
text(459.75,331.4,'(AutoGluon)',13.7,'bold','#f00000');
line(463.8,342.2,463.8,358.2,'#2c2c2c',.8);
rect(398.5,358.6,126.3,66.1,'url(#redCard)','#ff4242',6.8,.9);
text(461.65,388.7,'AutoGluon',13.8,'bold');
text(461.65,405.1,'TabularPredictor',13.8,'bold','#080808',115);
line(463.8,424.7,463.8,447.2,'#2c2c2c',.8);
rect(360.8,447.2,198.5,74.3,'url(#redSearch)','#ff7373',4.5,.8);
text(460.05,471.1,'Automatic model training and ensemble',12.0,'bold','#f00000',186);
text(460.05,491.1,'Model selection, multi-layer stacking,',11.5,'normal','#080808',185);
text(460.05,505.4,'weighted ensemble',11.5);

// Merge and final selection.
line(223.7,529.2,223.7,545.1);
line(465.5,529.2,465.5,545.1);
line(223.7,545.1,465.5,545.1);
down(361.7,545.1,561.5);
grey(167.8,562.2,391.3,65.4);
text(363.45,582.8,'Final Model Determination',14.2,'bold');
text(363.45,600.1,'Select the optimal model for each method',12.0);
text(363.45,614.8,'based on internal validation results',12.0);
down(363.3,627.6,652.6);

// Common untouched-test evaluation.
grey(167.5,653.3,393.2,80.5);
text(364.1,674.0,'Model Evaluation on Independent Test Set',14.2,'bold','#080808',378);
raw(364.1,691.2,'R<tspan baseline-shift="super" font-size="8.2">2</tspan>, MAE, RMSE, MAPE',11.7);
text(364.1,708.1,'Evaluate the predictive performance of different models',12.0,'normal','#080808',378);
text(364.1,722.3,'using the same independent test set',12.0);
down(363.3,733.8,759.6);

grey(167.7,760.4,393.0,70.0);
text(364.2,782.9,'SHAP Interpretability Analysis',14.2,'bold');
text(364.2,801.5,'Feature importance, dependence analysis,',12.0);
text(364.2,816.3,'engineering interpretation',12.0);
add('</g></svg>');

// Deterministic text fitting, using installed Times fonts.
const metricCode=[
 'import sys,json',
 'from PIL import ImageFont',
 'a=json.load(sys.stdin);cache={};out=[]',
 'for q in a:',
 ' f=\"timesbd.ttf\" if q[\"weight\"]==\"bold\" else \"times.ttf\"',
 ' k=(f,round(q[\"size\"]*20))',
 ' if k not in cache: cache[k]=ImageFont.truetype(\"C:/Windows/Fonts/\"+f,k[1])',
 ' out.append(cache[k].getlength(q[\"text\"])/20)',
 'json.dump(out,sys.stdout)'
].join('\n');
const widths=JSON.parse(execFileSync(PY,['-B','-c',metricCode],{input:JSON.stringify(fits),encoding:'utf8'}));
let svg=S.join('\n');
fits.forEach((q,i)=>{const a=Math.min(1,q.max/widths[i]);svg=svg.replace(' data-fit="'+i+'"',a<1?' transform="matrix('+a+' 0 0 1 '+q.x*(1-a)+' 0)"':'');});
const SVG='Figure3_Workflow_recreated_reference_vector.svg';
const PNG='Figure3_Workflow_recreated_reference_600dpi_3780x5670.png';
fs.writeFileSync(path.join(ROOT,SVG),svg);
(async()=>{
 await sharp(Buffer.from(svg)).png({compressionLevel:9}).withMetadata({density:600}).toFile(path.join(ROOT,PNG));
 await sharp(Buffer.from(svg)).resize(1164,1746).png().toFile(path.join(ROOT,'preview_1164x1746.png'));
 const m=await sharp(path.join(ROOT,PNG)).metadata();
 if(m.width!==3780||m.height!==5670||m.density!==600)throw Error('Incorrect export dimensions');
 const sha=p=>crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
 fs.writeFileSync(path.join(ROOT,'reconstruction_manifest.json'),JSON.stringify({
  created_local_date:'2026-12-02',
  source_reference:'C:/Users/Wzq/AppData/Local/Temp/codex-clipboard-bc7dc457-e32d-442c-8e31-1bc9e1231854.png',
  source_pixels:[582,873],output_pixels:[3780,5670],dpi:600,
  method:'New SVG vector reconstruction of supplied workflow, no raster embedding or raster upscaling',
  scope:'Reference-faithful diagram; reference wording retained, not new training evidence',
  scientific_caveat:'The reference says multi-layer stacking; verified AutoGluon main fit used zero additional stack levels. Actual experiments remain as previously audited.',
  no_model_execution:true,manuscript_not_modified:true,renderer_versions:sharp.versions,
  png_sha256:sha(path.join(ROOT,PNG)),svg_sha256:sha(path.join(ROOT,SVG))
 },null,2));
 console.log(JSON.stringify({png:path.join(ROOT,PNG),svg:path.join(ROOT,SVG),width:m.width,height:m.height,density:m.density}));
})().catch(e=>{console.error(e);process.exitCode=1;});
