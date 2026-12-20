/**
 * Deterministic vector reconstruction of the manuscript Figure 10 interface.
 * All example values and labels come from the supplied illustration.
 * This script does not load a predictor, run an application or compute SHAP.
 * The original raster is used for visual reference only; no raster is embedded.
 */
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const sharp = require('sharp');
const ROOT=path.resolve(process.argv[2] || '');
if(!process.argv[2] || (fs.existsSync(ROOT) && fs.readdirSync(ROOT).length)) throw Error('Provide a new empty output directory');
fs.mkdirSync(ROOT,{recursive:true});
const W=1448,H=1086;
const S=[];
const esc=x=>String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
function add(x){S.push(x);}
function rect(x,y,w,h,fill,stroke='none',rx=0,sw=1){add('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="'+rx+'" fill="'+fill+'" stroke="'+stroke+'" stroke-width="'+sw+'"/>');}
function line(x1,y1,x2,y2,color='#cde6ff',sw=1,extra=''){add('<line x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'" stroke="'+color+'" stroke-width="'+sw+'" '+extra+'/>');}
function circle(x,y,r,fill,stroke='none',sw=1){add('<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+fill+'" stroke="'+stroke+'" stroke-width="'+sw+'"/>');}
function text(x,y,str,size=16,color='#0808d7',weight='normal',anchor='start',more=''){
 add('<text x="'+x+'" y="'+y+'" font-size="'+size+'" fill="'+color+'" font-weight="'+weight+'" text-anchor="'+anchor+'" '+more+'>'+esc(str)+'</text>');
}
function rawtext(x,y,body,size=16,color='#0808d7',more=''){add('<text x="'+x+'" y="'+y+'" font-size="'+size+'" fill="'+color+'" '+more+'>'+body+'</text>');}
function math(x,y,base,sub='',unit='',size=18,anchor='start',color='#0202b9'){
 rawtext(x,y,'<tspan font-family="Times New Roman" font-style="italic">'+base+'</tspan>'+(sub?'<tspan font-family="Times New Roman" font-style="italic" baseline-shift="sub" font-size="'+(.72*size)+'">'+sub+'</tspan>':'')+(unit?' <tspan font-family="Arial" font-style="normal">'+esc(unit)+'</tspan>':''),size,color,'text-anchor="'+anchor+'"');
}
function panel(x,y,w,h,title,opts={}){
 rect(x,y,w,h,'url(#panel)',opts.orange?'#ff7a19':'#cbe7ff',5,1);
 rect(x+1,y+1,w-2,36,opts.orange?'url(#warmHeader)':'url(#header)', 'none',4);
 line(x,y+37,x+w,y+37,opts.orange?'#ffe2cc':'#d4eaff');
 if(title)text(x+27,y+26,title,20,'#0000e8','bold');
}
function input(x,y,w,value,h=36,size=18){rect(x,y,w,h,'url(#field)','#bdd6ff',3,1);text(x+13,y+25,value,size,'#0000c8');}
function play(x,y,c='#fff',s=18){add('<path d="M '+x+' '+y+' l '+s+' '+s*.56+' l -'+s+' '+s*.56+' Z" fill="'+c+'"/>');}
function iconBars(x,y,size=25,color='#063bd0'){
 rect(x,y+size*.45,size*.22,size*.55,color);rect(x+size*.32,y,size*.22,size,color);rect(x+size*.64,y+size*.28,size*.22,size*.72,color);
}
function iconDoc(x,y,color='#0734ca',filled=true){
 rect(x,y,22,25,filled?color:'none',color,2,filled?0:2);
 if(filled){line(x+5,y+7,x+17,y+7,'white',2);line(x+5,y+12,x+17,y+12,'white',2);line(x+5,y+17,x+13,y+17,'white',2);}
 else{line(x+5,y+9,x+16,y+9,color,1.6);line(x+5,y+14,x+17,y+14,color,1.6);line(x+5,y+19,x+14,y+19,color,1.6);}
}
function iconFolder(x,y,c='#0000ec'){add('<path d="M '+x+' '+(y+5)+' h 7 l 3 -4 h 10 v 18 h -22 v -14 Z" fill="none" stroke="'+c+'" stroke-width="2.2" stroke-linejoin="round"/>');}
function iconDownload(x,y,c='#0000ed',s=22){
 line(x+s/2,y,x+s/2,y+s*.68,c,3);add('<path d="M '+(x+s*.23)+' '+(y+s*.43)+' l '+s*.27+' '+s*.28+' l '+s*.27+' -'+s*.28+'" fill="none" stroke="'+c+'" stroke-width="3"/>');
 add('<path d="M '+x+' '+(y+s*.68)+' v '+s*.25+' h '+s+' v -'+s*.25+'" fill="none" stroke="'+c+'" stroke-width="2"/>');
}
function iconCheck(x,y,color,r=13){circle(x,y,r,color);add('<path d="M '+(x-r*.53)+' '+y+' l '+r*.34+' '+r*.34+' l '+r*.68+' -'+r*.76+'" fill="none" stroke="white" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>');}
function iconWarning(x,y){add('<path d="M '+x+' '+(y-12)+' Q '+(x+2)+' '+(y-15)+' '+(x+4)+' '+(y-11)+' l 9 18 Q '+(x+13)+' '+(y+11)+' '+(x+9)+' '+(y+11)+' h -20 Q '+(x-15)+' '+(y+11)+' '+(x-12)+' '+(y+6)+' Z" fill="#ff7a00"/>');line(x,y-5,x,y+2,'white',2.4);circle(x,y+7,1.35,'white');}
function button(x,y,w,label,kind='outline',icon=''){
 const blue=kind==='primary';rect(x,y,w,41,blue?'url(#button)':'url(#buttonLight)',blue?'#0098ff':'#a1b5ff',5,1.1);
 const color=blue?'white':'#0303ee';let tx=x+w/2;
 if(icon==='play'){play(tx-label.length*4.1-33,y+11,color,15);tx+=11;}
 if(icon==='folder'){iconFolder(x+48,y+10,color);tx+=15;}
 if(icon==='download'){iconDownload(x+55,y+9,color,22);tx+=15;}
 if(icon==='reset'){add('<path d="M '+(x+37)+' '+(y+17)+' a 10 10 0 0 1 17 -3 M '+(x+54)+' '+(y+11)+' v 6 h -6 M '+(x+56)+' '+(y+26)+' a 10 10 0 0 1 -17 3 M '+(x+39)+' '+(y+32)+' v -6 h 6" fill="none" stroke="'+color+'" stroke-width="2.5"/>');tx+=12;}
 if(icon==='doc'){iconDoc(x+41,y+9,color,false);tx+=12;}
 if(icon==='people'){
   for(const [xx,yy,rr] of [[x+27,y+17,4],[x+20,y+20,3.2],[x+35,y+20,3.2]])circle(xx,yy,rr,color);
   add('<path d="M '+(x+20)+' '+(y+31)+' q 0 -12 8 -12 q 8 0 8 12 Z M '+(x+10)+' '+(y+31)+' q 0 -8 7 -8 q 5 0 5 8 Z M '+(x+34)+' '+(y+31)+' q 0 -8 6 -8 q 6 0 6 8 Z" fill="'+color+'"/>');tx+=12;
 }
 text(tx,y+27,label,16,color,'normal','middle');
}

add('<svg xmlns="http://www.w3.org/2000/svg" width="4800" height="3600" viewBox="0 0 1448 1086"><defs>');
add('<linearGradient id="canvas" x2="0" y2="1"><stop stop-color="#ffffff"/><stop offset=".52" stop-color="#f5fbff"/><stop offset="1" stop-color="#f7fcff"/></linearGradient>');
add('<linearGradient id="panel" x2="0" y2="1"><stop stop-color="#f4fbff"/><stop offset=".40" stop-color="#ffffff"/><stop offset="1" stop-color="#fcfeff"/></linearGradient>');
add('<linearGradient id="header" x2="0" y2="1"><stop stop-color="#f3fbff"/><stop offset="1" stop-color="#eff9ff"/></linearGradient>');
add('<linearGradient id="warmHeader" x2="0" y2="1"><stop stop-color="#fffdf8"/><stop offset="1" stop-color="#fff8f2"/></linearGradient>');
add('<linearGradient id="field" x2="0" y2="1"><stop stop-color="#fff"/><stop offset="1" stop-color="#fcfdff"/></linearGradient>');
add('<linearGradient id="button" x2="0" y2="1"><stop stop-color="#079dff"/><stop offset=".45" stop-color="#008bff"/><stop offset="1" stop-color="#0067ed"/></linearGradient>');
add('<linearGradient id="buttonLight" x2="0" y2="1"><stop stop-color="#fff"/><stop offset="1" stop-color="#edf9ff"/></linearGradient>');
add('<linearGradient id="cloud" x2="0" y2="1"><stop stop-color="#a9c8ed"/><stop offset="1" stop-color="#779aca"/></linearGradient>');
add('<linearGradient id="pill" x2="0" y2="1"><stop stop-color="#e0f9dd"/><stop offset="1" stop-color="#bcebb6"/></linearGradient>');
add('<linearGradient id="predict" x2="0" y2="1"><stop stop-color="#f2fbff"/><stop offset="1" stop-color="#e7f6ff"/></linearGradient>');
add('</defs><g font-family="Arial, sans-serif" stroke-linecap="round" stroke-linejoin="round">');
rect(.6,.6,W-1.2,H-1.2,'url(#canvas)','#9bb9e5',4,1.2);
line(0,79,W,79,'#d4e8ff');
text(32,39,'Corroded RC Beam Shear Capacity Prediction System',30.5,'#000063','bold');
text(33,67,'AutoGluon WeightedEnsemble_L2',22,'#6c78c5','normal','start','textLength="342" lengthAdjust="spacingAndGlyphs"');
line(1308,26,1323,26,'#6b80cc',2);rect(1359,19,13,13,'none','#6b80cc',0,2);
line(1411,20,1423,32,'#6b80cc',2);line(1423,20,1411,32,'#6b80cc',2);

panel(18,92,566,146,'Project Information');
text(36,164,'Project Name',15,'#3448bc');input(143,142,180,'Coastal Bridge A',35,16);
text(343,164,'Inspection Date',15,'#3448bc');input(450,142,121,'2026-09-01',35,16);
rect(550,152,14,15,'none','#5e78ca',1,1.2);line(550,157,564,157,'#5e78ca',1.1);line(554,150,554,154,'#5e78ca',1.5);line(560,150,560,154,'#5e78ca',1.5);
for(const x of [554,558,561])for(const y of [160,164])rect(x,y,1.5,1.5,'#5e78ca');
text(36,209,'Member ID',16);input(143,187,180,'B3-2',35,16);
text(343,209,'Engineer',16);input(450,187,121,'Z. Wang',35,16);

panel(18,250,566,128,'Geometry Parameters');
text(565,276,'Unit: mm (except a / d)',15,'#5866bf','normal','end');
math(35,314,'b','','(mm)');math(180,314,'h','','(mm)');math(321,314,'d','','(mm)');text(468,314,'a / d',18);
input(35,326,126,'300');input(181,326,121,'500');input(322,326,121,'460');input(467,326,104,'3.0');
panel(18,389,566,128,'Material Properties');text(568,416,'Unit: MPa',15,'#5866bf','normal','end');
math(35,454,'f′','c','(MPa)');math(229,454,'f','y','(MPa)');math(409,454,'f','yv','(MPa)');
input(35,467,172,'32.5');input(229,467,157,'400');input(410,467,160,'300');
panel(18,530,566,128,'Reinforcement Parameters');
math(35,594,'ρ','l','(%)');math(229,594,'ρ','v','(%)');math(409,594,'s','','(mm)');
input(35,606,172,'1.20');input(229,606,157,'0.25');input(410,606,160,'150');
panel(18,672,566,128,'Corrosion Parameters',{orange:true});text(567,699,'Unit: %',15,'#5866bf','normal','end');
math(35,738,'η','l','(%)');math(322,738,'η','w','(%)');
input(35,750,266,'15');input(322,750,248,'20');
panel(18,817,566,199,'');iconCheck(49,837,'#0647d5',14);
text(81,844,'Input Validity Check',20,'#0000e8','bold');
iconCheck(49,878,'#008600',12);text(81,884,'All 12 required parameters entered.',16);
iconWarning(49,911);rawtext(81,917,'<tspan font-family="Times New Roman" font-style="italic">b</tspan> = 300 mm exceeds database maximum (254 mm).',16);
iconWarning(49,945);rawtext(81,951,'<tspan font-family="Times New Roman" font-style="italic">ρ</tspan><tspan baseline-shift="sub" font-size="12">l</tspan> = 1.20% is below database minimum (1.22%).',16);
circle(49,980,12,'#788ba8');text(49,988,'i',23,'white','bold','middle','font-family="Times New Roman"');text(81,985,'Review predictions for out-of-range inputs.',16);

panel(596,92,430,211,'');iconBars(613,99,24);
rawtext(650,118,'<tspan font-weight="bold">Current Case Prediction</tspan> <tspan>(Single Input)</tspan>',19,'#0000e8','textLength="313" lengthAdjust="spacingAndGlyphs"');
rect(610,139,405,154,'url(#predict)','#a5d2ff',4);
text(813,164,'Predicted Shear Capacity',18,'#0000e8','bold','middle');
rawtext(690,202,'<tspan font-family="Times New Roman" font-style="italic" font-size="41">V</tspan><tspan x="714" y="209" font-family="Times New Roman" font-weight="bold" font-size="24">pred</tspan>',35,'#0808b4');
text(769,205,'=',34,'#0808b4','bold');text(804,205,'126.35 kN',32,'#0808b4','bold');
text(813,235,'Example prediction',18,'#6a6cbb','normal','middle');button(643,247,342,'Predict Single Case','primary','play');
panel(1036,92,394,211,'');
add('<g transform="translate(1065 112)"><g fill="#0635c4">');
for(let a=0;a<8;a++)rect(-3,-14,6,7,'#0635c4','none',1);
add('</g></g>');
for(let a=0;a<8;a++)add('<rect x="1062" y="98" width="6" height="28" rx="1" fill="#0635c4" transform="rotate('+a*45+' 1065 112)"/>');
circle(1065,112,10,'#0635c4');circle(1065,112,5.5,'#f4fbff');
text(1097,118,'Model Information',20,'#0000e8','bold');
for(const [y,l,v] of [[164,'Model','AutoGluon WeightedEnsemble_L2'],[196,'Database','158 experimental samples'],[228,'Input Features','12 physical variables'],[260,'Target','Shear capacity V (kN)']]){
 text(1057,y,l,16);text(1176,y,v,16,'#0303cb','normal','start',l==='Model'?'textLength="244" lengthAdjust="spacingAndGlyphs"':'');
}

panel(596,315,834,297,'');iconDoc(613,321);text(658,341,'Batch Prediction Workspace',20,'#0000e8','bold');
text(615,376,'Import Excel / CSV File',18,'#0000e8','bold');
rect(615,389,470,115,'url(#predict)','#79b2ff',1,1);add('<rect x="615" y="389" width="470" height="115" fill="none" stroke="#79b2ff" stroke-width="1" stroke-dasharray="5 3"/>');
circle(845,426,18,'url(#cloud)');circle(831,434,13,'url(#cloud)');circle(863,434,13,'url(#cloud)');rect(828,427,37,19,'url(#cloud)','none',9);
add('<path d="M 846 420 l -11 12 h 7 v 15 h 9 v -15 h 7 Z" fill="white"/>');
text(850,468,'Drag and drop file here',16,'#0303cc','normal','middle');text(850,488,'or click to browse',16,'#0303cc','normal','middle');
text(615,526,'Supported format: .xlsx, .csv   |   Maximum file size: 50 MB',14,'#6471bd');
rect(1106,358,312,172,'url(#header)','#dcedff',4,1);
text(1120,380,'Batch Prediction Steps',16,'#0000e8','bold');
const step=['Prepare input file (use template format).','Import file with multiple cases.','Run batch prediction.','Export results to CSV/Excel.'];
step.forEach((s,i)=>{circle(1134,409+i*32,12.5,'#80b0fa');text(1134,416+i*32,i+1,18,'white','normal','middle');text(1161,415+i*32,s,i===0?14:15,'#0000df');});
iconDownload(616,536,'#0093ff',16);text(644,550,'Download Input Template (Excel)',15,'#0035ff');line(644,553,863,553,'#0035ff',.7);
circle(1063,545,9,'#0090ff');text(1063,551,'?',14,'white','bold','middle');text(1083,550,'View Input Format Guide',15,'#0035ff');line(1083,553,1253,553,'#0035ff',.7);
button(611,563,216,'Import File','outline','folder');button(842,563,315,'Run Batch Prediction','primary','play');button(1170,563,248,'Export Results','outline','download');

panel(596,622,834,211,'');iconDoc(613,628);text(658,648,'Batch Prediction Results',20,'#0000e8','bold');
text(1413,648,'Total Cases: 5   |   Completed: 5',15,'#6570bd','normal','end');
const cols=[608,664,789,902,1001,1097,1241,1420];rect(608,659,812,166,'#ffffff','#c7ddff',0,1);rect(608,659,812,27,'url(#header)');
for(const x of cols)line(x,659,x,825,'#d1e3ff',1);
for(let i=0;i<=6;i++)line(608,i===0?659:686+(i-1)*27.8,1420,i===0?659:686+(i-1)*27.8,'#d1e3ff',1);
const centres=cols.slice(0,-1).map((x,i)=>(x+cols[i+1])/2);
['No.','Member ID','b (mm)','h (mm)','a / d','','Status'].forEach((s,i)=>text(centres[i],679,s,15,'#0303dc','normal','middle'));
rawtext(centres[5],679,'V<tspan baseline-shift="sub" font-size="10">pred</tspan> (kN)',15,'#0303dc','text-anchor="middle"');
const rows=[['1','B3-1','300','500','3.0','118.42'],['2','B3-2','300','500','3.0','126.35'],['3','B3-3','250','450','2.5','98.76'],['4','B3-4','300','500','3.5','141.20'],['5','B3-5','350','550','3.0','155.37']];
rows.forEach((r,i)=>{const y=706+i*27.8;r.forEach((s,j)=>text(centres[j],y,s,15,'#1111bc','normal','middle'));rect(1270,y-17,120,23,'url(#pill)','none',4);text(1330,y,'Completed',14,'#0b6909','normal','middle');});

panel(596,842,430,174,'');iconBars(613,847,23);
rawtext(653,866,'<tspan font-weight="bold">Global SHAP Importance</tspan> <tspan>(Top 5)</tspan>',19,'#0000e8','textLength="252" lengthAdjust="spacingAndGlyphs"');
const x0=670,xEnd=977,yBase=975;
for(let i=0;i<=5;i++){const x=x0+i*(xEnd-x0)/5;line(x,880,x,yBase,'#e7eaf1',.8);line(x,yBase,x,yBase+6,'#6377c6',1);text(x,994,i*5,12,'#1616aa','normal','middle');}
line(x0,879,x0,yBase,'#6277c3',1);line(x0,yBase,xEnd,yBase,'#6277c3',1);
const vals=[19.25,13.77,9.49,8.85,8.23], labs=[['b',''],['a / d',''],['h',''],['s',''],['η','w']];
vals.forEach((v,i)=>{const y=882+i*18.5;math(650,y+12,labs[i][0],labs[i][1],'',14,'end');rect(x0,y,v/25*(xEnd-x0),13,'url(#button)');text(x0+v/25*(xEnd-x0)+9,y+11,v.toFixed(2),12,'#0707b8');});
text(824,1010,'Mean absolute SHAP value (kN)',12,'#0707b8','normal','middle');
panel(1036,842,394,174,'');
add('<path d="M 1062 866 v -5 c -10 -7 -6 -16 3 -16 c 9 0 13 9 3 16 v 5 Z M 1062 870 h 6" fill="none" stroke="#0808f3" stroke-width="2.4"/>');
text(1097,867,'Engineering Recommendation',19,'#0000e8','bold','start','textLength="276" lengthAdjust="spacingAndGlyphs"');
rect(1048,886,370,112,'url(#header)','#dcedff',3,1);
text(1066,914,'For preliminary assessment of corroded RC beams.',15,'#0303c8','normal','start','textLength="333" lengthAdjust="spacingAndGlyphs"');
text(1066,940,'Interpret results with inspection data, applicable',15,'#0303c8');
text(1066,965,'design provisions, and engineering judgment.',15,'#0303c8');

line(0,1027,W,1027,'#cfe7ff',1);
button(195,1032,307,'Predict Single Case','primary','play');button(514,1032,201,'Reset Inputs','outline','reset');
button(727,1032,249,'Export Results','outline','doc');button(990,1032,262,'View Example Dataset','outline','people');
add('</g></svg>');
const svg=S.join('\n');
const svgFile=path.join(ROOT,'Figure10_Interface_recreated_vector.svg');
const pngFile=path.join(ROOT,'Figure10_Interface_recreated_600dpi_4800x3600.png');
fs.writeFileSync(svgFile,svg);
(async()=>{
 await sharp(Buffer.from(svg)).png({compressionLevel:9}).withMetadata({density:600}).toFile(pngFile);
 // QA preview is rendered anew from vectors, not an upscaled source image.
 await sharp(Buffer.from(svg)).resize(1448,1086).png().toFile(path.join(ROOT,'preview_1448x1086.png'));
 const m=await sharp(pngFile).metadata();
 if(m.width!==4800||m.height!==3600||m.density!==600)throw new Error('Unexpected output dimensions');
 const hash=p=>crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
 fs.writeFileSync(path.join(ROOT,'reconstruction_manifest.json'),JSON.stringify({
  created_local_date:'2026-12-02',source_reference:'Manuscript reference illustration',
  method:'New deterministic vector reconstruction of the supplied interface illustration; source raster not embedded',renderer_versions:sharp.versions,
  scope:'Visual illustration with unchanged example values; not an executed application screenshot, model prediction or SHAP computation',
  output_pixels:[4800,3600],density_dpi:600,effective_dpi_at_16cm:4800/(16/2.54),
  original_raster_preserved:true,manuscript_not_modified:true,svg_sha256:hash(svgFile),png_sha256:hash(pngFile),
  text_data:{prediction_kN:126.35,batch_predictions_kN:[118.42,126.35,98.76,141.20,155.37],SHAP_top5:[19.25,13.77,9.49,8.85,8.23]}
 },null,2));
 console.log(JSON.stringify({png:pngFile,svg:svgFile,width:m.width,height:m.height,density:m.density}));
})().catch(e=>{console.error(e);process.exitCode=1;});
