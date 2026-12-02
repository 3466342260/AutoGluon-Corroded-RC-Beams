/** Render included vector sources to a new output directory. No model execution. */
const fs=require('node:fs'),path=require('node:path');
const sharp=require('sharp');
const args=process.argv.slice(2);
if(args.length!==1){console.error('Usage: node render_svg.cjs <new-empty-output-directory>');process.exit(2);}
const out=path.resolve(args[0]);
if(fs.existsSync(out)&&fs.readdirSync(out).length){throw Error('Output directory must be empty');}
fs.mkdirSync(out,{recursive:true});
const files=[
 ['Figure2/Figure2_Framework_recreated_reference_vector.svg','Figure2_Framework_recreated_reference_600dpi_5490x2814.png',5490,2814],
 ['Figure3/Figure3_Workflow_recreated_reference_vector.svg','Figure3_Workflow_recreated_reference_600dpi_3780x5670.png',3780,5670],
 ['Figure10/Figure10_Interface_recreated_vector.svg','Figure10_Interface_recreated_600dpi_4800x3600.png',4800,3600]
];
(async()=>{for(const [src,name,w,h] of files){
 await sharp(fs.readFileSync(path.join(__dirname,src))).png({compressionLevel:9}).withMetadata({density:600}).toFile(path.join(out,name));
 const m=await sharp(path.join(out,name)).metadata();
 if(m.width!==w||m.height!==h||m.density!==600)throw Error('Unexpected image dimensions: '+name);
 console.log(name+' '+w+'x'+h+' 600 dpi');
}})().catch(e=>{console.error(e);process.exitCode=1;});
