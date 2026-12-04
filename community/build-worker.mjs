import {readFileSync,writeFileSync,readdirSync,mkdirSync,copyFileSync} from 'node:fs';
import {join} from 'node:path';
import {compounds} from '../web/js/community-contract.js';
const assets={};
const include=/\.(html|js|css|wasm|txt|json|svg)$/;
function visit(dir){
  for(const f of readdirSync(dir,{withFileTypes:true})){
    const p=join(dir,f.name);
    if(f.isDirectory())visit(p);
    else if(f.isFile()&&include.test(f.name))assets['/'+p.slice(4)]=readFileSync(p).toString('base64');
  }
}
visit('web');
if(!assets['/pkg/cellgemma_wasm_bg.wasm'])throw Error('Committed browser Wasm asset missing');
const genes=JSON.parse(readFileSync('community/public-tahoe-gene-symbols.json','utf8'));
const worker=readFileSync('community/worker.mjs','utf8');
mkdirSync('dist/server',{recursive:true});mkdirSync('dist/.openai',{recursive:true});
copyFileSync('.openai/hosting.json','dist/.openai/hosting.json');
writeFileSync('dist/server/index.js',worker+'\nexport default handler('+JSON.stringify({assets,compounds,genes})+');\n');
mkdirSync('dist/drizzle',{recursive:true});
copyFileSync('community/migrations/0000_journal.sql','dist/drizzle/0000_journal.sql');
