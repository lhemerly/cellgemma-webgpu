import {createServer} from 'node:http';
import {DatabaseSync} from 'node:sqlite';
import {createHmac, createHash, randomBytes, timingSafeEqual} from 'node:crypto';
import {createReadStream, readFileSync, statSync, realpathSync} from 'node:fs';
import {resolve, extname, sep} from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {compounds, referenceId, precisions} from '../web/js/community-contract.js';

const root=fileURLToPath(new URL('../web/',import.meta.url));
const MIMES={'.js':'text/javascript; charset=utf-8','.html':'text/html; charset=utf-8','.css':'text/css; charset=utf-8',
  '.wasm':'application/wasm','.svg':'image/svg+xml','.json':'application/json','.png':'image/png',
  '.webp':'image/webp','.txt':'text/plain; charset=utf-8','.woff2':'font/woff2'};
class HttpError extends Error { constructor(code,message){super(message);this.code=code;} }
function need(value,code,message){if(!value)throw new HttpError(code,message);}
const idRx=/^[a-f0-9]{64}$/;
const expected=['compound','concentrationUm','down','precision','reference','up','version'].join(',');
const day=86400000;

export function communityServer({dbFile, secret, origin, genes, now=Date.now}){
  need(typeof secret==='string'&&secret.length>=43,500,'Configure a strong session secret');
  need(genes instanceof Set&&genes.size>0,500,'Configure the public gene vocabulary');
  const db=new DatabaseSync(dbFile);
  db.exec(`
    PRAGMA foreign_keys=ON;
    PRAGMA journal_mode=WAL;
    PRAGMA busy_timeout=5000;
    CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, owner TEXT NOT NULL, created INTEGER NOT NULL, card TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS votes(run TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
      voter TEXT NOT NULL, created INTEGER NOT NULL, PRIMARY KEY(run,voter));
    CREATE INDEX IF NOT EXISTS vote_time ON votes(created,run);
    CREATE INDEX IF NOT EXISTS owner_time ON runs(owner,created);
    CREATE TABLE IF NOT EXISTS limits(k TEXT NOT NULL, bucket INTEGER NOT NULL, n INTEGER NOT NULL, PRIMARY KEY(k,bucket));
    CREATE INDEX IF NOT EXISTS limit_time ON limits(bucket);
  `);
  const q=s=>db.prepare(s);
  const hmac=v=>createHmac('sha256',secret).update(v).digest('base64url');
  const cookieName='cg_community';
  const secure=origin?.startsWith('https://');
  const validSid=req=>{
    const value=(req.headers.cookie||'').split(';').map(x=>x.trim()).find(x=>x.startsWith(cookieName+'='))?.slice(cookieName.length+1);
    const [key,sig,extra]=(value||'').split('.');
    if(extra||!/^[-_0-9A-Za-z]{32}$/.test(key||'')||!/^[-_0-9A-Za-z]{43}$/.test(sig||''))return null;
    const expectedSig=hmac('session:'+key);
    return timingSafeEqual(Buffer.from(expectedSig),Buffer.from(sig)) ? hmac('owner:'+key) : null;
  };
  function reply(res,code,data,extra={}){
    if(res.destroyed)return;
    res.writeHead(code,{'Content-Type':'application/json; charset=utf-8','Cache-Control':'no-store',
      'X-Content-Type-Options':'nosniff',...extra}); res.end(JSON.stringify(data));
  }
  function rate(key,bucket,cap){
    q('DELETE FROM limits WHERE bucket<?').run(bucket-2);
    const {n}=q('INSERT INTO limits VALUES (?,?,1) ON CONFLICT(k,bucket) DO UPDATE SET n=n+1 RETURNING n').get(key,bucket);
    need(n<=cap,429,'Daily limit reached. Try again tomorrow.');
  }
  async function json(req){
    need(/^application\/json(?:;|$)/i.test(req.headers['content-type']||''),415,'JSON required');
    const parts=[];let bytes=0, tooLarge=false;
    for await(const chunk of req){bytes+=chunk.length;if(bytes>8192){tooLarge=true;continue;}parts.push(chunk);}
    need(!tooLarge,413,'Card must be less than 8 KiB');
    try{return JSON.parse(Buffer.concat(parts).toString('utf8'));}catch{throw new HttpError(400,'Invalid JSON');}
  }
  function normalize(v){
    need(v&&!Array.isArray(v)&&Object.keys(v).sort().join(',')===expected&&v.version===1,400,'Unsupported public card');
    need(Object.hasOwn(compounds,v.compound)&&v.reference===referenceId&&precisions.includes(v.precision),
      400,'Use an approved public reference and compound');
    need(typeof v.concentrationUm==='number'&&Number.isFinite(v.concentrationUm)&&v.concentrationUm>=0.001&&v.concentrationUm<=10,
      400,'Invalid in-vitro concentration');
    const check=g=>Array.isArray(g)&&g.length<=120&&new Set(g).size===g.length&&g.every(x=>typeof x==='string'&&genes.has(x));
    need(check(v.up)&&check(v.down)&&v.up.length+v.down.length>0&&!v.up.some(g=>v.down.includes(g)),400,'Invalid gene signature');
    return {version:1,compound:v.compound,reference:v.reference,concentrationUm:v.concentrationUm,
      precision:v.precision,up:v.up,down:v.down};
  }
  const rowPublic=(row)=>({id:row.id,created:new Date(row.created).toISOString(),votes:row.n,recentVotes:row.recent,
    voted:Boolean(row.voted),mine:Boolean(row.mine),...JSON.parse(row.card)});
  function feed(sort,viewer){
    const order={top:'n DESC, r.created DESC',trending:'recent DESC, n DESC, r.created DESC',new:'r.created DESC, r.id ASC'}[sort];
    return q(`SELECT r.id,r.card,r.created,COUNT(v.voter) n,
      COUNT(CASE WHEN v.created>=? THEN 1 END) recent,
      COALESCE(MAX(v.voter=?),0) voted,(r.owner=?) mine FROM runs r LEFT JOIN votes v ON r.id=v.run
      GROUP BY r.id ORDER BY ${order} LIMIT 36`).all(now()-7*day,viewer||'',viewer||'').map(rowPublic);
  }
  async function api(req,res,url){
    if(req.method==='GET'&&url.pathname==='/api/community'){
      const sort=url.searchParams.get('sort')??'trending';
      need(['top','trending','new'].includes(sort),400,'Unknown feed view');
      return reply(res,200,{items:feed(sort,validSid(req))});
    }
    need(['POST','PUT','DELETE'].includes(req.method),405,'Method not supported');
    const expectedOrigin=origin||'http://'+req.headers.host;
    need(req.headers.origin===expectedOrigin,403,'Open this action from the community site');
    let viewer=validSid(req); const bucket=Math.floor(now()/day);
    if(req.method==='POST'&&url.pathname==='/api/community/session'){
      if(viewer)return reply(res,200,{ready:true});
      rate(hmac('session-rate:'+req.socket.remoteAddress),bucket,24);
      const key=randomBytes(24).toString('base64url');
      return reply(res,201,{ready:true},{'Set-Cookie':cookieName+'='+key+'.'+hmac('session:'+key)+
        '; Path=/; HttpOnly; SameSite=Strict; Max-Age=31536000'+(secure?'; Secure':'')});
    }
    need(viewer,401,'Open a community session first');
    if(req.method==='POST'&&url.pathname==='/api/community/runs'){
      const card=normalize(await json(req)); rate('publish:'+viewer,bucket,8);
      const hash=createHash('sha256').update(JSON.stringify(card)).digest('hex');
      const existing=q('SELECT id FROM runs WHERE id=?').get(hash);
      if(existing)return reply(res,200,{id:hash,duplicate:true});
      q('INSERT INTO runs VALUES (?,?,?,?)').run(hash,viewer,now(),JSON.stringify(card));
      return reply(res,201,{id:hash,duplicate:false});
    }
    const match=/^\/api\/community\/runs\/([a-f0-9]{64})(\/vote)?$/.exec(url.pathname);
    need(match&&idRx.test(match[1]),404,'Unknown action');
    const id=match[1], run=q('SELECT owner FROM runs WHERE id=?').get(id);
    need(run,404,'Run not found');
    if(match[2]&&['PUT','DELETE'].includes(req.method)){
      need(run.owner!==viewer,403,'You can vote on other people’s results');
      rate('vote:'+viewer,bucket,90);
      if(req.method==='PUT')q('INSERT INTO votes VALUES (?,?,?) ON CONFLICT(run,voter) DO NOTHING').run(id,viewer,now());
      else q('DELETE FROM votes WHERE run=? AND voter=?').run(id,viewer);
      return reply(res,200,{votes:q('SELECT COUNT(*) n FROM votes WHERE run=?').get(id).n,voted:req.method==='PUT'});
    }
    if(!match[2]&&req.method==='DELETE'){
      need(run.owner===viewer,403,'Only the contributor can remove this card');
      q('DELETE FROM runs WHERE id=?').run(id);
      return reply(res,200,{removed:true});
    }
    throw new HttpError(405,'Method not supported');
  }
  const canonicalRoot=realpathSync(root);
  const server=createServer({requestTimeout:8000,headersTimeout:5000},async(req,res)=>{
    try{
      const url=new URL(req.url,'http://localhost');
      if(url.pathname.startsWith('/api/community'))return await api(req,res,url);
      need(['GET','HEAD'].includes(req.method),405,'Method not supported');
      const rel=url.pathname==='/'?'/community.html':url.pathname==='/lab'?'/index.html':decodeURIComponent(url.pathname);
      const candidate=resolve(canonicalRoot,'.'+rel);
      need(candidate.startsWith(canonicalRoot+sep)&&MIMES[extname(candidate)],404,'Page not found');
      let file,stat;
      try{file=realpathSync(candidate);stat=statSync(file);}catch{throw new HttpError(404,'Page not found');}
      need(file.startsWith(canonicalRoot+sep)&&stat.isFile(),404,'Page not found');
      res.writeHead(200,{'Content-Type':MIMES[extname(file)],'Content-Length':stat.size,
        'X-Content-Type-Options':'nosniff','Referrer-Policy':'same-origin','Cache-Control':'no-cache'});
      if(req.method==='HEAD')return res.end();
      createReadStream(file).on('error',()=>res.destroy()).pipe(res);
    }catch(err){
      if(!res.headersSent)reply(res,err instanceof HttpError?err.code:500,{error:err instanceof HttpError?err.message:'Community is temporarily unavailable'});
      else res.destroy();
    }
  });
  server.on('close',()=>db.close());
  return server;
}
if(process.argv[1]&&import.meta.url===pathToFileURL(resolve(process.argv[1])).href){
  const {COMMUNITY_DB,COMMUNITY_SECRET,COMMUNITY_ORIGIN,COMMUNITY_PORT='4178',COMMUNITY_GENES}=process.env;
  if(!COMMUNITY_DB||!COMMUNITY_GENES)throw Error('Set COMMUNITY_DB and COMMUNITY_GENES');
  const sample=JSON.parse(readFileSync(COMMUNITY_GENES,'utf8'));
  const genes=new Set((Array.isArray(sample)?sample:sample.tahoe.genes).map(x=>x.toUpperCase()));
  communityServer({dbFile:COMMUNITY_DB,secret:COMMUNITY_SECRET,origin:COMMUNITY_ORIGIN,genes})
    .listen(Number(COMMUNITY_PORT),'127.0.0.1',()=>console.log('CellGemma community listening on '+COMMUNITY_PORT));
}
