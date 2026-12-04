const day=86400000;
const mime={'html':'text/html; charset=utf-8','js':'text/javascript; charset=utf-8','css':'text/css; charset=utf-8',
  'wasm':'application/wasm','txt':'text/plain; charset=utf-8','json':'application/json','svg':'image/svg+xml'};
const fields='compound,concentrationUm,down,precision,reference,up,version';
class ApiError extends Error{constructor(status,message){super(message);this.status=status;}}
const need=(condition,status,message)=>{if(!condition)throw new ApiError(status,message);};
const json=(data,status=200)=>Response.json(data,{status,headers:{'Cache-Control':'no-store','X-Content-Type-Options':'nosniff'}});
const sha=async text=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(text))),
  b=>b.toString(16).padStart(2,'0')).join('');
const orders={top:'n DESC, r.created DESC',trending:'recent DESC, n DESC, r.created DESC',new:'r.created DESC,r.id ASC'};
async function body(req){
  need(/^application\/json(?:;|$)/i.test(req.headers.get('Content-Type')||''),415,'JSON required');
  const reader=req.body?.getReader(), chunks=[];let bytes=0;
  if(reader){for(;;){const {value,done}=await reader.read();if(done)break;bytes+=value.byteLength;
    if(bytes>8192){await reader.cancel();throw new ApiError(413,'Card must be under 8 KiB');}
    chunks.push(value);}}
  const merged=new Uint8Array(bytes);let offset=0;for(const c of chunks){merged.set(c,offset);offset+=c.length;}
  try{return JSON.parse(new TextDecoder().decode(merged));}catch{throw new ApiError(400,'Invalid JSON');}
}
export function handler({assets,compounds,genes,now=Date.now}){
  const vocabulary=new Set(genes);
  function normalize(v){
    need(v&&!Array.isArray(v)&&Object.keys(v).sort().join(',')===fields&&v.version===1,400,'Unsupported public card');
    need(Object.hasOwn(compounds,v.compound)&&v.reference==='tahoe-a549-reference-v1'&&v.precision==='q4',
      400,'Use a supported public reference and compound');
    need(typeof v.concentrationUm==='number'&&Number.isFinite(v.concentrationUm)&&v.concentrationUm>=0.001&&v.concentrationUm<=10,400,'Invalid in-vitro concentration');
    const check=g=>Array.isArray(g)&&g.length<=120&&new Set(g).size===g.length&&g.every(x=>typeof x==='string'&&vocabulary.has(x));
    need(check(v.up)&&check(v.down)&&v.up.length+v.down.length>0&&!v.up.some(g=>v.down.includes(g)),400,'Invalid gene signature');
    return {version:1,compound:v.compound,reference:v.reference,concentrationUm:v.concentrationUm,precision:'q4',up:v.up,down:v.down};
  }
  return {async fetch(req,env){
    try{
      const url=new URL(req.url),p=url.pathname;
      if(!p.startsWith('/api/community')){
        need(['GET','HEAD'].includes(req.method),405,'Not supported');
        const key=p==='/'?'/community.html':p==='/lab'?'/index.html':p;
        need(Object.hasOwn(assets,key),404,'Page not found');
        const ext=key.split('.').at(-1), a=assets[key], type=mime[ext]||'application/octet-stream';
        return new Response(req.method==='HEAD'?null:Uint8Array.from(atob(a),v=>v.charCodeAt(0)),
          {headers:{'Content-Type':type,'X-Content-Type-Options':'nosniff','Referrer-Policy':'same-origin',
            'Cache-Control':ext==='html'?'no-cache':'public, max-age=300'}});
      }
      need(env.DB,503,'Community storage is not connected');
      const db=env.DB, q=(s,...args)=>db.prepare(s).bind(...args);
      // Site dispatch supplies a stable application-scoped ID. Never read email, names or client-provided identity.
      const platformId=req.headers.get('oai-authenticated-user-id');
      const viewer=platformId?await sha('cellgemma-workbench:v1:'+platformId):'';
      const at=now(), bucket=Math.floor(at/day);
      const signInPath='/signin-with-chatgpt?return_to=%2Fcommunity.html';
      async function rate(kind,cap){
        await q('DELETE FROM limits WHERE bucket<?',bucket-2).run();
        const row=await q('INSERT INTO limits VALUES (?,?,1) ON CONFLICT(k,bucket) DO UPDATE SET n=n+1 RETURNING n',kind+viewer,bucket).first();
        need(row.n<=cap,429,'Daily limit reached');
      }
      if(req.method==='GET'&&p==='/api/community'){
        const sort=url.searchParams.get('sort')??'trending';
        need(Object.hasOwn(orders,sort),400,'Unknown feed view');
        const rows=await q(`SELECT r.id,r.card,r.created,COUNT(v.voter) n,
          COUNT(CASE WHEN v.created>=? THEN 1 END) recent,COALESCE(MAX(v.voter=?),0) voted,
          (r.owner=?) mine FROM runs r LEFT JOIN votes v ON r.id=v.run
          GROUP BY r.id ORDER BY ${orders[sort]} LIMIT 36`,at-7*day,viewer,viewer).all();
        return json({authenticated:Boolean(viewer),signInPath,items:rows.results.map(x=>({id:x.id,
          created:new Date(x.created).toISOString(),votes:x.n,recentVotes:x.recent,voted:Boolean(x.voted),mine:Boolean(x.mine),...JSON.parse(x.card)}))});
      }
      need(['POST','PUT','DELETE'].includes(req.method),405,'Method not supported');
      need(req.headers.get('origin')===url.origin,403,'Open this action from the community site');
      if(!viewer)return json({error:'Sign in to share or vote.',signInPath},401);
      if(req.method==='POST'&&p==='/api/community/session')return json({ready:true});
      if(req.method==='POST'&&p==='/api/community/runs'){
        const card=normalize(await body(req)),bodyText=JSON.stringify(card),id=await sha(bodyText);
        await rate('publish:',8);
        const result=await q('INSERT INTO runs VALUES (?,?,?,?) ON CONFLICT(id) DO NOTHING',id,viewer,at,bodyText).run();
        const duplicate=!result.meta.changes;
        return json({id,duplicate},duplicate?200:201);
      }
      const match=/^\/api\/community\/runs\/([a-f0-9]{64})(\/vote)?$/.exec(p);need(match,404,'Unknown action');
      const id=match[1], run=await q('SELECT owner FROM runs WHERE id=?',id).first();
      need(run,404,'Run not found');
      if(match[2]&&['PUT','DELETE'].includes(req.method)){
        need(run.owner!==viewer,403,'You can vote on other people’s results');await rate('vote:',90);
        if(req.method==='PUT')await q('INSERT INTO votes VALUES (?,?,?) ON CONFLICT(run,voter) DO NOTHING',id,viewer,at).run();
        else await q('DELETE FROM votes WHERE run=? AND voter=?',id,viewer).run();
        const {n}=await q('SELECT COUNT(*) n FROM votes WHERE run=?',id).first();
        return json({votes:n,voted:req.method==='PUT'});
      }
      if(!match[2]&&req.method==='DELETE'){
        need(run.owner===viewer,403,'Only the contributor can remove this card');
        await db.batch([q('DELETE FROM votes WHERE run=?',id),q('DELETE FROM runs WHERE id=? AND owner=?',id,viewer)]);
        return json({removed:true});
      }
      throw new ApiError(405,'Method not supported');
    }catch(err){return json({error:err instanceof ApiError?err.message:'Community is temporarily unavailable'},err instanceof ApiError?err.status:500);}
  }};
}
