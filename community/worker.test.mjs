import {DatabaseSync} from 'node:sqlite';
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {handler} from './worker.mjs';
test('managed journal authorization, persistent vote rankings, and public read',async()=>{
  const sqlite=new DatabaseSync(':memory:');
  sqlite.exec(readFileSync(new URL('./migrations/0000_journal.sql',import.meta.url),'utf8'));
  const api={prepare(sql){return {bind(...a){const st=sqlite.prepare(sql);return {
    first:async()=>st.get(...a),all:async()=>({results:st.all(...a)}),run:async()=>{
      const val=/RETURNING/.test(sql)?st.get(...a):st.run(...a);return {meta:val};
    }};}};},batch:async arr=>Promise.all(arr.map(x=>x.run()))};
  let ts=Date.UTC(2026,11,4);
  const h=handler({assets:{'/community.html':btoa('<h1>Journal</h1>')},compounds:{vorinostat:'Vorinostat'},genes:['MYC','AHR'],now:()=>ts});
  const origin='https://preview.example';
  const call=(suffix='',method='GET',id='',value,from=origin)=>{
    const options={method,headers:{Origin:from,...(id?{'oai-authenticated-user-id':id}:{}),...(value?{'Content-Type':'application/json'}:{})}};
    if(value)options.body=JSON.stringify(value);
    return h.fetch(new Request(origin+suffix,options),{DB:api});
  };
  const card={version:1,compound:'vorinostat',reference:'tahoe-a549-reference-v1',concentrationUm:1,precision:'q4',up:['MYC'],down:['AHR']};
  const path='/api/community';
  assert.equal(await (await call('/')).text(),'<h1>Journal</h1>');
  assert.equal((await call(path+'/runs','POST','',card)).status,401);
  assert.equal((await call(path+'/runs','POST','alice',card,'https://other.example')).status,403);
  assert.equal((await call(path+'/runs','POST','alice',{...card,rawPrompt:'private'})).status,400);
  let r=await call(path+'/runs','POST','alice',card);assert.equal(r.status,201);
  const {id:x}=await r.json();assert.match(x,/^[a-f0-9]{64}$/);
  assert.equal((await call(path+'/runs','POST','alice',card)).status,200);
  const vote=(id,uid,method='PUT')=>call(path+'/runs/'+id+'/vote',method,uid);
  assert.equal((await vote(x,'alice')).status,403);
  assert.equal((await (await vote(x,'bob')).json()).votes,1);
  assert.equal((await (await vote(x,'bob')).json()).votes,1);
  assert.equal((await (await vote(x,'carol')).json()).votes,2);
  ts+=8*86400000;
  const {id:y}=await (await call(path+'/runs','POST','alice',{...card,concentrationUm:.5})).json();
  assert.equal((await vote(y,'bob')).status,200);
  const top=await (await call(path+'?sort=top')).json();
  assert.equal(top.items[0].id,x);assert.equal(top.authenticated,false);
  assert.equal(Object.hasOwn(top.items[0],'owner'),false);
  const recent=await (await call(path+'?sort=trending','GET','bob')).json();
  assert.equal(recent.items[0].id,y);assert.equal(recent.items[0].voted,true);assert.equal(recent.authenticated,true);
  assert.equal((await call(path+'/runs/'+x,'DELETE','bob')).status,403);
  assert.equal((await call(path+'/runs/'+x,'DELETE','alice')).status,200);
  assert.equal(sqlite.prepare('SELECT COUNT(*) n FROM votes WHERE run=?').get(x).n,0);
  sqlite.close();
});
