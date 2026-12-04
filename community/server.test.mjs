import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtempSync,rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {communityServer} from './server.mjs';
import {DEFAULT_SIGNATURE_LIMIT,prepareSignature} from '../web/js/signature.js';
import {referenceId,shareCard} from '../web/js/community-contract.js';
import {CURATED_MOLECULES} from '../web/js/molecules.js';
const genes=new Set(['AHR','MYC','RPS27A']);
const card={version:1,compound:'vorinostat',reference:referenceId,concentrationUm:1,precision:'q4',up:['AHR'],down:['MYC']};
test('persistent community, opt-in card contract, one vote, trending window, and removal',async()=>{
  const dir=mkdtempSync(join(tmpdir(),'cellgemma-community-test-'));
  let clock=Date.UTC(2026,11,4),server,base;
  const start=async()=>{
    server=communityServer({dbFile:join(dir,'community.sqlite'),secret:'v'.repeat(48),genes,now:()=>clock});
    await new Promise((ok,fail)=>server.listen(0,'127.0.0.1',ok).once('error',fail));
    base='http://127.0.0.1:'+server.address().port;
  };
  const close=()=>new Promise(ok=>server.close(ok));
  const request=(suffix='',method='GET',cookie,body,origin=base)=>fetch(base+'/api/community'+suffix,{
    method,headers:{Origin:origin,...(cookie?{Cookie:cookie}:{}),...(body?{'Content-Type':'application/json'}:{})},
    body:body?JSON.stringify(body):undefined});
  const session=async()=>{
    const r=await request('/session','POST');assert.equal(r.status,201);
    assert.match(r.headers.get('set-cookie'),/HttpOnly; SameSite=Strict/);
    return r.headers.get('set-cookie').split(';')[0];
  };
  try{
    await start();
    assert.match(await (await fetch(base+'/')).text(),/Community journal/);
    assert.match(await (await fetch(base+'/index.html')).text(),/CellGemma/);
    assert.equal((await request('/runs','POST',undefined,card)).status,401);
    const publisher=await session(), voter=await session(), secondVoter=await session();
    assert.equal((await request('/runs','POST',publisher,card,'https://different.example')).status,403);
    assert.equal((await request('/runs','POST',publisher,{...card,rawPrompt:'omitted'})).status,400);
    assert.equal((await request('/runs','POST',publisher,{...card,up:['NOTINGENESET']})).status,400);
    assert.equal((await request('/runs','POST',publisher,{...card,up:['MYC']})).status,400);
    const first=await request('/runs','POST',publisher,card);
    assert.equal(first.status,201);
    const {id:old}=await first.json();
    assert.deepEqual(await (await request('/runs','POST',publisher,card)).json(),{id:old,duplicate:true});
    const vote=(id,who,method='PUT')=>request('/runs/'+id+'/vote',method,who);
    assert.equal((await vote(old,publisher)).status,403);
    assert.equal((await (await vote(old,voter)).json()).votes,1);
    assert.equal((await (await vote(old,voter)).json()).votes,1);
    assert.equal((await (await vote(old,secondVoter)).json()).votes,2);
    clock+=8*86400000;
    const {id:recent}=await (await request('/runs','POST',publisher,{...card,concentrationUm:0.5})).json();
    assert.equal((await vote(recent,voter)).status,200);
    const list=async s=>(await (await request('?sort='+s,'GET',voter)).json()).items;
    assert.equal((await list('trending'))[0].id,recent);
    assert.equal((await list('top'))[0].id,old);
    assert.equal((await list('new'))[0].id,recent);
    assert.deepEqual(Object.keys((await list('top'))[0]).sort(),['id','created','votes','recentVotes','voted','mine',...Object.keys(card)].sort());
    assert.equal((await vote(recent,voter,'DELETE')).status,200);
    assert.equal((await request('/runs/'+old,'DELETE',voter)).status,403);
    await close();await start();
    assert.equal((await list('top'))[0].votes,2);
    assert.equal((await request('/runs/'+old,'DELETE',publisher)).status,200);
    assert.deepEqual((await list('top')).map(x=>x.id),[recent]);
  }finally{if(server?.listening)await close();rmSync(dir,{recursive:true,force:true});}
});
test('lab shares only a complete, matched, curated experiment and omits all raw inputs',()=>{
  const m=CURATED_MOLECULES.find(x=>x.id==='vorinostat');
  const ctrl={id:'upstream_tahoe_0',dataset:'tahoe',genes:[{gene:'AHR',expr:1}],meanGlobalGenes:['MYC']};
  const req={sourceGenes:ctrl.genes,meanGlobalGenes:ctrl.meanGlobalGenes,perturbations:[{type:'small_molecule',drugName:m.name,smiles:m.smiles,concentration:'1000 nM'}]};
  const result=prepareSignature({text:'+AHR +AHR -AHR -MYC',stoppedReason:'eos',tokenCount:12},DEFAULT_SIGNATURE_LIMIT);
  const options={request:req,result,control:ctrl,precision:'q4',trustedCheckpoint:true};
  assert.deepEqual(shareCard(options),card);
  assert.equal(shareCard({...options,request:{...req,rawPrompt:'unreviewed'}}),null);
  assert.equal(shareCard({...options,control:{...ctrl,id:'user-upload'}}),null);
  assert.equal(shareCard({...options,trustedCheckpoint:false}),null);
  assert.equal(shareCard({...options,result:prepareSignature({text:'+AHR -MYC ',stoppedReason:'max_tokens',tokenCount:1024},DEFAULT_SIGNATURE_LIMIT)}),null);
  assert.equal(shareCard({...options,request:{...req,meanGlobalGenes:['AHR']}}),null);
});

test("a deliberate 2048-token ranked slice is usable, aborted runs are not",()=>{
  const text="+AHR -AHR +AHR -MYC +RPS";
  const max=prepareSignature({text,stoppedReason:"max_tokens",tokenCount:2048},2048);
  assert.deepEqual([max.upGenes,max.downGenes,max.repeatedGenes,max.signatureStatus],[["AHR"],["MYC"],2,"ranked_slice"]);
  assert.equal(prepareSignature({text,stoppedReason:"aborted",tokenCount:8},2048).signatureStatus,"incomplete");
  assert.equal(prepareSignature({text:"no genes",stoppedReason:"eos",tokenCount:8},2048).signatureStatus,"incomplete");
});
