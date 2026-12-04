import {compounds,referenceLabel} from './community-contract.js';
const feed=document.querySelector('#feed'), status=document.querySelector('#feed-status');
const sorts=[...document.querySelectorAll('[data-sort]')];
const notes={trending:'Ranked by +1s in the last seven days.',top:'Ranked by all-time +1s.',new:'Most recently shared first.'};
const api='./api/community';
let sort='trending', sequence=0, signInPath=null;
const el=(tag,cls,value)=>{const x=document.createElement(tag);if(cls)x.className=cls;if(value!==undefined)x.textContent=value;return x;};
async function request(path,method='GET'){
  const r=await fetch(api+path,{method,headers:{Accept:'application/json'},credentials:'same-origin'});
  if(!r.headers.get('content-type')?.includes('application/json'))throw Error('The shared journal is not connected on this host.');
  const data=await r.json();if(!r.ok)throw Error(data.error||'Could not finish the request');return data;
}
function card(run){
  const article=el('article','card');article.id='run-'+run.id;
  const head=el('div','card-head'), titles=el('div');
  titles.append(el('p','eyebrow','TOP-RANKED MODEL PREDICTION'),el('h3','',compounds[run.compound]||'Public compound'));
  head.append(titles);
  if(!run.mine){
    const vote=el('button','vote','+1 · '+run.votes);vote.type='button';vote.setAttribute('aria-pressed',String(run.voted));
    vote.setAttribute('aria-label',run.voted?'Remove your +1':'Give a +1');
    vote.onclick=async()=>{vote.disabled=true;try{
      if(signInPath){location.assign(signInPath);return;}
      await request('/session','POST');const v=await request('/runs/'+run.id+'/vote',vote.getAttribute('aria-pressed')==='true'?'DELETE':'PUT');
      vote.setAttribute('aria-pressed',String(v.voted));vote.textContent='+1 · '+v.votes;vote.setAttribute('aria-label',v.voted?'Remove your +1':'Give a +1');status.textContent=v.voted?'Your +1 was saved.':'Your +1 was removed.';
    }catch(e){status.textContent=e.message;}finally{vote.disabled=false;}};
    head.append(vote);
  }else head.append(el('span','vote','+1 · '+run.votes));
  article.append(head,el('p','meta',referenceLabel+' · '+run.concentrationUm+' µM · '+run.precision.toUpperCase()),
    el('p','meta',run.up.length+' predicted up · '+run.down.length+' predicted down'));
  const detail=el('details'); detail.append(el('summary','','Gene signature'));
  for(const [label,genes] of [['Up: ',run.up],['Down: ',run.down]]){
    const list=el('p','genes');list.append(el('b','',label),document.createTextNode(genes.join(', ')||'None'));detail.append(list);
  }
  article.append(detail);
  if(run.mine){const remove=el('button','remove','Remove my card');remove.onclick=async()=>{
    if(!confirm('Remove this shared card and its votes? Your local run will stay.'))return;
    try{await request('/runs/'+run.id,'DELETE');await load();status.textContent='Your card was removed.';}catch(e){status.textContent=e.message;}
  };article.append(remove);}
  return article;
}
async function load(){
  const seq=++sequence;status.textContent='Loading shared results…';feed.setAttribute('aria-busy','true');
  try{
    const {items,authenticated,signInPath:signIn}=await request('?sort='+sort);if(seq!==sequence)return;
    signInPath=!authenticated&&typeof signIn==='string'&&signIn.startsWith('/signin-with-chatgpt?')?signIn:null;
    feed.replaceChildren(...items.map(card));status.textContent=items.length?'':'No shared cards yet. Finish a public-reference run in the lab and choose Share result to add one.';
    if(seq===1&&/^#run-[a-f0-9]{64}$/.test(location.hash))document.getElementById(location.hash.slice(1))?.scrollIntoView();
  }catch(e){if(seq!==sequence)return;feed.replaceChildren();status.textContent=e.message;}
  finally{if(seq===sequence)feed.setAttribute('aria-busy','false');}
}
for(const b of sorts)b.onclick=()=>{sort=b.dataset.sort;for(const s of sorts)s.setAttribute('aria-pressed',String(s===b));document.querySelector('#feed-note').textContent=notes[sort];load();};
load();
