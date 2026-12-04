const api='./api/community';
let availability=null;
export async function communityAvailable(){
  if(availability!==null)return availability;
  try {
    const r=await fetch(api+'?sort=new',{headers:{Accept:'application/json'}});
    availability=r.ok&&Boolean(r.headers.get('content-type')?.includes('application/json'))&&Array.isArray((await r.json()).items);
  }catch{availability=false;}
  return availability;
}

export async function shareRun(card, displayName){
  const dialog=document.createElement('dialog');
  dialog.className='community-share-dialog';
  dialog.setAttribute('aria-labelledby','share-dialog-heading');
  const heading=document.createElement('h2');heading.id='share-dialog-heading';heading.textContent='Share this prediction?';
  const description=document.createElement('p');
  description.textContent=displayName+' · A549 Tahoe reference · '+card.concentrationUm+' µM · '+card.precision.toUpperCase()+'. The public card includes '+(card.up.length+card.down.length)+' top-ranked predicted gene directions. Your prompt, raw expression profile, local files and account details stay private.';
  const action=document.createElement('button');action.type='button';action.className='btn btn-primary';action.textContent='Publish card';
  const cancel=document.createElement('button');cancel.type='button';cancel.className='btn btn-secondary';cancel.textContent='Keep private';
  dialog.append(heading,description,cancel,document.createTextNode(' '),action);document.body.append(dialog);
  const approved=await new Promise(resolve=>{
    cancel.onclick=()=>dialog.close('cancel');
    action.onclick=()=>dialog.close('publish');
    dialog.onclose=()=>resolve(dialog.returnValue==='publish');
    dialog.showModal();cancel.focus();
  });
  dialog.remove();if(!approved)return null;
  const session=await fetch(api+'/session',{method:'POST',credentials:'same-origin'});
  if(!session.ok){
    const reason=await session.json().catch(()=>({}));
    const error=new Error(reason.error||'Could not start a community session.');
    if(session.status===401 && reason.signInPath?.startsWith('/signin-with-chatgpt?'))error.signInPath=reason.signInPath;
    throw error;
  }
  const r=await fetch(api+'/runs',{method:'POST',credentials:'same-origin',headers:{'Content-Type':'application/json'},body:JSON.stringify(card)});
  const body=await r.json();if(!r.ok)throw Error(body.error||'Failed to share card');
  return {id:body.id,duplicate:body.duplicate};
}
