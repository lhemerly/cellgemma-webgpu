import { CURATED_MOLECULES } from './molecules.js';

const supported = new Set(['vorinostat','panobinostat','jq1','trametinib','selumetinib','vemurafenib','erlotinib']);
export const compounds = Object.fromEntries(CURATED_MOLECULES.filter(c=>supported.has(c.id)).map(c=>[c.id,c.name]));
export const referenceId = 'tahoe-a549-reference-v1';
export const referenceLabel = 'A549 · Tahoe reference';
export const precisions = ['q4','q8','bf16'];

export function shareCard({ request, result, control, precision, trustedCheckpoint }) {
  if (!trustedCheckpoint || request?.rawPrompt || control?.id !== 'upstream_tahoe_0' ||
      control?.dataset !== 'tahoe' || control?.placeholder || !control.meanGlobalGenes?.length ||
      !precisions.includes(precision) || !['model_stop','ranked_slice'].includes(result?.signatureStatus) || request.perturbations?.length !== 1) return null;
  if (!request.sourceGenes?.length || !request.meanGlobalGenes?.length) return null;
  const symbols = v=>v.map(x=>typeof x==='string'?x:x.gene).join(' ');
  const expectedSource = control.genes.filter(x=>x.expr>0).slice(0,1000);
  if(symbols(expectedSource)!==symbols(request.sourceGenes) || symbols(control.meanGlobalGenes.slice(0,1000))!==symbols(request.meanGlobalGenes))return null;
  const p = request.perturbations[0];
  if(p.type!=='small_molecule')return null;
  const molecule = CURATED_MOLECULES.find(c=>supported.has(c.id) && c.name===p.drugName && c.smiles===p.smiles);
  const match = /^(\d+(?:\.\d+)?) (nM|uM|µM)$/.exec(p.concentration);
  if(!molecule||!match)return null;
  const concentrationUm = Number(match[1])/(match[2]==='nM'?1000:1);
  if(concentrationUm<0.001 || concentrationUm>10)return null;
  const up=[...new Set(result.upGenes||[])], down=[...new Set(result.downGenes||[])];
  const a=new Set(up),b=new Set(down);
  const card={version:1,compound:molecule.id,reference:referenceId,concentrationUm,precision,
    up:up.filter(g=>!b.has(g)).slice(0,120),down:down.filter(g=>!a.has(g)).slice(0,120)};
  return card.up.length+card.down.length ? card : null;
}
