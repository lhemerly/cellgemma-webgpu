export const DEFAULT_SIGNATURE_LIMIT = 2048;

export function prepareSignature(raw, generationLimit) {
  const text = typeof raw.text === "string" ? raw.text : null;
  const endedAtLimit = raw.stoppedReason === "max_tokens" &&
    Number.isInteger(generationLimit) && raw.tokenCount === generationLimit;
  // At a token boundary the final text fragment might be only part of a gene.
  const ranked = text === null ? [] :
    (endedAtLimit && !/\s$/.test(text) ? text.replace(/\S+$/, "") : text).split(/\s+/);
  const upGenes = [], downGenes = [], seen = new Set();
  let repeatedGenes = 0;
  for (const item of ranked) {
    const m = /^([+-])([A-Z0-9][A-Z0-9-]{0,29})$/.exec(item);
    if (!m) continue;
    const [,sign,gene] = m;
    if (seen.has(gene)) {repeatedGenes++;continue;}
    seen.add(gene);
    (sign === "+" ? upGenes : downGenes).push(gene);
  }
  const signatureStatus = !seen.size ? "incomplete" : raw.stoppedReason === "eos" ? "model_stop" :
    endedAtLimit ? "ranked_slice" : "incomplete";
  return {...raw,upGenes,downGenes,generationLimit,signatureStatus,repeatedGenes};
}
