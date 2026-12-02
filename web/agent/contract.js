const keys = ["version", "example", "precision", "seed", "maxNewTokens"];
export function validatePlan(plan) {
  if (!plan || typeof plan !== "object" || Array.isArray(plan) ||
      Object.keys(plan).length !== keys.length || !keys.every(k => Object.hasOwn(plan, k)) ||
      plan.version !== 1 || plan.example !== "runtime-smoke-v1" ||
      !["q4", "q8", "bf16"].includes(plan.precision) ||
      !Number.isInteger(plan.seed) || plan.seed < 0 || plan.seed > 4294967295 ||
      !Number.isInteger(plan.maxNewTokens) || plan.maxNewTokens < 1 || plan.maxNewTokens > 64) {
    throw new Error("Unsupported run. Use the version 1 schema and the built-in runtime smoke example.");
  }
  return Object.freeze(Object.fromEntries(keys.map(k => [k, plan[k]])));
}

export function checkCheckpoint(manifest, plan) {
  if (manifest?.format !== `cellgemma-${plan.precision}-v1`) {
    throw new Error(`The plan expects ${plan.precision.toUpperCase()} weights. Choose the matching model folder.`);
  }
}
