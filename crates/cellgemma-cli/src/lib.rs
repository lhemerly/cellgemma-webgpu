use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const FIXTURES: &str = include_str!("../../../web/agent/fixtures.json");
pub const RUN_SCHEMA: &str = include_str!("../../../web/agent/run.schema.json");

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct AgentRun {
    pub version: u32,
    pub example: String,
    pub precision: String,
    pub seed: u32,
    pub max_new_tokens: u8,
}
impl AgentRun {
    pub fn from_json(value: Value) -> Result<Self, String> {
        let plan: Self = serde_json::from_value(value).map_err(|e| e.to_string())?;
        if plan.version != 1 || plan.example != "runtime-smoke-v1" {
            return Err("Unsupported plan version or example".into());
        }
        if !matches!(plan.precision.as_str(), "q4" | "q8" | "bf16")
            || !(1..=64).contains(&plan.max_new_tokens)
        {
            return Err("Invalid precision or token budget (expected 1 to 64)".into());
        }
        Ok(plan)
    }
    pub fn prompt(&self) -> String {
        serde_json::from_str::<Value>(FIXTURES).expect("bundled fixtures")[&self.example]["prompt"]
            .as_str()
            .expect("bundled fixture prompt")
            .to_owned()
    }
    pub fn placement(&self) -> &'static str {
        if self.precision == "bf16" {
            "gpu"
        } else {
            "cpu"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn validates_plan_strictly() {
        let example = json!({"version":1,"example":"runtime-smoke-v1","precision":"q8","seed":0,"maxNewTokens":16});
        let ok = AgentRun::from_json(example.clone()).unwrap();
        assert_eq!(ok.placement(), "cpu");
        assert!(ok.prompt().starts_with("<bos>"));
        for (key, val) in [
            ("prompt", json!("unapproved")),
            ("precision", json!("../x")),
            ("maxNewTokens", json!(65)),
            ("version", json!(3)),
            ("seed", json!(-1)),
        ] {
            let mut bad = example.clone();
            bad[key] = val;
            assert!(AgentRun::from_json(bad).is_err(), "{key}");
        }
    }
}
