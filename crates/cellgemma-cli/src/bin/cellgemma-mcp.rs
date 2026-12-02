use cellgemma_cli::{AgentRun, FIXTURES, RUN_SCHEMA};
use serde_json::{json, Value};
use std::{
    collections::VecDeque,
    io::{self, BufRead, Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::mpsc::{self, Receiver, Sender, TryRecvError},
    thread,
    time::{Duration, Instant},
};

const PROTOCOL: &str = "2025-11-25";
const TIMEOUT: Duration = Duration::from_secs(120);
const MAX_FRAME: u64 = 16_384;
const MAX_HISTORY: usize = 16;

struct Job {
    id: String,
    plan: AgentRun,
    cancel: Sender<()>,
    done: Receiver<Value>,
    result: Option<Value>,
}
impl Job {
    fn refresh(&mut self) {
        if self.result.is_none() {
            self.result = match self.done.try_recv() {
                Ok(out) => Some(out),
                Err(TryRecvError::Disconnected) => {
                    Some(json!({"status":"failed","error":"Local worker disconnected."}))
                }
                Err(TryRecvError::Empty) => None,
            };
        }
    }
    fn view(&self) -> Value {
        let mut view = self
            .result
            .clone()
            .unwrap_or_else(|| json!({"status":"running"}));
        view["id"] = json!(self.id);
        view["run"] = json!(self.plan);
        view
    }
}

fn worker(cli: PathBuf, model: PathBuf, plan: AgentRun, cancel: Receiver<()>) -> Value {
    let failed = |msg: &str| json!({"status":"failed","error":msg});
    let expected = json!(plan);
    let mut child = match Command::new(cli)
        .arg("--model-dir")
        .arg(model)
        .arg("--agent-run-json")
        .arg(expected.to_string())
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(_) => {
            return failed(
                "Could not start cellgemma-cli. Build and install both binaries together.",
            )
        }
    };
    let mut stdout = child.stdout.take().expect("piped stdout");
    let reader = thread::spawn(move || {
        let mut bytes = Vec::new();
        (&mut stdout)
            .take(65_536)
            .read_to_end(&mut bytes)
            .map(|_| bytes)
    });
    let start = Instant::now();
    loop {
        if !matches!(cancel.try_recv(), Err(TryRecvError::Empty)) || start.elapsed() >= TIMEOUT {
            let timed_out = start.elapsed() >= TIMEOUT;
            let _ = child.kill();
            let _ = child.wait();
            let _ = reader.join();
            return if timed_out {
                failed("Local inference exceeded the 120-second limit.")
            } else {
                json!({"status":"cancelled"})
            };
        }
        match child.try_wait() {
            Ok(None) => thread::sleep(Duration::from_millis(50)),
            Ok(Some(status)) => {
                let output = reader.join().ok().and_then(Result::ok).unwrap_or_default();
                if !status.success() {
                    return failed("Native inference failed. Check the local checkpoint and GPU support with the CLI.");
                }
                let result = String::from_utf8_lossy(&output)
                    .lines()
                    .rev()
                    .find_map(|line| line.strip_prefix("CELLGEMMA_AGENT_RESULT "))
                    .and_then(|line| serde_json::from_str::<Value>(line).ok());
                return match result {
                    Some(out)
                        if out["version"] == 1
                            && out["run"] == expected
                            && out["backend"] == "native" =>
                    {
                        json!({"status":"completed","result":out})
                    }
                    _ => failed("Native CLI did not return the expected result."),
                };
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = reader.join();
                return failed("Could not wait for the local CLI.");
            }
        }
    }
}

fn tools() -> Value {
    let schema: Value = serde_json::from_str(RUN_SCHEMA).expect("bundled schema");
    let plan = json!({"type":"object","required":["run"],"additionalProperties":false,"properties":{"run":schema}});
    let id = json!({"type":"object","required":["id"],"additionalProperties":false,"properties":{"id":{"type":"string","maxLength":32}}});
    json!({"tools":[
        {"name":"list_examples","description":"List built-in nonclinical runtime smoke examples.","inputSchema":{"type":"object","additionalProperties":false}},
        {"name":"prepare_run","description":"Validate a portable run and check whether its checkpoint is installed; no inference is started.","inputSchema":plan},
        {"name":"start_run","description":"Start one explicit fixed-fixture run using an installed checkpoint on the local GPU. Returns a run ID.","inputSchema":plan},
        {"name":"get_run","description":"Read run status and, when complete, the portable result and metrics.","inputSchema":id},
        {"name":"cancel_run","description":"Request cancellation of a local run.","inputSchema":id}
    ]})
}
fn model_path(root: &Path, plan: &AgentRun) -> PathBuf {
    root.join(format!("cellgemma-e4b-{}", plan.precision))
}
fn checkpoint_ready(root: &Path, plan: &AgentRun) -> bool {
    std::fs::read(model_path(root, plan).join("manifest.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .is_some_and(|m| m["format"].as_str() == Some(&format!("cellgemma-{}-v1", plan.precision)))
}
fn call(
    name: &str,
    args: &Value,
    jobs: &mut VecDeque<Job>,
    seq: &mut u64,
    root: &Path,
    cli: &Path,
) -> Result<Value, String> {
    for j in jobs.iter_mut() {
        j.refresh();
    }
    let a = args.as_object().ok_or("Tool arguments must be an object")?;
    match name {
        "list_examples" if a.is_empty() => {
            let f: Value = serde_json::from_str(FIXTURES).expect("bundled fixtures");
            Ok(
                json!({"examples":[{"id":"runtime-smoke-v1","title":f["runtime-smoke-v1"]["title"],
                "description":f["runtime-smoke-v1"]["description"]}]}),
            )
        }
        "prepare_run" | "start_run" if a.len() == 1 && a.contains_key("run") => {
            let plan = AgentRun::from_json(args["run"].clone())?;
            let ready = checkpoint_ready(root, &plan);
            if name == "prepare_run" {
                return Ok(
                    json!({"run":plan,"checkpointReady":ready,"placement":plan.placement()}),
                );
            }
            if !ready {
                return Err("Matching installed checkpoint was not found in the configured model directory.".into());
            }
            if jobs.iter().any(|j| j.result.is_none()) {
                return Err(
                    "One local run is already active. Wait for it or cancel it first.".into(),
                );
            }
            let id = format!("run-{}", *seq);
            *seq += 1;
            let (cancel, cancelled) = mpsc::channel();
            let (done, recv) = mpsc::channel();
            let (exe, model, p) = (cli.to_owned(), model_path(root, &plan), plan.clone());
            thread::spawn(move || {
                let _ = done.send(worker(exe, model, p, cancelled));
            });
            if jobs.len() >= MAX_HISTORY {
                jobs.pop_front();
            }
            let job = Job {
                id,
                plan,
                cancel,
                done: recv,
                result: None,
            };
            let view = job.view();
            jobs.push_back(job);
            Ok(view)
        }
        "get_run" | "cancel_run" if a.len() == 1 && a.contains_key("id") => {
            let id = args["id"]
                .as_str()
                .filter(|id| id.len() <= 32)
                .ok_or("Invalid run ID")?;
            let job = jobs
                .iter_mut()
                .find(|j| j.id == id)
                .ok_or("Unknown run ID")?;
            if name == "cancel_run" && job.result.is_none() {
                let _ = job.cancel.send(());
                return Ok(json!({"id":id,"status":"cancelling"}));
            }
            Ok(job.view())
        }
        _ => Err("Unknown tool or invalid arguments".into()),
    }
}

fn error(id: Value, code: i32, msg: &str) -> Value {
    json!({"jsonrpc":"2.0","id":id,"error":{"code":code,"message":msg}})
}
fn main() -> io::Result<()> {
    let root = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("models"));
    let cli = std::env::current_exe()?.with_file_name(if cfg!(windows) {
        "cellgemma-cli.exe"
    } else {
        "cellgemma-cli"
    });
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let mut jobs = VecDeque::new();
    let mut seq = 1;
    loop {
        let mut frame = Vec::new();
        if (&mut input)
            .take(MAX_FRAME + 1)
            .read_until(b'\n', &mut frame)?
            == 0
        {
            break;
        }
        if frame.len() as u64 > MAX_FRAME {
            writeln!(
                output,
                "{}",
                error(Value::Null, -32600, "Request exceeds 16 KiB.")
            )?;
            break;
        }
        let request = serde_json::from_slice::<Value>(&frame);
        let response = match request {
            Err(_) => error(Value::Null, -32700, "Parse error"),
            Ok(req) => {
                let id = req.get("id").cloned().unwrap_or(Value::Null);
                if req["jsonrpc"] != "2.0" || !req.is_object() || !req["method"].is_string() {
                    error(id, -32600, "Invalid request")
                } else if req.get("id").is_none() {
                    continue;
                } else {
                    let method = req["method"].as_str().unwrap();
                    let result = match method {
                        "initialize" => {
                            let proposed = req["params"]["protocolVersion"]
                                .as_str()
                                .unwrap_or(PROTOCOL);
                            let version =
                                if matches!(proposed, "2025-11-25" | "2025-06-18") {
                                    proposed
                                } else {
                                    PROTOCOL
                                };
                            json!({"protocolVersion":version,"capabilities":{"tools":{}},
                                   "serverInfo":{"name":"cellgemma-local","version":"0.1.0"}})
                        }
                        "ping" => json!({}),
                        "tools/list" => tools(),
                        "tools/call" => {
                            let params = &req["params"];
                            let empty = json!({});
                            match call(
                                params["name"].as_str().unwrap_or_default(),
                                params.get("arguments").unwrap_or(&empty),
                                &mut jobs,
                                &mut seq,
                                &root,
                                &cli,
                            ) {
                                Ok(v) => {
                                    json!({"content":[{"type":"text","text":v.to_string()}],"structuredContent":v})
                                }
                                Err(e) => {
                                    json!({"content":[{"type":"text","text":e}],"isError":true})
                                }
                            }
                        }
                        _ => {
                            writeln!(output, "{}", error(id, -32601, "Method not found"))?;
                            output.flush()?;
                            continue;
                        }
                    };
                    json!({"jsonrpc":"2.0","id":id,"result":result})
                }
            }
        };
        writeln!(output, "{response}")?;
        output.flush()?;
    }
    // Close the channels, then give detached workers time to reap any cancelled child.
    for job in &jobs {
        if job.result.is_none() {
            let _ = job.cancel.send(());
            let _ = job.done.recv_timeout(Duration::from_secs(3));
        }
    }
    Ok(())
}
