# Agent interface v1

Let an external agent prepare a portable benchmark plan without putting a chatbot or a public execution endpoint in the app.

- Discover the interface at [agent.txt](https://lhemerly.github.io/cellgemma-webgpu/agent.txt).
- Start from [example.run.json](../web/agent/example.run.json) and the [run schema](../web/agent/run.schema.json).
- Open the plan in the [browser](https://lhemerly.github.io/cellgemma-webgpu/agent.html), review it, and load the matching checkpoint. Then click **Run** and export [result.json](../web/agent/result.schema.json). Import alone never executes a plan or starts a download.
- V1 runs one fixed engine smoke example. It is not a biological benchmark. Results record the plan, backend, token counts, throughput and engine GPU allocation.

## Local MCP via stdio

From the repository root, build both binaries:

```sh
cargo build --locked --release -p cellgemma-cli
```

For a client that supports local MCP stdio servers, point its command at `cellgemma-mcp` and keep `cellgemma-cli` next to it:

```json
{
  "mcpServers": {
    "cellgemma": {
      "command": "/absolute/path/to/repo/target/release/cellgemma-mcp",
      "args": ["/absolute/path/to/repo/models"]
    }
  }
}
```

Use `.exe` on Windows. The adapter opens installed checkpoints in the configured model directory. See [precision setup](PRECISION.md). It does not download weights, transmit results, open a browser, or run a shell.

| Tool | Purpose |
| --- | --- |
| `list_examples` | Discover the built-in fixture |
| `prepare_run` | Validate `{"run": ...}` and check the checkpoint, without running |
| `start_run` | Start one explicit native run with `{"run": ...}` and return its ID |
| `get_run` | Read status and the portable result by `{"id": ...}` |
| `cancel_run` | Request cancellation by ID; poll until terminal status |

One run may be active at a time. It times out after 120 seconds, and history is cleared on exit. The two backends use the same bundled prompt and greedy settings. Compare throughput within each backend. The original BF16 checkpoint requires a GPU with enough memory for the full model.
