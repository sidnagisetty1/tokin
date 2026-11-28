# Harbor Evaluation

Evaluate an agent harness on a [Harbor](https://github.com/laude-institute/harbor) benchmark through tokin. Each
sample runs in its own e2b sandbox with its own tokin session, saved beside the trial.

## Run

On a Linux x86_64 host, from the repository root.

**1. Install** tokin with its `harbor` extra:

```bash
pip install "tokin[harbor]"
```

**2. Serve** a model with sglang, and tokin in front of it:

```bash
python -m sglang.launch_server --model-path Qwen/Qwen3.6-35B-A3B --port 30000
tokin serve --model-path Qwen/Qwen3.6-35B-A3B --engine-url http://localhost:30000
```

**3. Evaluate**, with an e2b key:

```bash
export E2B_API_KEY=...
python examples/harbor_eval/run.py --benchmark terminal-bench-2.1 --agent pi --samples 4
```

| Option | Values |
|---|---|
| `--benchmark` | `terminal-bench-2.1`, `swebench-verified` |
| `--agent` | `mini-swe-agent`, `pi`, `opencode`, `codex`, `hermes` |
| `--samples` | samples per task, pass@k up to it |

`--help` lists the rest. Running the same command again resumes.

Codex compacts its history at 90% of the context it is told, 262,144 tokens by default; against an engine serving
another, pass it: `--agent-kwargs '{"context_window": 65536}'`.

Hermes uses the official [NousResearch Hermes Agent](https://github.com/NousResearch/hermes-agent) CLI at
[v0.23.5](https://github.com/NousResearch/hermes-agent/releases/tag/v0.23.5), pinned to commit
`a428f5344f777ccafe389c79d5b09384abef1437`, with CPython 3.14.9 and its frozen core dependency lock. The archive
contains the source checkout and bundled assets; no installer or package downloads run in the sandbox.
Checked source patches record real API usage for the extra summary requested when Hermes's turn budget runs out,
and for truncated responses that exit its normal accounting stage. Upstream omits these responses from its
session totals. The patches use upstream usage accounting; generation and recovery logic are unchanged.
`--agent hermes` selects its `terminal,file` toolsets and the local terminal backend, with a 1200-second command
timeout. Memory and filesystem checkpoints are disabled. Its official agent loop handles tools and conversation
history; tokin's separate `hermes` tool-call parser describes model output, not this harness.
The model capability override omits `reasoning_effort`, which tokin's Chat Completions interface does not accept,
on ordinary requests. After truncated reasoning, upstream may retry once after tokin rejects that field;
the session retains every sampled turn, including any history branches the harness creates.

The custom provider explicitly targets the trial's `OPENAI_API_BASE` through Chat Completions, using its
`OPENAI_API_KEY`; host provider credentials are unnecessary. Set `--agent-kwargs '{"max_turns": 100}'` to cap turns,
or `'{"toolsets": "terminal,file,skills"}'` to select other upstream toolsets. Additional toolsets may require
dependencies or external services outside this archive. Harbor saves `hermes.txt`, the native
`hermes-session.jsonl`, and its converted `trajectory.json` alongside the token session.
Harbor-supplied MCP servers, skill directories, and native config are refused; use the supported agent kwargs.

Hermes requires at least 64,000 context tokens. Its configured window is 262,144 by default; pass the actual
engine window with `--agent-kwargs '{"context_window": 65536}'` when it differs. Smaller windows are refused,
matching the upstream agent's constraint.

## How it works

- **Sandbox:** each sandbox reaches tokin through a reverse tunnel (`sandbox.py`).
- **Harnesses:** each is installed from a prebuilt archive rather than in every sandbox (`agents/`). An archive
  changes how its harness is installed, not what it does, apart from the patches commented in its module.

## Output

```
harbor-eval/<benchmark>/<agent>/
├── results.jsonl                  one row per sample
├── metrics.json                   pass@k
└── trials/<task>__<k>__<session>/ Harbor's trial, with session.safetensors
```

## Results

Qwen3.6-35B-A3B:

| | `mini-swe-agent` | `opencode` | `pi` | `codex` |
|---|:---:|:---:|:---:|:---:|
| Terminal-Bench 2.1, pass@1 | 0.451 | 0.454 | 0.438 | 0.441 |
| Terminal-Bench 2.1, pass@4 | 0.616 | 0.655 | 0.625 | 0.663 |
| SWE-bench Verified, pass@1 | 0.689 | 0.666 | 0.690 | 0.658 |

Terminal-Bench 2.1 is 89 tasks × 4 samples and SWE-bench Verified 500 tasks × 1, both with:

```bash
--params '{"temperature": 1.0, "top_p": 1.0, "max_tokens": 65536}' --memory-scale 2
```

tokin (with TITO) does not move these scores: against the same gateway re-rendering each turn from text, Qwen3.6's
2,568 paired samples on Terminal-Bench 2.1 and SWE-bench Verified give tokin minus re-rendering +0.001 [−0.015, +0.017]. What it removes
is the gap to training: every token a trainer reads back is one the model sampled.
