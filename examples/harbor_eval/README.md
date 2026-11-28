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
| `--agent` | `mini-swe-agent`, `pi`, `opencode`, `codex`, `stirrup` |
| `--samples` | samples per task, pass@k up to it |

`--help` lists the rest. Running the same command again resumes.

Codex compacts its history at 90% of the context it is told, 262,144 tokens by default; against an engine serving
another, pass it: `--agent-kwargs '{"context_window": 65536}'`.

Stirrup 0.2.2 uses its Chat Completions client with `code_exec` and `finish` tools. Commands run in the task's working
directory, allow absolute paths inside the sandbox, and have a 1,200-second timeout. The model endpoint and key are
removed from command environments. Its dependencies are installed in the archive's Python, separately from the host.
It allows 200 turns and 8,192 output tokens per turn; its context window defaults to 262,144 tokens. Set these to fit
the engine, for example:

```bash
python examples/harbor_eval/run.py --agent stirrup --samples 1 \
  --agent-kwargs '{"context_window": 4096, "max_tokens": 512, "max_turns": 20, "command_timeout": 120}'
```

Stirrup's native console log, grouped message history, and finish status with token usage are saved in the trial's
agent logs. A turn limit still leaves the task for Harbor's verifier to score. Interrupted requests may have only the
console log; the collected tokin session retains every recorded generation.

## How it works

- **Sandbox:** each sandbox reaches tokin through a reverse tunnel (`sandbox.py`).
- **Harnesses:** each is installed from a prebuilt archive rather than in every sandbox (`agents/`). An archive
  changes how its harness is installed, not what it does, apart from the patches commented in its module.
  Stirrup has no CLI; its archive includes a runner configuring the native agent loop with a task-workspace shell tool.

## Stirrup validation

The integration tests need separate dependencies from the development lockfile:

```bash
python -m venv /tmp/tokin-harbor-tests
/tmp/tokin-harbor-tests/bin/pip install -e '.[harbor]' 'stirrup==0.2.2' pytest pytest-asyncio pytest-timeout pysocks
/tmp/tokin-harbor-tests/bin/python -m pytest tests/integration/test_stirrup_harbor.py tests/integration/test_prebuilt.py -m integration
```

For live Docker trials, serve `Qwen/Qwen2.5-1.5B-Instruct` with sglang at a 4,096-token context on the Linux Docker host.
Set `TOKIN_TEST_BIND` to that host's Docker bridge address, reachable from its containers:

```bash
TOKIN_TEST_BIND=172.17.0.1 TOKIN_TEST_MODEL=Qwen/Qwen2.5-1.5B-Instruct SGLANG_URL=http://localhost:30000 \
  /tmp/tokin-harbor-tests/bin/python -m pytest tests/integration/test_stirrup_harbor_live.py -m integration
```

These trials build and install the archive, edit a file, run Harbor's verifier, and compare the collected session's
token IDs and logprobs with native inference responses. One-turn budgets and length-cut cases also run the verifier.
The benchmark runner above uses e2b; the live tests select Harbor's Docker environment directly.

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
