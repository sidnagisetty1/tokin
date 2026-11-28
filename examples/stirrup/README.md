# Stirrup

Run the [Stirrup harness](https://github.com/ArtificialAnalysis/Stirrup) through tokin's Chat Completions endpoint.
The agent calls an addition tool and its finish tool; the collected session contains the tokens the model sampled,
their logprobs, and the paths through its conversation tree.

Start sglang and tokin as in the root README. For Qwen3-0.6B, a small model for trying the example:

```bash
python -m sglang.launch_server --model-path Qwen/Qwen3-0.6B --port 30000 --context-length 4096
tokin serve --model-path Qwen/Qwen3-0.6B --engine-url http://localhost:30000 --chat-template-kwargs '{"enable_thinking": false}'
```

Install the example's dependencies in a separate environment, from the repository root:

```bash
python -m venv /tmp/tokin-stirrup
/tmp/tokin-stirrup/bin/pip install -e . 'stirrup==0.2.2'
/tmp/tokin-stirrup/bin/python examples/stirrup/run.py --model Qwen/Qwen3-0.6B --context-window 4096
```

Stirrup's MoviePy dependency requires Pillow below 12, while tokin's development lockfile currently pins Pillow 13.
The example environment resolves versions allowed by both packages; the gateway can keep its own environment.

Set `--context-window` to the context length your engine serves. `--max-tokens` defaults to 512 and must fit within
that window. A different task can be passed as a positional argument; the available tools remain `add` and `finish`,
with at most five agent turns.

`--base-url` selects the tokin server, defaulting to `http://localhost:8000`. Each run opens its own session and saves
it to `stirrup-session.safetensors`, or `--output`, before deleting it from the server. An existing output is replaced
atomically after the new file is written. Failed agent runs also save their recorded turns and propagate the error.
The session URL is printed when it opens, so an interrupted collection can be recovered. If downloading or writing
fails, the session is kept on the server and the error gives its recovery URL.
Read a saved file with `Session.unpack(path.read_bytes())`; `session.rollouts` exposes each leaf's `token_ids`,
`loss_mask` and `logprobs`.

## Validation

With sglang running, the integration tests start their own tokin HTTP server and exercise the actual Stirrup client
and agent. Run them from the repository root in the example environment:

```bash
/tmp/tokin-stirrup/bin/pip install pytest pytest-asyncio pytest-timeout pysocks
SGLANG_URL=http://localhost:30000 /tmp/tokin-stirrup/bin/python -m pytest tests/integration -m integration -q
```

They use Qwen3-0.6B, thinking on and off, and compare committed input IDs, output IDs, and per-token logprobs with the
native engine responses. They cover continuation, overlapping branches, SDK retry recovery and exhaustion, direct and automatic compaction,
concurrent subagents, parent continuation, and saving failed runs. Cancellation before recording checks that a real
sampled response that was not served is excluded from the saved session. Engine, download-validation, partial-write and
deletion failures are injected. Automatic compaction uses a low threshold; compaction, parent continuation, and
turn-limit cases use a completion tool that requests another turn.
Length-cut and disk-write failures use real generated tokens.

This example uses `ChatCompletionsClient`. Stirrup's Responses client uses stored response IDs for continuation,
which tokin does not serve. Image, audio, and video tools are outside this text-only example.
