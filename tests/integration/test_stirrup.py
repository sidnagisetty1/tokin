import asyncio
import importlib.util
import json
import os
import socket
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import httpx2
import numpy as np
import pytest
import uvicorn
from transformers import AutoTokenizer

from tokin import Gateway, Session, SGLangEngine
from tokin.chat_templates.qwen25 import Qwen25ChatTemplate
from tokin.inference_engines import InferenceEngineError
from tokin.rollout import FinishReason
from tokin.server import Server

pytestmark = [pytest.mark.integration, pytest.mark.timeout(240)]
EXAMPLE = Path(__file__).parents[2] / "examples" / "stirrup" / "run.py"


@pytest.fixture
async def live(request, tmp_path, monkeypatch):
    from stirrup.clients.chat_completions_client import ChatCompletionsClient

    model = os.environ.get("TOKIN_TEST_MODEL", "Qwen/Qwen3-0.6B")
    monkeypatch.chdir(tmp_path)
    thinking = getattr(request, "param", False)
    template = Qwen25ChatTemplate(AutoTokenizer.from_pretrained(model), enable_thinking=thinking)
    engine = SGLangEngine(os.environ.get("SGLANG_URL", "http://localhost:30000"), retries=0)
    native, trace, clients = engine.request, [], []

    async def checked(method, path, payload=None, headers=None):
        if path == "/generate":
            payload["return_prompt_token_ids"] = True
        answer = await native(method, path, payload, headers)
        if path == "/generate":
            assert answer["prompt_token_ids"] == payload["input_ids"]
            logprobs = answer["meta_info"]["output_token_logprobs"]
            assert [token for _, token, _ in logprobs] == answer["output_ids"]
            values = np.array([value for value, _, _ in logprobs], dtype=np.float32)
            assert np.isfinite(values).all()
            trace.append((headers["X-SMG-Routing-Key"], payload["input_ids"], answer["output_ids"], values.tolist()))
        return answer

    engine.request = checked
    gateway = Gateway(template, engine)
    server = Server(gateway, ready_timeout=120)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    url = f"http://127.0.0.1:{sock.getsockname()[1]}"
    runner = uvicorn.Server(uvicorn.Config(server.app, log_level="warning"))
    task = asyncio.create_task(runner.serve(sockets=[sock]))
    try:
        async with asyncio.timeout(130):
            while not runner.started:
                if task.done():
                    task.result()
                    pytest.fail("the test gateway stopped before startup")
                await asyncio.sleep(0.05)
        async with httpx2.AsyncClient(base_url=url) as http:

            def client(sid):
                result = ChatCompletionsClient(
                    model=model,
                    base_url=f"{url}/sessions/{sid}/v1",
                    api_key="tokin",
                    max_tokens=512,
                    context_window_tokens=4096,
                    max_retries=0,
                    timeout=120,
                )
                clients.append(result)
                return result

            def verify(session):
                expected = Counter(
                    (
                        tuple(session.rollout(t.parent).token_ids + t.prompt.token_ids),
                        tuple(t.generation.token_ids),
                        tuple(np.array(t.generation.logprobs, dtype=np.float32)),
                    )
                    for t in session.turns
                )
                assert expected == Counter(
                    (tuple(ids), tuple(out), tuple(values)) for key, ids, out, values in trace if key == session.id
                )
                restored = Session.unpack(session.pack())
                for before, after in zip(session.rollouts, restored.rollouts, strict=True):
                    assert before.token_ids == after.token_ids and before.loss_mask == after.loss_mask
                    assert len(before.token_ids) == len(before.loss_mask) == len(before.logprobs)
                    assert sum(before.loss_mask) == sum(len(t.generation) for t in before.turns)
                    assert np.allclose(before.logprobs, after.logprobs)

            async def collect(sid):
                session = await Session.collect(http, sid)
                (tmp_path / f"{sid}.safetensors").write_bytes(session.pack())
                verify(session)
                return session

            yield SimpleNamespace(
                server=server,
                gateway=gateway,
                http=http,
                url=url,
                client=client,
                collect=collect,
                verify=verify,
                thinking=thinking,
            )
    finally:
        for client in clients:
            await client._client.close()
        runner.should_exit = True
        await asyncio.wait_for(task, 10)
        sock.close()
        await engine.client.aclose()
        (tmp_path / "trace.json").write_text(json.dumps(trace))


@pytest.mark.parametrize("live", [False, True], ids=["thinking-off", "thinking-on"], indirect=True)
async def test_stirrup_continues_and_branches(live):
    from stirrup.core.models import UserMessage, joined_text, reasoning_blocks

    sid = await Session.open(live.http, {"temperature": 0.0, "return_logprobs": True})
    client = live.client(sid)
    initial = UserMessage(content="What is 1 plus 1? Think briefly, then give the number.")
    first = await client.generate([initial], {})
    assert joined_text(first.blocks)
    if live.thinking:
        assert reasoning_blocks(first.blocks)
    again = UserMessage(content="What is 2 plus 2? Be brief.")
    second = await client.generate([initial, first, again], {})
    await client.generate([initial, first, UserMessage(content="What is 3 plus 3? Be brief.")], {})
    await client.generate([initial, first, again, second, UserMessage(content="What is 4 plus 4? Be brief.")], {})
    session = await live.collect(sid)
    assert [t.parent for t in session.turns] == [None, 0, 0, 1]


async def test_stirrup_compaction_starts_a_new_root(live):
    from stirrup import Agent
    from stirrup.core.models import UserMessage, joined_text

    sid = await Session.open(live.http, {"temperature": 0.0, "return_logprobs": True})
    client = live.client(sid)
    agent = Agent(client=client, name="compact-check", tools=[])
    initial = UserMessage(content="Remember the code BLUE. Say ready without calling tools.")
    first = await client.generate([initial], agent.finish_tools)
    assert joined_text(first.blocks)
    _, compacted = await agent.summarize_messages([initial, first], {})
    root = len(live.server.sessions[sid].turns)
    reply = await client.generate(compacted, agent.finish_tools)
    await client.generate([*compacted, reply, UserMessage(content="Say the code briefly.")], agent.finish_tools)
    session = await live.collect(sid)
    assert session.turns[1].parent == 0
    assert session.turns[root].parent is None
    assert session.turns[-1].parent == root


async def test_stirrup_parallel_subagents_keep_their_roots(live):
    from stirrup import Agent

    sid = await Session.open(live.http, {"temperature": 0.0, "return_logprobs": True})
    client = live.client(sid)
    tools = [Agent(client=client, name=f"child-{i}", tools=[], max_turns=3).to_tool() for i in range(2)]
    results = await asyncio.gather(
        *(
            tool.executor(tool.parameters(task=f"Call finish with reason 'completed child {i}' and paths=[]."))
            for i, tool in enumerate(tools)
        )
    )
    for result in results:
        assert result.success and result.metadata.message_history
        assert "<finished>True</finished>" in result.content
    session = await live.collect(sid)
    assert sum(t.parent is None for t in session.turns) == 2
    assert len(session.rollouts) == 2


async def test_stirrup_parent_continues_after_subagent(live):
    from stirrup import Agent, ToolResult
    from stirrup.tools.finish import SIMPLE_FINISH_TOOL

    sid = await Session.open(live.http, {"temperature": 0.0, "return_logprobs": True})
    client = live.client(sid)
    worker = Agent(client=client, name="worker", tools=[], max_turns=3).to_tool()
    execute, results = worker.executor, []

    async def tracked_worker(params):
        result = await execute(params)
        results.append(result)
        return result

    async def keep_running(params):
        return ToolResult(content="Report the worker result in another turn.", success=False)

    worker.executor = tracked_worker
    parent = Agent(
        client=client,
        name="parent",
        tools=[worker],
        max_turns=3,
        finish_tool=SIMPLE_FINISH_TOOL.model_copy(update={"executor": keep_running}),
    )
    await parent.run(
        "Call worker with task 'Call finish with reason ready and paths=[]' and input_files=[]. Report its result."
    )
    assert results
    assert all(r.success and r.metadata.message_history and "<finished>True</finished>" in r.content for r in results)
    session = await live.collect(sid)
    child_roots = [i for i, turn in enumerate(session.turns) if i and turn.parent is None]
    assert child_roots
    worker_calls = {
        (i, call["id"])
        for i, turn in enumerate(session.turns)
        if session.rollout(i).turns[0].id == session.turns[0].id
        for call in turn.messages[-1].get("tool_calls", [])
        if call["function"]["name"] == "worker"
    }
    assert any(
        i > child_roots[0] and (turn.parent, message["tool_call_id"]) in worker_calls
        for i, turn in enumerate(session.turns)
        for message in turn.messages
        if message["role"] == "tool"
    )


async def test_stirrup_images_are_refused_by_the_text_model(live):
    from conftest import image
    from openai import BadRequestError
    from stirrup.core.models import ImageContentBlock, UserMessage

    sid = await Session.open(live.http)
    block = ImageContentBlock(data=image(1, 1)["image_url"]["url"].split(",")[1])
    with pytest.raises(BadRequestError, match="renders no images"):
        await live.client(sid).generate([UserMessage(content=["What is this?", block])], {})
    session = await live.collect(sid)
    assert not session.turns


async def test_stateful_responses_are_refused_before_generation(live):
    sid = await Session.open(live.http)
    response = await live.http.post(
        f"/sessions/{sid}/v1/responses",
        json={
            "model": "policy",
            "input": [{"type": "message", "role": "user", "content": "hi"}],
            "previous_response_id": "resp_previous",
        },
    )
    assert response.status_code == 400 and response.json()["error"]["param"] == "previous_response_id"
    session = await live.collect(sid)
    assert not session.turns


@pytest.fixture
def example(live, monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("stirrup_example", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    client, add = module.ChatCompletionsClient, module.add
    module.add_results = []

    async def tracked_add(params):
        result = await add(params)
        module.add_results.append(result.content)
        return result

    monkeypatch.setattr(module, "add", tracked_add)
    monkeypatch.setattr(
        module, "ChatCompletionsClient", lambda **kwargs: client(**kwargs, kwargs={"temperature": 0.0}, max_retries=0)
    )
    output = tmp_path / "session.safetensors"
    argv = [
        str(EXAMPLE),
        "--base-url",
        live.url,
        "--model",
        "policy",
        "--context-window",
        "4096",
        "--output",
        str(output),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    return module, output, argv


async def test_stirrup_automatically_compacts(live):
    from stirrup import Agent, ToolResult
    from stirrup.core.models import SummaryMessage
    from stirrup.tools.finish import SIMPLE_FINISH_TOOL

    sid = await Session.open(live.http, {"temperature": 0.0, "return_logprobs": True})

    async def keep_running(params):
        return ToolResult(content="Verify the result in another turn before finishing.", success=False)

    agent = Agent(
        client=live.client(sid),
        name="auto-compact-check",
        max_turns=2,
        context_summarization_cutoff=0.0,
        finish_tool=SIMPLE_FINISH_TOOL.model_copy(update={"executor": keep_running}),
        tools=[],
    )
    _, history, _ = await agent.run("Say ready, then finish.")
    assert any(isinstance(message, SummaryMessage) for group in history for message in group)
    session = await live.collect(sid)
    assert sum(t.parent is None for t in session.turns) >= 2


@pytest.mark.parametrize(
    "failure", [None, "length", "engine", "turn-limit"], ids=["success", "length", "engine", "turn-limit"]
)
async def test_example_saves_recorded_runs(live, example, monkeypatch, failure):
    from openai import InternalServerError
    from stirrup import Agent, ToolResult
    from stirrup.core.exceptions import OutputTokenLimitError
    from stirrup.tools.finish import SIMPLE_FINISH_TOOL

    module, output, argv = example
    if failure is None:
        output.write_bytes(Session(id="previous-output").pack())
    error = None
    if failure == "length":
        argv.extend(["--max-tokens", "1"])
        error = OutputTokenLimitError
    elif failure == "engine":
        generate = live.gateway.engine.generate

        async def keep_running(params):
            return ToolResult(content="Verify the result in another turn before finishing.", success=False)

        async def fail_after_one(*args, **kwargs):
            if any(s.turns for s in live.server.sessions.values()):
                raise InferenceEngineError("injected engine failure")
            return await generate(*args, **kwargs)

        monkeypatch.setattr(live.gateway.engine, "generate", fail_after_one)
        monkeypatch.setattr(
            module,
            "Agent",
            lambda **kwargs: Agent(
                **kwargs, finish_tool=SIMPLE_FINISH_TOOL.model_copy(update={"executor": keep_running})
            ),
        )
        error = InternalServerError
    elif failure == "turn-limit":
        monkeypatch.setattr(module, "Agent", lambda **kwargs: Agent(**{**kwargs, "max_turns": 0}))
        error = RuntimeError
    if error is None:
        await module.main()
    else:
        with pytest.raises(error) as caught:
            await module.main()
        if failure == "engine":
            assert "injected engine failure" in str(caught.value)
    session = Session.unpack(output.read_bytes())
    live.verify(session)
    assert not live.server.sessions
    if failure == "length":
        assert session.turns[-1].generation.finish_reason is FinishReason.LENGTH
    elif failure == "engine":
        assert len(session.turns) == 1
    elif failure == "turn-limit":
        assert not session.turns
    else:
        assert session.id != "previous-output"
        assert any(call["function"]["name"] == "finish" for call in session.turns[-1].messages[-1]["tool_calls"])
        assert "5" in module.add_results


async def test_example_retains_session_when_saving_fails(live, example, tmp_path):
    from stirrup.core.exceptions import OutputTokenLimitError

    module, _, argv = example
    argv[argv.index("--output") + 1] = str(tmp_path)
    argv.extend(["--max-tokens", "1"])
    with pytest.raises(RuntimeError, match="no deletion was requested") as error:
        await module.main()
    (sid,) = live.server.sessions
    assert f"{live.url}/sessions/{sid}" in str(error.value)
    assert isinstance(error.value.__cause__, IsADirectoryError)
    assert isinstance(error.value.__cause__.__context__, OutputTokenLimitError)
    session = await live.collect(sid)
    assert session.turns[-1].generation.finish_reason is FinishReason.LENGTH


async def test_example_preserves_previous_output_on_partial_write(live, example, monkeypatch):
    import errno

    module, output, _ = example
    previous = Session(id="previous-output").pack()
    output.write_bytes(previous)

    def disk_full(path, payload):
        with path.open("wb") as stream:
            stream.write(payload[:32])
        raise OSError(errno.ENOSPC, "injected disk full after a partial write")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_bytes", disk_full)
        with pytest.raises(RuntimeError, match="no deletion was requested"):
            await module.main()
    assert output.read_bytes() == previous
    (sid,) = live.server.sessions
    session = await live.collect(sid)
    assert session.turns


async def test_example_reports_session_when_collection_is_cancelled(live, example, monkeypatch, capsys):
    module, output, _ = example
    collecting = asyncio.Event()

    async def stalled(*args, **kwargs):
        collecting.set()
        await asyncio.Event().wait()

    with monkeypatch.context() as patch:
        patch.setattr(httpx2.AsyncClient, "get", stalled)
        task = asyncio.create_task(module.main())
        try:
            await asyncio.wait_for(collecting.wait(), 120)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    (sid,) = live.server.sessions
    assert f"{live.url}/sessions/{sid}" in capsys.readouterr().out
    assert not output.exists()
    session = await live.collect(sid)
    assert session.turns


async def test_example_retains_session_when_download_is_invalid(live, example, monkeypatch):
    module, output, _ = example

    def invalid(cls, payload):
        raise ValueError("injected invalid payload")

    with monkeypatch.context() as patch:
        patch.setattr(Session, "unpack", classmethod(invalid))
        with pytest.raises(RuntimeError, match="no deletion was requested") as error:
            await module.main()
    (sid,) = live.server.sessions
    assert f"{live.url}/sessions/{sid}" in str(error.value) and not output.exists()
    await live.collect(sid)


async def test_example_keeps_saved_file_when_deletion_fails(live, example, monkeypatch):
    module, output, _ = example

    async def unavailable(*args, **kwargs):
        raise httpx2.ConnectError("injected deletion failure")

    with monkeypatch.context() as patch:
        patch.setattr(httpx2.AsyncClient, "delete", unavailable)
        with pytest.raises(httpx2.ConnectError, match="injected deletion failure"):
            await module.main()
    session = Session.unpack(output.read_bytes())
    live.verify(session)
    assert session.id in live.server.sessions
    await live.collect(session.id)


@pytest.mark.parametrize("max_tokens", [0, 4097])
async def test_example_refuses_invalid_budget_before_opening(live, example, max_tokens):
    module, _, argv = example
    argv.extend(["--max-tokens", str(max_tokens)])
    with pytest.raises(SystemExit) as error:
        await module.main()
    assert error.value.code == 2 and not live.server.sessions
