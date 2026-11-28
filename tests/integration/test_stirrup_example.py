import asyncio
from pathlib import Path

import httpx2
import pytest

from tokin import Session
from tokin.inference_engines import InferenceEngineError
from tokin.rollout import FinishReason

pytestmark = [pytest.mark.integration, pytest.mark.timeout(240)]


async def test_example_cancellation_before_recording_preserves_completed_turn(live, example, monkeypatch):
    from stirrup import Agent, ToolResult
    from stirrup.tools.finish import SIMPLE_FINISH_TOOL

    module, output, _ = example
    generate = live.gateway.engine.generate
    ready, cancelled, state = asyncio.Event(), asyncio.Event(), {}

    async def keep_running(params):
        return ToolResult(content="Verify the result in another turn.", success=False)

    monkeypatch.setattr(
        module,
        "Agent",
        lambda **kwargs: Agent(**kwargs, finish_tool=SIMPLE_FINISH_TOOL.model_copy(update={"executor": keep_running})),
    )

    async def before_record(ids, params, images=()):
        sid = params["session_id"]
        if live.server.sessions[sid].turns:
            state["snapshot"] = Session.unpack((await live.http.get(f"/sessions/{sid}")).raise_for_status().content)
            live.verify(state["snapshot"])
            state["uncommitted"] = await generate(ids, params, images)
            ready.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise
        return await generate(ids, params, images)

    monkeypatch.setattr(live.gateway.engine, "generate", before_record)
    task = asyncio.create_task(module.main())
    try:
        await asyncio.wait_for(ready.wait(), 120)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    await asyncio.wait_for(cancelled.wait(), 10)
    assert state["uncommitted"].token_ids
    saved = Session.unpack(output.read_bytes())
    assert saved == state["snapshot"] and len(saved.turns) == 1
    assert saved.id not in live.server.sessions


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

    async def keep_running(params):
        return ToolResult(content="Verify the result in another turn before finishing.", success=False)

    if failure == "length":
        argv.extend(["--max-tokens", "1"])
        error = OutputTokenLimitError
    elif failure == "engine":
        generate = live.gateway.engine.generate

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
        monkeypatch.setattr(
            module,
            "Agent",
            lambda **kwargs: Agent(
                **{
                    **kwargs,
                    "max_turns": 2,
                    "finish_tool": SIMPLE_FINISH_TOOL.model_copy(update={"executor": keep_running}),
                }
            ),
        )
        error = RuntimeError
    if error is None:
        await module.main()
    else:
        with pytest.raises(error) as caught:
            await module.main()
        if failure == "engine":
            assert "injected engine failure" in str(caught.value)
        elif failure == "turn-limit":
            assert "turn limit" in str(caught.value)
    session = Session.unpack(output.read_bytes())
    live.verify(session)
    assert not live.server.sessions
    if failure == "length":
        assert session.turns[-1].generation.finish_reason is FinishReason.LENGTH
    elif failure == "engine":
        assert len(session.turns) == 1
    elif failure == "turn-limit":
        assert len(session.turns) == 2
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
async def test_example_refuses_invalid_budget_before_opening(live, example, max_tokens, monkeypatch):
    from unittest.mock import AsyncMock

    module, _, argv = example
    opened = AsyncMock(wraps=Session.open)
    monkeypatch.setattr(Session, "open", opened)
    argv.extend(["--max-tokens", str(max_tokens)])
    with pytest.raises(SystemExit) as error:
        await module.main()
    assert error.value.code == 2 and not live.server.sessions
    opened.assert_not_awaited()
