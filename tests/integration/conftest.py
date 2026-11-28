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
from tokin.server import Server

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

            def client(sid, *, max_retries=0):
                result = ChatCompletionsClient(
                    model=model,
                    base_url=f"{url}/sessions/{sid}/v1",
                    api_key="tokin",
                    max_tokens=512,
                    context_window_tokens=4096,
                    max_retries=max_retries,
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
