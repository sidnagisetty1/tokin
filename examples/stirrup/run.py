import argparse
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx2
from pydantic import BaseModel
from stirrup import Agent, Tool, ToolResult
from stirrup.clients.chat_completions_client import ChatCompletionsClient

from tokin import Session


class AddParams(BaseModel):
    a: int
    b: int


async def add(params: AddParams) -> ToolResult[None]:
    return ToolResult(content=str(params.a + params.b))


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stirrup through tokin and collect its sampled tokens.")
    parser.add_argument("task", nargs="?", default="Use add to add 2 and 3, then finish with the result.")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--context-window", type=int, required=True)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--output", type=Path, default=Path("stirrup-session.safetensors"))
    args = parser.parse_args()
    if not 0 < args.max_tokens <= args.context_window:
        parser.error("--max-tokens must be positive and no greater than --context-window")
    async with httpx2.AsyncClient(base_url=args.base_url) as http:
        sid = await Session.open(http, {"return_logprobs": True})
        try:
            print(f"Session: {args.base_url.rstrip('/')}/sessions/{sid}", flush=True)
            client = ChatCompletionsClient(
                model=args.model,
                max_tokens=args.max_tokens,
                context_window_tokens=args.context_window,
                base_url=f"{args.base_url.rstrip('/')}/sessions/{sid}/v1",
                api_key="tokin",
            )
            # Stirrup 0.2.2 has no public close method; its OpenAI client owns the connections.
            async with client._client:
                agent = Agent(
                    client=client,
                    name="tokin-stirrup",
                    max_turns=5,
                    tools=[Tool(name="add", description="Add two integers.", parameters=AddParams, executor=add)],
                )
                finish, _, _ = await agent.run(args.task)
        finally:
            url = f"/sessions/{sid}"
            try:
                payload = (await http.get(url)).raise_for_status().content
                session = Session.unpack(payload)
                with TemporaryDirectory(dir=args.output.parent, prefix=".tokin-") as directory:
                    staged = Path(directory) / args.output.name
                    staged.touch(mode=0o600)
                    staged.write_bytes(payload)
                    staged.replace(args.output)
            except Exception as exc:
                raise RuntimeError(
                    f"Could not save session {sid}; no deletion was requested. "
                    f"Recover it at {args.base_url.rstrip('/')}{url}"
                ) from exc
            (await http.delete(url)).raise_for_status()
            print(f"Saved {len(session.turns)} turns and {len(session.rollouts)} rollouts to {args.output}")
        if finish is None:
            raise RuntimeError("Stirrup reached its turn limit without finishing; its session was saved.")
        print(finish.reason)


if __name__ == "__main__":
    asyncio.run(main())
