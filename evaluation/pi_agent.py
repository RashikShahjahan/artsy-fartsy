"""Run the pinned Pi CLI with its native tools and Inspect's model bridge."""
import json

from inspect_ai.agent import Agent, AgentState, agent, sandbox_agent_bridge
from inspect_ai.model import GenerateFilter
from inspect_ai.util import sandbox
from inspect_ai.util._sandbox import ExecRemoteAwaitableOptions
from inspect_swe._util.messages import build_user_prompt


@agent
def pi_artist(generate_filter: GenerateFilter, budget_prompt: str | None) -> Agent:
    async def run(state: AgentState) -> AgentState:
        async with sandbox_agent_bridge(state, model="inspect", port=3001, filter=generate_filter) as bridge:
            box = sandbox()
            directory = "/home/artsy/.pi/agent"
            await box.exec(["mkdir", "-p", directory])
            # The free endpoint can queue requests beyond Pi's five-minute default.
            await box.write_file(directory + "/settings.json", json.dumps({"httpIdleTimeoutMs": 900_000}))
            await box.write_file(directory + "/models.json", json.dumps({"providers": {"benchmark": {
                "baseUrl": f"http://127.0.0.1:{bridge.port}/v1",
                "api": "openai-completions", "apiKey": "sk-none",
                "models": [{"id": "inspect", "name": "Inspect artist", "reasoning": True,
                            "input": ["text", "image"], "contextWindow": 65536, "maxTokens": 32768}],
            }}}))
            prompt, _ = build_user_prompt(state.messages)
            if budget_prompt:
                prompt = f"{budget_prompt}\n\n{prompt}"
            command = ["pi", "--offline", "--print", "--no-session", "--no-approve",
                       "--model", "benchmark/inspect", "--thinking", "low"]
            result = await box.exec_remote(
                cmd=command, options=ExecRemoteAwaitableOptions(
                    input=prompt, cwd="/home/artsy", concurrency=False,
                ), stream=False,
            )
            if not result.success:
                raise RuntimeError(f"Pi exited {result.returncode}: {result.stderr[-2000:]} {result.stdout[-500:]}")
        return bridge.state
    return run
