"""Run the pinned Pi CLI with Inspect's model and preview bridges."""
import json

from inspect_ai.agent import Agent, AgentState, BridgedToolsSpec, agent, sandbox_agent_bridge
from inspect_ai.model import GenerateFilter
from inspect_ai.tool import Tool
from inspect_ai.util import sandbox
from inspect_ai.util._sandbox import ExecRemoteAwaitableOptions
from inspect_swe._util.mcp_ready import wait_for_mcp_endpoints
from inspect_swe._util.messages import build_user_prompt


@agent
def pi_artist(preview: Tool, generate_filter: GenerateFilter, budget_prompt: str | None) -> Agent:
    async def run(state: AgentState) -> AgentState:
        async with sandbox_agent_bridge(
            state, model="inspect", port=3001, filter=generate_filter,
            bridged_tools=[BridgedToolsSpec(name="tools", tools=[preview])],
        ) as bridge:
            box = sandbox()
            configs = list(bridge.mcp_server_configs)
            await wait_for_mcp_endpoints(configs, bridge, sandbox=None, timeout=60, required=True)
            (server,) = configs
            directory = "/home/artsy/.pi/agent"
            await box.exec(["mkdir", "-p", directory])
            # The free endpoint can queue requests beyond Pi's five-minute default.
            await box.write_file(directory + "/settings.json", json.dumps({"httpIdleTimeoutMs": 900_000}))
            await box.write_file(directory + "/mcp.json", json.dumps({"mcpServers": {"tools": {
                "url": server.url, "headers": server.headers or {}, "exposure": "direct",
            }}}))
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
