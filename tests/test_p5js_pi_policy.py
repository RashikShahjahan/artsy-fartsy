"""Exercise Pi's OpenAI wire format against the native rollout adapter offline."""

import base64
from importlib.metadata import version
from importlib.util import find_spec
from io import BytesIO
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

if find_spec("inspect_ai") is None:
    raise unittest.SkipTest("Requires the Inkling training environment with the pi extra")

from inspect_ai.agent import AgentState
from inspect_ai.agent._bridge.completions import inspect_completions_api_request
from inspect_ai.agent._bridge.types import AgentBridge
from inspect_ai.model import ChatMessageUser, GenerateConfig
from packaging.version import Version
from PIL import Image
import tinker
from tinker_cookbook.renderers import ToolCall

from training.p5js_cookbook import make_policy_renderer
from training.p5js_pi_policy import POLICY_CONTEXT, POLICY_EFFORT, make_pi_policy


class PiPolicyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.captures = {"episode-a": [], "episode-b": []}
        state = SimpleNamespace(metadata={"rollout_id": "episode-a", "sampling_seed": 123})
        sample = patch("training.p5js_pi_policy.sample_state", return_value=state)
        sample.start()
        self.addCleanup(sample.stop)

    @unittest.skipUnless(Version(version("tinker-cookbook")) >= Version("0.7.1"),
                         "Requires the pinned native Inkling training environment")
    async def test_native_read_png_reaches_the_sampler_and_captures_behavior(self):
        renderer = make_policy_renderer()
        stop, = renderer.get_stop_sequences()
        prefix = [{"role": "user", "content": "Render the drawing."}]
        prefill = renderer.build_generation_prompt(prefix, effort=POLICY_EFFORT)
        continuation = renderer.build_generation_prompt(prefix + [{
            "role": "assistant", "content": [
                {"type": "thinking", "thinking": "Read the frame."},
                {"type": "text", "text": "Check the composition."},
            ],
            "tool_calls": [ToolCall(id="read", function=ToolCall.FunctionBody(
                name="read", arguments='{"path":"frame.png"}',
            ))],
        }], effort=POLICY_EFFORT)
        native = continuation.to_ints()[prefill.length:]
        tokens = native[:native.index(stop)]
        logprobs = [-0.25] * len(tokens)
        sequence = SimpleNamespace(tokens=tokens, logprobs=logprobs, stop_reason="stop")
        sampler = SimpleNamespace(sample=AsyncMock(return_value=SimpleNamespace(sequences=[sequence])))
        policy = make_pi_policy(sampler, renderer, self.captures)
        bridge = AgentBridge(AgentState(messages=[]), model_aliases={"inspect": policy})
        request = {"model": "inspect", "messages": [
            {"role": "system", "content": "Use your tools."},
            {"role": "user", "content": "Draw art."},
        ], "tools": [{"type": "function", "function": {
            "name": "read", "description": "Read a file", "parameters": {"type": "object", "properties": {
                "path": {"type": "string"},
            }, "required": ["path"]},
        }}]}
        response = await inspect_completions_api_request(request, None, bridge)
        first = response.choices[0]
        self.assertEqual(first.finish_reason, "tool_calls")
        self.assertIn("Read the frame.", first.message.content)
        call, = first.message.tool_calls
        self.assertEqual(call.function.name, "read")
        self.assertEqual(response.usage.completion_tokens, len(tokens))
        image = BytesIO()
        Image.new("RGB", (32, 32), "red").save(image, format="PNG")
        image_url = "data:image/png;base64," + base64.b64encode(image.getvalue()).decode()
        request["messages"].extend([first.message.model_dump(exclude_none=True), {
            "role": "tool", "tool_call_id": call.id,
            "content": [{"type": "text", "text": "Read image file [image/png]"},
                        {"type": "image_url", "image_url": {"url": image_url}}],
        }])
        sequence.stop_reason = "length"  # A complete tool message with only the stop token missing.
        response = await inspect_completions_api_request(request, None, bridge)
        self.assertEqual(response.choices[0].finish_reason, "tool_calls")
        self.assertNotEqual(response.choices[0].message.tool_calls[0].id, call.id)
        first_call, second_call = self.captures["episode-a"]
        self.assertEqual(self.captures["episode-b"], [])
        self.assertEqual(second_call.tokens, tuple(tokens))
        self.assertEqual(second_call.logprobs, tuple(logprobs))
        self.assertTrue(any(isinstance(chunk, tinker.types.ImageChunk) for chunk in second_call.prompt.chunks))
        rendered_text = "".join(renderer.tokenizer.decode(chunk.tokens) for chunk in second_call.prompt.chunks
                                if isinstance(chunk, tinker.EncodedTextChunk))
        self.assertIn("Read the frame.", rendered_text)
        self.assertIn("Read image file", rendered_text)
        self.assertIs(first_call.prompt, sampler.sample.await_args_list[0].args[0])
        self.assertIs(second_call.prompt, sampler.sample.await_args_list[1].args[0])
        first_params, second_params = (entry.args[2] for entry in sampler.sample.await_args_list)
        self.assertNotEqual(first_params.seed, second_params.seed)

        sequence.tokens = tokens[:-3]  # Break the tool arguments and leave the prior text intact.
        sequence.logprobs = logprobs[:-3]
        response = await inspect_completions_api_request(request, None, bridge)
        self.assertEqual(response.choices[0].finish_reason, "length")
        self.assertIn("Check the composition.", response.choices[0].message.content)
        self.assertIsNone(response.choices[0].message.tool_calls)

    async def test_reserves_context_space_and_rejects_missing_logprobs(self):
        prompt = SimpleNamespace(length=POLICY_CONTEXT - 3)
        renderer = SimpleNamespace(get_stop_sequences=lambda: [42],
                                   create_conversation_prefix_with_tools=lambda tools: [],
                                   build_generation_prompt=Mock(return_value=prompt))
        sequence = SimpleNamespace(tokens=[11], logprobs=None, stop_reason="length")
        sampler = SimpleNamespace(sample=AsyncMock(return_value=SimpleNamespace(sequences=[sequence])))
        policy = make_pi_policy(sampler, renderer, self.captures)

        with self.assertRaisesRegex(ValueError, "invalid log probabilities"):
            await policy.api.generate([ChatMessageUser(content="Draw art.")], [], "none",
                                      GenerateConfig(max_tokens=100, temperature=0.95))
        params = sampler.sample.await_args.args[2]
        self.assertEqual(params.max_tokens, 2)
        self.assertEqual(params.temperature, 1.0)
        self.assertEqual(renderer.build_generation_prompt.call_args.kwargs["effort"], 0.3)
        self.assertEqual(self.captures["episode-a"], [])

    async def test_eval_does_not_capture_prompts_and_preserves_turn_seed_schedule(self):
        prompt = SimpleNamespace(length=15)
        renderer = SimpleNamespace(
            get_stop_sequences=lambda: [42],
            create_conversation_prefix_with_tools=lambda tools: [],
            build_generation_prompt=Mock(return_value=prompt),
        )
        sequence = SimpleNamespace(tokens=[42], logprobs=[-0.25], stop_reason="stop")
        sampler = SimpleNamespace(sample=AsyncMock(return_value=SimpleNamespace(sequences=[sequence])))
        train = make_pi_policy(sampler, renderer, self.captures)
        evaluate = make_pi_policy(sampler, renderer, None, temperature=0.7)
        for policy in (train, evaluate):
            for _ in range(2):
                await policy.api.generate([ChatMessageUser(content="Draw art.")], [],
                                          "none", GenerateConfig(max_tokens=100))
        params = [call.args[2] for call in sampler.sample.await_args_list]
        self.assertEqual([p.temperature for p in params], [1, 1, 0.7, 0.7])
        self.assertEqual([p.seed for p in params[:2]], [p.seed for p in params[2:]])
        self.assertNotEqual(params[0].seed, params[1].seed)
        self.assertIsNone(evaluate.api.captures)
        self.assertEqual(evaluate.api.turns, {"episode-a": 2})

    def test_malformed_native_tool_arguments_invalidate_the_action_batch(self):
        renderer = SimpleNamespace(get_stop_sequences=lambda: [42])
        policy = make_pi_policy(None, renderer, self.captures)
        valid = ToolCall(id="1", function=ToolCall.FunctionBody(name="write", arguments='{"path":"sketch.js"}'))
        for malformed in ('{"path":', '["sketch.js"]', "null"):
            bad = ToolCall(id="2", function=ToolCall.FunctionBody(name="write", arguments=malformed))
            with self.subTest(arguments=malformed), patch.object(policy.api, "_parse", return_value={
                "role": "assistant", "content": "Finished", "tool_calls": [valid, bad],
            }):
                assistant = policy.api._assistant([11], 0, False)
                self.assertEqual(assistant.content, "Finished")
                self.assertIsNone(assistant.tool_calls)
