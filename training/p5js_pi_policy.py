"""Run Pi's Inspect artist calls through the native Inkling rollout sampler."""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Literal

from inspect_ai.model import (
    ChatCompletionChoice, ChatMessage, ChatMessageAssistant, ChatMessageTool,
    ContentImage, ContentReasoning, ContentText, GenerateConfig, Model, ModelAPI,
    ModelOutput, ModelUsage, modelapi,
)
from inspect_ai.solver._task_state import sample_state
from inspect_ai.tool import ToolCall, ToolChoice, ToolInfo
import tinker
from tinker_cookbook.renderers import Message, ToolCall as NativeToolCall

from training.p5js_grpo import validate_logprobs


POLICY_CONTEXT = 65_536
POLICY_MAX_TOKENS = 32_768
POLICY_EFFORT = 0.3
POLICY_TEMPERATURE = 1.0


@dataclass(frozen=True)
class PolicyCall:
    """The exact sampler request and output needed to train one artist turn."""

    prompt: tinker.ModelInput
    tokens: tuple[int, ...]
    logprobs: tuple[float, ...]


def _native_message(message: ChatMessage) -> Message:
    parts = []
    for part in message.content_list:
        if isinstance(part, ContentText):
            parts.append({"type": "text", "text": part.text})
        elif isinstance(part, ContentReasoning):
            parts.append({"type": "thinking", "thinking": part.reasoning})
        elif isinstance(part, ContentImage) and part.image.startswith("data:image/"):
            parts.append({"type": "image", "image": part.image})
        else:
            raise ValueError(f"Inkling Pi requires text, reasoning, or an inline image, got {part.type}")
    native = Message(role=message.role, content=parts)
    if isinstance(message, ChatMessageAssistant) and message.tool_calls:
        native["tool_calls"] = [
            NativeToolCall(id=call.id, function=NativeToolCall.FunctionBody(
                name=call.function, arguments=json.dumps(call.arguments),
            ))
            for call in message.tool_calls
        ]
    if isinstance(message, ChatMessageTool):
        if message.tool_call_id:
            native["tool_call_id"] = message.tool_call_id
        if message.function:
            native["name"] = message.function
        if message.error is not None:
            parts.append({"type": "text", "text": message.error.message})
    return native


@modelapi("inkling-pi")
class PiPolicyAPI(ModelAPI):
    def __init__(self, model_name, sampler, renderer, captures, temperature):
        super().__init__(model_name)
        self.sampler = sampler
        self.renderer = renderer
        self.captures = captures
        self.temperature = temperature
        self.turns: dict[str, int] = {}
        self.stop, = renderer.get_stop_sequences()

    def max_tokens(self) -> int:
        return POLICY_MAX_TOKENS

    def auto_reasoning_history(self) -> Literal["all"]:
        return "all"

    def tool_result_images(self) -> bool:
        return True

    def _prompt(self, messages: list[ChatMessage], tools: list[ToolInfo]) -> tinker.ModelInput:
        native = [_native_message(message) for message in messages]
        # The native renderer expects tool declarations after the leading system instructions.
        head = next((i for i, message in enumerate(native) if message["role"] != "system"), len(native))
        declarations = self.renderer.create_conversation_prefix_with_tools([
            {"name": tool.name, "description": tool.description,
             "parameters": tool.parameters.model_dump(mode="json", by_alias=True, exclude_none=True)}
            for tool in tools
        ])
        return self.renderer.build_generation_prompt(
            native[:head] + declarations + native[head:], effort=POLICY_EFFORT,
        )

    def _parse(self, tokens: list[int], truncated: bool) -> Message | None:
        if not tokens or tokens == [self.stop]:
            return None
        parsed, termination = self.renderer.parse_response(tokens)
        if termination.is_clean:
            return parsed
        # The hosted sampler can omit the stop token. Recover complete native messages.
        parsed, termination = self.renderer.parse_response([*tokens, self.stop])
        if termination.is_clean:
            return parsed
        if not truncated:
            return None
        # A length boundary can cut the final message body. Recover text without executing tools
        # from the incomplete response. If the body cannot parse, keep the leading framed text.
        end = self.renderer.tokenizer.tml_tokenizer.encode_special("end_message")
        last_frame = next((i for i in range(len(tokens), 0, -1) if tokens[i - 1] == end), 0)
        for prefix in ([*tokens, end], tokens[:last_frame]):
            if prefix:
                parsed, termination = self.renderer.parse_response([*prefix, self.stop])
                if termination.is_clean:
                    return Message(role="assistant", content=parsed["content"])
        return None

    def _assistant(self, tokens: list[int], turn: int, truncated: bool) -> ChatMessageAssistant:
        parsed = self._parse(tokens, truncated)
        if parsed is None:
            return ChatMessageAssistant(content="", model=self.model_name, source="generate")

        native_content = parsed["content"]
        if isinstance(native_content, str):
            content = native_content
        else:
            content = [
                ContentReasoning(reasoning=part["thinking"]) if part["type"] == "thinking"
                else ContentText(text=part["text"])
                for part in native_content
            ]
        # Inkling starts numbering calls at zero in each response. Pi keeps a conversation history.
        tool_calls = []
        for index, call in enumerate(parsed.get("tool_calls", [])):
            try:
                arguments = json.loads(call.function.arguments)
            except (json.JSONDecodeError, TypeError):
                arguments = None
            if not isinstance(arguments, dict):
                # A malformed native action batch cannot be passed to the tool runner.
                tool_calls.clear()
                break
            tool_calls.append(ToolCall(id=f"call_{turn}_{index}", function=call.function.name,
                                       arguments=arguments))
        return ChatMessageAssistant(content=content, tool_calls=tool_calls or None,
                                    model=self.model_name, source="generate")

    async def generate(
        self, input: list[ChatMessage], tools: list[ToolInfo], tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:
        state = sample_state()
        if state is None:
            raise ValueError("Inkling Pi sampling requires an active Inspect sample")
        rollout_id = state.metadata.get("rollout_id")
        if not isinstance(rollout_id, str) or (
            self.captures is not None and rollout_id not in self.captures
        ):
            raise ValueError("Inspect sample has no registered Inkling Pi rollout ID")
        calls = self.captures[rollout_id] if self.captures is not None else None
        turn = len(calls) if calls is not None else self.turns.get(rollout_id, 0)
        seed = state.metadata.get("sampling_seed", config.seed)
        if seed is not None:
            digest = sha256(f"{seed}:{turn}".encode()).digest()
            seed = int.from_bytes(digest[:4], "big") % (2**31)

        prompt = self._prompt(input, tools)
        # Reference scoring adds a one-token sampling request after prompt + completion.
        capacity = POLICY_CONTEXT - prompt.length - 1
        if capacity < 1:
            return ModelOutput.from_content(self.model_name, "", stop_reason="model_length")
        cap = min(config.max_tokens or POLICY_MAX_TOKENS, capacity)
        params = tinker.SamplingParams(
            max_tokens=cap, stop=[self.stop], seed=seed,
            temperature=self.temperature,
            top_p=1.0 if config.top_p is None else config.top_p,
            top_k=-1 if config.top_k is None else config.top_k,
        )
        response = await self.sampler.sample(prompt, 1, params)
        sequence, = response.sequences
        tokens, logprobs = tuple(sequence.tokens), tuple(sequence.logprobs or ())
        if calls is not None:
            validate_logprobs(logprobs, len(tokens))
            calls.append(PolicyCall(prompt=prompt, tokens=tokens, logprobs=logprobs))
        else:
            self.turns[rollout_id] = turn + 1

        truncated = sequence.stop_reason == "length"
        message = self._assistant(sequence.tokens, turn, truncated)
        stop_reason = "tool_calls" if message.tool_calls else "max_tokens" if truncated else "stop"
        return ModelOutput(
            model=self.model_name,
            choices=[ChatCompletionChoice(message=message, stop_reason=stop_reason)],
            usage=ModelUsage(input_tokens=prompt.length, output_tokens=len(tokens),
                             total_tokens=prompt.length + len(tokens)),
        )


def make_pi_policy(
    sampler, renderer, captures: Mapping[str, list[PolicyCall]] | None, *,
    model_name: str = "inkling-pi-policy", temperature: float = POLICY_TEMPERATURE,
) -> Model:
    """Bind a sampler snapshot, optionally retaining native requests for training."""
    return Model(PiPolicyAPI(model_name, sampler, renderer, captures, temperature), GenerateConfig(cache=False))
