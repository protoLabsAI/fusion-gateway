"""Fusion provider — multi-sample fan-out + judged synthesis for LiteLLM.

A LiteLLM ``CustomLLM`` that turns one request into a *panel* of parallel
completions and then a single *judge* pass that synthesizes them into one
grounded answer. It is the self-hosted, evidence-backed cousin of OpenRouter's
Fusion: the gain is concentrated in the **synthesis over diverse reasoning
paths**, not in throwing many different models at every request — so the
default config (`self-moa`) samples one strong model N times rather than
mixing models. See README.md for the due-diligence behind that choice.

How it routes
-------------
The provider runs *inside* the LiteLLM proxy process. Every panel and judge
call is made back through the gateway's own OpenAI-compatible endpoint
(``FUSION_GATEWAY_BASE``, default ``http://localhost:4000/v1``) using the
master key. That means each sub-call still flows through the gateway's
model_list, fallbacks, cost-tracking, and response callbacks — exactly the
pattern protoBanana's chat agent already uses (``PROTOBANANA_AGENT_BASE``).

Registration (config.yaml)::

    litellm_settings:
      custom_provider_map:
        - {provider: "fusion", custom_handler: fusion_gateway.fusion_provider.handler}

    model_list:
      - model_name: protolabs/fusion
        litellm_params:
          model: fusion/self-moa
          api_base: http://localhost:4000/v1   # informational; provider reads env

The stem after ``fusion/`` selects a named config from ``CONFIGS`` below.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Iterator

import litellm
from litellm.types.utils import GenericStreamingChunk

try:  # CustomLLM landed in litellm ~1.42; the gateway runs a recent build.
    from litellm import CustomLLM
except ImportError:  # pragma: no cover - old/local litellm without the base class
    class CustomLLM:  # minimal shim so the module imports + unit-tests run anywhere
        pass

try:  # openai is already in the gateway image (protoBanana[agent] depends on it)
    from openai import AsyncOpenAI
except ImportError:  # pragma: no cover - exercised only in a stripped env
    AsyncOpenAI = None  # type: ignore[assignment]


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class FusionConfig:
    """One named fusion recipe.

    panel: list of (model, n_samples, temperature). Each entry is fanned out
        ``n_samples`` times in parallel. The default `self-moa` uses a single
        strong model sampled N times — the configuration the 2025/2026 MoA and
        self-consistency literature found wins on gain-per-cost.
    judge: model that reads every panel response and writes the final answer.
        Always called at temperature 0 for deterministic synthesis.
    """

    panel: list[tuple[str, int, float]]
    judge: str
    judge_temperature: float = 0.0
    # Surface the judge's structured analysis on the response's `reasoning`
    # field (OpenRouter convention; the gateway's thinking_normalizer passes
    # `reasoning` through untouched).
    expose_analysis: bool = True


# Named recipes. Keep panel/judge models pointed at REAL model groups — never
# at a fusion alias (see _assert_no_recursion). Tune these to your gateway.
CONFIGS: dict[str, FusionConfig] = {
    # Default: judged self-consistency on one strong local model. On a gateway
    # where `smart` has >1 replica, the 3 samples spread across replicas, so
    # wall-clock ≈ one panel call + one judge call, with zero extra VRAM.
    "self-moa": FusionConfig(
        panel=[("protolabs/smart", 3, 0.7)],
        judge="protolabs/smart",
    ),
    # Diverse panel — only ship this if your bench shows it beats self-moa.
    # Mixing in weaker models often *dilutes* quality (arXiv:2502.00674).
    "diverse": FusionConfig(
        panel=[
            ("protolabs/smart", 2, 0.7),
            ("deepseek-v4-pro", 1, 0.7),
        ],
        judge="deepseek-v4-pro",
    ),
}

DEFAULT_CONFIG = "self-moa"

# Names that must never appear in a panel/judge slot (recursion guard).
_FUSION_ALIASES = {"protolabs/fusion", "fusion"}


def _gateway_base() -> str:
    return os.environ.get("FUSION_GATEWAY_BASE", "http://localhost:4000/v1")


def _gateway_key() -> str:
    # Mirror protoBanana: the provider is a server-side caller, so it uses the
    # master key. FUSION_GATEWAY_KEY lets you override (e.g. a scoped virtual key).
    return os.environ.get("FUSION_GATEWAY_KEY") or os.environ.get("LITELLM_MASTER_KEY", "")


def _resolve_config(stem: str) -> FusionConfig:
    cfg = CONFIGS.get(stem or DEFAULT_CONFIG)
    if cfg is None:
        raise ValueError(
            f"Unknown fusion config '{stem}'. Known: {sorted(CONFIGS)}"
        )
    _assert_no_recursion(cfg)
    return cfg


def _assert_no_recursion(cfg: FusionConfig) -> None:
    used = {m for (m, _n, _t) in cfg.panel} | {cfg.judge}
    bad = used & _FUSION_ALIASES
    if bad:
        raise ValueError(
            f"Fusion config references a fusion alias {bad} — that would "
            "recurse. Point panel/judge at concrete model groups."
        )


# ─────────────────────────────────────────────────────────────────────────────
# Prompts
# ─────────────────────────────────────────────────────────────────────────────

_JUDGE_SYSTEM = """\
You are the judge in a multi-sample deliberation. Several candidate answers to \
the SAME user request are provided below, each produced independently. Your job:

1. Silently analyze the candidates: where do they agree (consensus), where do \
they contradict each other, what does only one of them get right (unique \
insight), and what does every candidate miss (blind spots)?
2. Then write a SINGLE best answer to the user's request, grounded in that \
analysis. Prefer claims supported by multiple candidates; incorporate correct \
unique insights; drop anything that looks like a hallucination unique to one \
candidate and unsupported elsewhere.

Write only the final answer to the user — do not mention the candidates, the \
deliberation, or that you are a judge. Match the format the user asked for.\
"""


def _judge_user_block(original_user: str, candidates: list[str]) -> str:
    parts = [f"## Original request\n\n{original_user}\n", "## Candidate answers\n"]
    for i, c in enumerate(candidates, 1):
        parts.append(f"### Candidate {i}\n\n{c}\n")
    parts.append(
        "## Your task\n\nSynthesize the single best final answer per your "
        "instructions."
    )
    return "\n".join(parts)


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                return content
            # multimodal content: concatenate text parts
            return " ".join(
                p.get("text", "")
                for p in content
                if isinstance(p, dict) and p.get("type") == "text"
            )
    return ""


# ─────────────────────────────────────────────────────────────────────────────
# Core
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class _Result:
    content: str
    analysis: str
    usage: dict[str, int] = field(default_factory=dict)


class FusionLLM(CustomLLM):
    """LiteLLM CustomLLM implementing panel fan-out + judged synthesis."""

    # -- sync entrypoints just drive the async ones ---------------------------
    def completion(self, *args, **kwargs):
        return asyncio.run(self.acompletion(*args, **kwargs))

    def streaming(self, *args, **kwargs) -> Iterator[GenericStreamingChunk]:
        resp = asyncio.run(self.acompletion(*args, **kwargs))
        yield _as_chunk(_content_of(resp))

    async def astreaming(self, *args, **kwargs) -> AsyncIterator[GenericStreamingChunk]:
        # Fusion can't truly stream — the judge needs the whole panel first.
        # Emulate by emitting the final answer as one terminal chunk.
        resp = await self.acompletion(*args, **kwargs)
        yield _as_chunk(_content_of(resp))

    async def acompletion(self, *args, **kwargs):
        stem: str = kwargs.get("model") or DEFAULT_CONFIG
        messages: list[dict[str, Any]] = kwargs.get("messages") or []
        model_response = kwargs.get("model_response")

        cfg = _resolve_config(stem)
        result = await self._run(cfg, messages, kwargs.get("optional_params") or {})

        return _fill_response(model_response, stem, result, cfg)

    async def _run(
        self, cfg: FusionConfig, messages: list[dict[str, Any]], optional_params: dict
    ) -> _Result:
        if AsyncOpenAI is None:
            raise RuntimeError("openai package is required for the fusion provider")

        client = AsyncOpenAI(base_url=_gateway_base(), api_key=_gateway_key())

        # forward sampling params the caller set, minus anything we own
        forward = {
            k: v
            for k, v in optional_params.items()
            if k in {"max_tokens", "max_completion_tokens", "top_p", "stop"}
        }

        # 1) Panel — fan out every (model, n, temp) sample in parallel.
        tasks: list[asyncio.Task] = []
        for model, n, temp in cfg.panel:
            for _ in range(n):
                tasks.append(
                    asyncio.create_task(
                        self._one(client, model, messages, temp, forward)
                    )
                )
        panel = await asyncio.gather(*tasks, return_exceptions=True)
        candidates = [c.content for c in panel if isinstance(c, _Result)]
        if not candidates:
            # every panel call failed — surface the first error
            err = next((p for p in panel if isinstance(p, BaseException)), None)
            raise RuntimeError(f"all fusion panel calls failed: {err}")

        panel_usage = _sum_usage(c for c in panel if isinstance(c, _Result))

        # Single candidate ⇒ nothing to synthesize; return it directly.
        if len(candidates) == 1:
            return _Result(candidates[0], analysis="", usage=panel_usage)

        # 2) Judge — temperature 0, grounded in the candidates.
        judge_messages = [
            {"role": "system", "content": _JUDGE_SYSTEM},
            {
                "role": "user",
                "content": _judge_user_block(_last_user_text(messages), candidates),
            },
        ]
        judged = await self._one(
            client, cfg.judge, judge_messages, cfg.judge_temperature, forward
        )

        total = _add_usage(panel_usage, judged.usage)
        analysis = (
            f"fused {len(candidates)} candidates via {cfg.judge} (judge T=0)"
            if cfg.expose_analysis
            else ""
        )
        return _Result(judged.content, analysis=analysis, usage=total)

    async def _one(
        self,
        client: "AsyncOpenAI",
        model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        forward: dict,
    ) -> _Result:
        resp = await client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            # tag sub-calls so they're traceable + a belt-and-suspenders
            # recursion signal in logs.
            extra_headers={"x-fusion-subcall": "1"},
            **forward,
        )
        usage = {}
        if resp.usage:
            usage = {
                "prompt_tokens": resp.usage.prompt_tokens,
                "completion_tokens": resp.usage.completion_tokens,
                "total_tokens": resp.usage.total_tokens,
            }
        return _Result(resp.choices[0].message.content or "", analysis="", usage=usage)


# ─────────────────────────────────────────────────────────────────────────────
# Response plumbing
# ─────────────────────────────────────────────────────────────────────────────


def _fill_response(model_response, stem: str, result: _Result, cfg: FusionConfig):
    """Populate the litellm ModelResponse litellm handed us."""
    model_response.choices[0].message.content = result.content
    model_response.choices[0].finish_reason = "stop"
    model_response.model = f"fusion/{stem}"
    if result.usage:
        model_response.usage.prompt_tokens = result.usage.get("prompt_tokens", 0)
        model_response.usage.completion_tokens = result.usage.get("completion_tokens", 0)
        model_response.usage.total_tokens = result.usage.get("total_tokens", 0)
    if cfg.expose_analysis and result.analysis:
        # OpenRouter convention; passed through by the gateway's normalizer.
        try:
            model_response.choices[0].message.reasoning = result.analysis  # type: ignore[attr-defined]
        except Exception:  # pragma: no cover - field may be immutable in old litellm
            pass
    return model_response


def _content_of(model_response) -> str:
    return model_response.choices[0].message.content or ""


def _as_chunk(text: str) -> GenericStreamingChunk:
    return {
        "finish_reason": "stop",
        "index": 0,
        "is_finished": True,
        "text": text,
        "tool_use": None,
        "usage": {"completion_tokens": 0, "prompt_tokens": 0, "total_tokens": 0},
    }


def _sum_usage(results: Iterator[_Result]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in results:
        out = _add_usage(out, r.usage)
    return out


def _add_usage(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    keys = set(a) | set(b)
    return {k: a.get(k, 0) + b.get(k, 0) for k in keys}


# The instance referenced by config.yaml: custom_handler: ...fusion_provider.handler
handler = FusionLLM()
