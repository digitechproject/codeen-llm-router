"""
Tests for ``_filter_params_to_acceptable`` (OpenAI provider whitelist).

Regression test: the whitelist previously omitted standard OpenAI sampling
parameters (``temperature``, ``top_p``, ``max_tokens``, ...), so they were
*silently dropped* from payloads forwarded to OpenAI-compatible providers —
changing the semantics of the request in a transparent proxy.
"""

from __future__ import annotations

import os

os.environ.setdefault("LLM_ROUTER_MINIMUM", "1")
os.environ.setdefault("LLM_ROUTER_AUTH_ENABLED", "0")

import pytest

from llm_router_api.core.api_types.openai import OPENAI_ACCEPTABLE_PARAMS
from llm_router_api.endpoints.endpoint_i import EndpointWithHttpRequestI

# Parameters that must survive the filter for openai-typed providers.
MUST_PASSTHROUGH = [
    "model",
    "messages",
    "stream",
    "temperature",
    "top_p",
    "max_tokens",
    "n",
    "stop",
    "presence_penalty",
    "frequency_penalty",
    "response_format",
    "seed",
    "logprobs",
    "top_logprobs",
    "logit_bias",
    "user",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "stream_options",
]


class TestOpenaiParamWhitelist:
    """Whitelist completeness and filter behavior."""

    def test_sampling_params_are_whitelisted(self):
        for param in MUST_PASSTHROUGH:
            assert param in OPENAI_ACCEPTABLE_PARAMS, (
                f"parameter '{param}' missing from OPENAI_ACCEPTABLE_PARAMS — "
                "it would be silently dropped from openai-typed payloads"
            )

    def test_filter_keeps_sampling_params(self):
        params = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
            "temperature": 0.2,
            "top_p": 0.9,
            "max_tokens": 512,
            "n": 1,
            "stop": ["\n"],
            "presence_penalty": 0.1,
            "frequency_penalty": 0.0,
            "response_format": {"type": "json_object"},
            "seed": 42,
            "logprobs": True,
            "top_logprobs": 5,
            "logit_bias": {"50256": -100},
            "user": "tester",
            "internal_debug_flag": True,  # not in the whitelist — must drop
        }

        filtered = EndpointWithHttpRequestI._filter_params_to_acceptable(
            api_type="openai", params=params
        )

        for key in MUST_PASSTHROUGH:
            if key in params:
                assert filtered.get(key) == params[key], f"'{key}' lost or altered"
        assert "internal_debug_flag" not in filtered

    def test_filter_does_not_mutate_input(self):
        params = {"model": "m", "temperature": 0.5, "unknown": 1}
        snapshot = dict(params)
        EndpointWithHttpRequestI._filter_params_to_acceptable(
            api_type="openai", params=params
        )
        assert params == snapshot

    def test_unsupported_api_type_raises(self):
        with pytest.raises(ValueError):
            EndpointWithHttpRequestI._filter_params_to_acceptable(
                api_type="nope", params={"model": "m"}
            )

    def test_non_positive_max_tokens_dropped(self):
        """``max_tokens: -1`` ("no limit") must be dropped — providers like
        Google reject non‑positive values with HTTP 400."""
        params = {
            "model": "gemini",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": -1,
            "max_completion_tokens": 0,
        }
        filtered = EndpointWithHttpRequestI._filter_params_to_acceptable(
            api_type="openai", params=params
        )
        assert "max_tokens" not in filtered
        assert "max_completion_tokens" not in filtered

    def test_positive_max_tokens_kept(self):
        params = {"model": "m", "max_tokens": 1, "max_completion_tokens": 256}
        filtered = EndpointWithHttpRequestI._filter_params_to_acceptable(
            api_type="openai", params=params
        )
        assert filtered["max_tokens"] == 1
        assert filtered["max_completion_tokens"] == 256

    def test_prepare_params_strips_tool_choice_when_tool_calling_disabled(self):
        from llm_router_api.core.model_handler import ApiModel

        provider = ApiModel(
            id="p1",
            name="m1",
            api_host="http://localhost:8001",
            api_type="vllm",
            api_token="",
            input_size=4096,
            tool_calling=False,
        )
        params = {
            "model": "m1",
            "tools": [{"type": "function", "function": {"name": "f"}}],
            "tool_choice": "auto",
            "parallel_tool_calls": True,
        }
        out = EndpointWithHttpRequestI._prepare_params_for_provider(params, provider)
        assert "tools" not in out
        assert "tool_choice" not in out
        assert "parallel_tool_calls" not in out

    def test_prepare_params_keeps_tools_when_tool_calling_enabled(self):
        from llm_router_api.core.model_handler import ApiModel

        provider = ApiModel(
            id="p1",
            name="m1",
            api_host="http://localhost:8001",
            api_type="vllm",
            api_token="",
            input_size=4096,
            tool_calling=True,
        )
        params = {
            "model": "m1",
            "tools": [{"type": "function", "function": {"name": "f"}}],
            "tool_choice": "auto",
            "parallel_tool_calls": True,
        }
        out = EndpointWithHttpRequestI._prepare_params_for_provider(params, provider)
        assert out["tools"] == params["tools"]
        assert out["tool_choice"] == "auto"
        assert out["parallel_tool_calls"] is True
