"""Unit tests for ``runpod_ollama`` API type, converters, and stream wiring."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

os.environ.setdefault("LLM_ROUTER_MINIMUM", "1")
os.environ.setdefault("LLM_ROUTER_AUTH_ENABLED", "0")

from llm_router_api.base.constants_base import OPENAI_COMPATIBLE_PROVIDERS
from llm_router_api.core.api_types.dispatcher import ApiTypesDispatcher
from llm_router_api.core.api_types.runpod_ollama import (
    RunpodOllamaConverters,
    RunpodOllamaType,
)
from llm_router_api.core.stream_handler import StreamConversion, StreamHandler


class TestRunpodOllamaType:
    def test_dispatcher_registration(self):
        assert ApiTypesDispatcher.owns_message_normalization("runpod_ollama") is True
        assert (
            ApiTypesDispatcher.get_proper_endpoint(
                "runpod_ollama", "/v1/chat/completions", stream=False
            )
            == "/runsync"
        )
        assert (
            ApiTypesDispatcher.get_proper_endpoint(
                "runpod_ollama", "/v1/chat/completions", stream=True
            )
            == "/run"
        )

    def test_request_body_maps_messages_tools_and_options(self):
        t = RunpodOllamaType()
        payload = {
            "model": "codeen-free",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "ping"}}],
            "temperature": 0.2,
            "max_tokens": 64,
            "stream": True,
        }
        out = t.request_body(
            payload,
            provider=None,
            system_message={"role": "system", "content": "sys"},
        )
        assert out["input"]["stream"] is True
        assert out["input"]["messages"][0] == {"role": "system", "content": "sys"}
        assert out["input"]["messages"][1] == {"role": "user", "content": "hi"}
        assert out["input"]["tools"] == payload["tools"]
        assert out["input"]["options"] == {"temperature": 0.2, "num_predict": 64}

    def test_request_body_normalizes_openai_tool_calls_and_null_content(self):
        t = RunpodOllamaType()
        payload = {
            "model": "codeen-free",
            "stream": True,
            "messages": [
                {"role": "user", "content": "check disk"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_123",
                            "type": "function",
                            "function": {
                                "name": "run_command",
                                "arguments": '{"command": "powershell Get-Volume"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_123",
                    "content": "Drive C: 120 GB free",
                },
            ],
        }
        out = t.request_body(payload, provider=None)
        msgs = out["input"]["messages"]
        assert msgs[1]["content"] == ""
        assert msgs[1]["tool_calls"][0]["function"]["arguments"] == {
            "command": "powershell Get-Volume"
        }
        assert msgs[2]["content"] == "Drive C: 120 GB free"


class TestRunpodOllamaConverters:
    def test_convert_response_unwraps_list_and_maps_tool_calls(self):
        raw = {
            "id": "sync-123",
            "status": "COMPLETED",
            "output": [
                {
                    "model": "gemma4:26b",
                    "created_at": "2026-12-13T18:25:31.997611779Z",
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 10,
                    "eval_count": 20,
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "thinking": "let me call tool",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "read_file",
                                    "arguments": {"path": "a.py"},
                                }
                            }
                        ],
                    },
                }
            ],
        }
        out = RunpodOllamaConverters.convert_response(raw)
        assert out["id"] == "sync-123"
        assert out["object"] == "chat.completion"
        assert out["model"] == "gemma4:26b"
        choice = out["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        assert choice["message"]["reasoning_content"] == "let me call tool"
        assert len(choice["message"]["tool_calls"]) == 1
        assert choice["message"]["tool_calls"][0]["function"]["name"] == "read_file"
        assert json.loads(
            choice["message"]["tool_calls"][0]["function"]["arguments"]
        ) == {"path": "a.py"}
        assert out["usage"] == {
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "total_tokens": 30,
        }

    def test_convert_stream_chunk_handles_thinking_content_and_done(self):
        thinking_line = json.dumps(
            {
                "model": "gemma4:26b",
                "message": {"role": "assistant", "content": "", "thinking": "hmm"},
                "done": False,
            }
        )
        c1 = RunpodOllamaConverters.convert_stream_chunk(
            thinking_line, chunk_id="job-1", model_name="gemma4:26b"
        )
        assert c1["choices"][0]["delta"] == {"reasoning_content": "hmm"}
        assert c1["choices"][0]["finish_reason"] is None

        done_line = json.dumps(
            {
                "model": "gemma4:26b",
                "message": {"role": "assistant", "content": ""},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 5,
                "eval_count": 7,
            }
        )
        c2 = RunpodOllamaConverters.convert_stream_chunk(
            done_line, chunk_id="job-1", model_name="gemma4:26b"
        )
        assert c2["choices"][0]["finish_reason"] == "stop"
        assert c2["usage"] == {
            "prompt_tokens": 5,
            "completion_tokens": 7,
            "total_tokens": 12,
        }

    def test_resolve_stream_type_for_runpod_ollama(self):
        provider = SimpleNamespace(api_type="runpod_ollama")
        conv = StreamHandler.resolve_stream_type(
            OPENAI_COMPATIBLE_PROVIDERS, provider
        )
        assert conv == StreamConversion.RUNPOD_OLLAMA_TO_OPENAI
