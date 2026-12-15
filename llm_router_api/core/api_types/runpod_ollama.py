"""
Runpod Serverless Ollama (``worker-ollama``) API integration utilities.

Runpod Hub's ``worker-ollama`` exposes queue-based Serverless endpoints
(``/runsync`` for synchronous requests and ``/run`` + ``/stream/{job_id}``
for streaming) rather than ``/openai/v1/*``.  This module adapts OpenAI
``/v1/chat/completions`` payloads and responses to/from that protocol.
"""

from __future__ import annotations

import datetime
import json
import uuid
from typing import Any, Dict, List, Optional

from dateutil import parser

from llm_router_api.core.api_types.types_i import ApiTypesI


def _convert_ollama_tool_calls(
    raw_calls: Any,
) -> Optional[List[Dict[str, Any]]]:
    """Convert Ollama ``message.tool_calls`` into OpenAI ``tool_calls``."""
    if not isinstance(raw_calls, list) or not raw_calls:
        return None
    converted: List[Dict[str, Any]] = []
    for idx, call in enumerate(raw_calls):
        if not isinstance(call, dict):
            continue
        fn = call.get("function") or {}
        if not isinstance(fn, dict):
            continue
        args = fn.get("arguments", {})
        if not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        converted.append(
            {
                "id": call.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                "index": idx,
                "type": "function",
                "function": {
                    "name": fn.get("name", ""),
                    "arguments": args,
                },
            }
        )
    return converted or None


def _normalize_ollama_tool_calls(raw_calls: Any) -> Optional[List[Dict[str, Any]]]:
    """Normalize OpenAI ``tool_calls`` (JSON string args) into Ollama format (dict args)."""
    if not isinstance(raw_calls, list) or not raw_calls:
        return None
    normalized: List[Dict[str, Any]] = []
    for call in raw_calls:
        if not isinstance(call, dict):
            continue
        fn_raw = call.get("function") or {}
        if not isinstance(fn_raw, dict):
            continue
        fn = dict(fn_raw)
        args = fn.get("arguments")
        if isinstance(args, str):
            stripped = args.strip()
            if not stripped:
                fn["arguments"] = {}
            else:
                try:
                    parsed = json.loads(stripped)
                    fn["arguments"] = (
                        parsed if isinstance(parsed, dict) else {"value": parsed}
                    )
                except ValueError:
                    fn["arguments"] = {}
        elif args is None or not isinstance(args, dict):
            fn["arguments"] = {}
        call_copy = dict(call)
        call_copy["function"] = fn
        normalized.append(call_copy)
    return normalized or None


def _normalize_ollama_messages(raw_messages: List[Any]) -> List[Dict[str, Any]]:
    """Normalize OpenAI chat messages (tool_calls, content parts, nulls) for Ollama."""
    normalized: List[Dict[str, Any]] = []
    for raw in raw_messages:
        if not isinstance(raw, dict):
            continue
        msg = dict(raw)
        content = msg.get("content")
        if content is None:
            msg["content"] = ""
        elif isinstance(content, list):
            text_parts: List[str] = []
            images: List[str] = list(msg.get("images") or [])
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    text_parts.append(str(part.get("text") or ""))
                elif part.get("type") == "image_url":
                    url = (part.get("image_url") or {}).get("url") or ""
                    if isinstance(url, str) and ";base64," in url:
                        images.append(url.split(";base64,", 1)[1])
            msg["content"] = "\n".join(p for p in text_parts if p)
            if images:
                msg["images"] = images
        elif not isinstance(content, str):
            msg["content"] = json.dumps(content, ensure_ascii=False)

        if "tool_calls" in msg:
            calls = _normalize_ollama_tool_calls(msg.get("tool_calls"))
            if calls:
                msg["tool_calls"] = calls
            else:
                msg.pop("tool_calls", None)

        normalized.append(msg)
    return normalized


class RunpodOllamaType(ApiTypesI):
    """Concrete descriptor for Runpod Serverless ``worker-ollama``."""

    def chat_ep(self) -> str:
        return "/runsync"

    def completions_ep(self) -> str:
        return "/runsync"

    def responses_ep(self) -> str:
        return "/runsync"

    def embeddings_ep(self) -> str:
        return "/runsync"

    def request_path(
        self,
        endpoint_url: str,
        provider: Any = None,
        stream: bool = False,
    ) -> str:
        return "/run" if stream else "/runsync"

    def owns_message_normalization(self) -> bool:
        return True

    def request_body(
        self,
        payload: Any,
        provider: Any,
        system_message: Optional[Dict[str, str]] = None,
    ) -> Any:
        if not isinstance(payload, dict):
            return payload

        messages = list(payload.get("messages") or [])
        if system_message:
            messages = [system_message] + messages
        messages = _normalize_ollama_messages(messages)

        ollama_input: Dict[str, Any] = {
            "messages": messages,
            "stream": bool(payload.get("stream", False)),
        }

        if payload.get("tools"):
            ollama_input["tools"] = payload["tools"]

        options: Dict[str, Any] = {}
        if payload.get("temperature") is not None:
            options["temperature"] = payload["temperature"]
        if payload.get("top_p") is not None:
            options["top_p"] = payload["top_p"]
        max_tokens = payload.get("max_completion_tokens") or payload.get(
            "max_tokens"
        )
        if max_tokens is not None and int(max_tokens) > 0:
            options["num_predict"] = int(max_tokens)
        if payload.get("stop") is not None:
            options["stop"] = payload["stop"]
        if options:
            ollama_input["options"] = options

        return {"input": ollama_input}


class RunpodOllamaConverters:
    """Converters between Runpod ``worker-ollama`` and OpenAI formats."""

    @staticmethod
    def _unwrap_ollama_output(resp_json: Dict[str, Any]) -> Dict[str, Any]:
        output = resp_json.get("output")
        if isinstance(output, list) and output:
            first = output[0]
            if isinstance(first, dict):
                return first
        if isinstance(output, dict):
            return output
        return resp_json

    @classmethod
    def convert_response(cls, resp_json: Dict[str, Any]) -> Dict[str, Any]:
        """Convert a Runpod ``/runsync`` response into OpenAI ChatCompletion."""
        ollama_resp = cls._unwrap_ollama_output(resp_json)
        msg = ollama_resp.get("message") or {}

        created_at = ollama_resp.get("created_at")
        if not created_at:
            created_ts = int(datetime.datetime.now().timestamp())
        else:
            created_ts = int(parser.isoparse(created_at).timestamp())

        prompt_tokens = int(ollama_resp.get("prompt_eval_count") or 0)
        completion_tokens = int(ollama_resp.get("eval_count") or 0)

        tool_calls = _convert_ollama_tool_calls(msg.get("tool_calls"))
        finish_reason = ollama_resp.get("done_reason") or "stop"
        if tool_calls and finish_reason == "stop":
            finish_reason = "tool_calls"

        openai_msg: Dict[str, Any] = {
            "role": msg.get("role", "assistant"),
            "content": msg.get("content", ""),
            "refusal": None,
            "tool_calls": tool_calls or [],
            "reasoning_content": msg.get("thinking"),
        }

        return {
            "id": resp_json.get("id") or f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": created_ts,
            "model": ollama_resp.get("model", ""),
            "choices": [
                {
                    "index": 0,
                    "message": openai_msg,
                    "logprobs": None,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    @staticmethod
    def convert_stream_chunk(
        raw_chunk: Any,
        chunk_id: str,
        model_name: str,
    ) -> Optional[Dict[str, Any]]:
        """Convert one Runpod ``/stream`` Ollama item into an OpenAI SSE chunk."""
        if isinstance(raw_chunk, str):
            raw_chunk = raw_chunk.strip()
            if not raw_chunk:
                return None
            chunk = json.loads(raw_chunk)
        elif isinstance(raw_chunk, dict):
            chunk = raw_chunk
        else:
            return None

        msg = chunk.get("message") or {}
        done = bool(chunk.get("done", False))
        delta: Dict[str, Any] = {}

        content = msg.get("content")
        if content:
            delta["content"] = content

        thinking = msg.get("thinking")
        if thinking:
            delta["reasoning_content"] = thinking

        tool_calls = _convert_ollama_tool_calls(msg.get("tool_calls"))
        if tool_calls:
            delta["tool_calls"] = tool_calls

        finish_reason: Optional[str] = None
        if done:
            finish_reason = chunk.get("done_reason") or "stop"
            if tool_calls and finish_reason == "stop":
                finish_reason = "tool_calls"

        out: Dict[str, Any] = {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": int(datetime.datetime.now().timestamp()),
            "model": chunk.get("model") or model_name,
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": finish_reason,
                }
            ],
        }
        if done and (
            chunk.get("prompt_eval_count") is not None
            or chunk.get("eval_count") is not None
        ):
            pt = int(chunk.get("prompt_eval_count") or 0)
            ct = int(chunk.get("eval_count") or 0)
            out["usage"] = {
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "total_tokens": pt + ct,
            }
        return out
