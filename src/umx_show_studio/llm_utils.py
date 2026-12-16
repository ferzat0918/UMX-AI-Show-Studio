"""Robust structured-output helper with Responses API, reasoning effort, native audio input & fallback."""

from __future__ import annotations

import json
import logging
import re
import threading
from typing import Any, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from openai import OpenAI
from pydantic import BaseModel

from .config import (
    ENABLE_NATIVE_AUDIO_CONTEXT,
    LITELLM_API_KEY,
    LITELLM_BASE_URL,
    REASONING_EFFORT,
)

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

# Cap parallel Send LLM calls so upstream OAuth/Codex routes never hit burst overload
_LLM_SEMAPHORE = threading.Semaphore(3)


def _extract_json_object(text: str) -> str:
    s = (text or "").strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.DOTALL)
    if m:
        return m.group(1)
    start = s.find("{")
    end = s.rfind("}")
    if start >= 0 and end > start:
        return s[start : end + 1]
    return s


def _is_responses_model(model_name: str) -> bool:
    name = (model_name or "").strip().lower()
    return name.startswith("gpt-") or name in ("umx-codex", "umx-auto")


def _supports_native_audio(model_name: str) -> bool:
    return ENABLE_NATIVE_AUDIO_CONTEXT and ("6.3-astra" in (model_name or "").lower())


def _invoke_responses_once(
    model_name: str,
    schema: type[T],
    system_prompt: str,
    user_content: str,
    timeout: int,
    reasoning_effort: str | None = REASONING_EFFORT,
    audio_attachments: list[dict[str, str]] | None = None,
) -> T:
    client = OpenAI(
        base_url=LITELLM_BASE_URL,
        api_key=LITELLM_API_KEY,
        timeout=timeout,
        max_retries=2,
    )

    user_content_items: list[dict[str, Any]] = []
    if audio_attachments and _supports_native_audio(model_name):
        for att in audio_attachments:
            label = att.get("label", "SOURCE AUDIO")
            data_url = att.get("data_url", "")
            if not data_url:
                continue
            user_content_items.append(
                {"type": "input_text", "text": f"[ATTACHED SOURCE AUDIO — {label}]"}
            )
            user_content_items.append(
                {"type": "input_audio", "audio_url": data_url}
            )
    user_content_items.append({"type": "input_text", "text": user_content})

    reasoning_cfg = {"effort": reasoning_effort} if reasoning_effort else None
    tool_name = "submit_structured_output"

    # Attempt 1: Native Responses API function calling (retaining audio + reasoning)
    try:
        kwargs: dict[str, Any] = {
            "model": model_name,
            "input": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content_items},
            ],
            "tools": [
                {
                    "type": "function",
                    "name": tool_name,
                    "description": f"Return validated {schema.__name__}",
                    "parameters": schema.model_json_schema(),
                }
            ],
            "tool_choice": {"type": "function", "name": tool_name},
        }
        if reasoning_cfg:
            kwargs["reasoning"] = reasoning_cfg
        resp = client.responses.create(**kwargs)
        for item in getattr(resp, "output", None) or []:
            if getattr(item, "type", None) == "function_call":
                args = getattr(item, "arguments", "")
                if isinstance(args, str) and args.strip():
                    return schema.model_validate_json(args)
                if isinstance(args, dict):
                    return schema.model_validate(args)
        # Some responses may emit raw JSON text directly
        raw_text = getattr(resp, "output_text", "") or ""
        if raw_text.strip():
            return schema.model_validate_json(_extract_json_object(raw_text))
        raise ValueError("Responses API returned no function_call or JSON text output")
    except Exception as e:
        logger.warning(
            "Responses API function_calling failed on %s (%s), falling back to explicit JSON mode",
            model_name,
            str(e)[:220],
        )

    # Attempt 2: Responses API explicit JSON Schema output (still retaining audio + reasoning)
    schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
    json_sys = (
        system_prompt
        + "\n\nCRITICAL OUTPUT FORMAT: Reply with ONLY a single raw JSON object "
        "(no markdown prose outside the JSON) strictly conforming to this JSON Schema:\n"
        + schema_json
    )
    kwargs2: dict[str, Any] = {
        "model": model_name,
        "input": [
            {"role": "system", "content": json_sys},
            {"role": "user", "content": user_content_items},
        ],
    }
    if reasoning_cfg:
        kwargs2["reasoning"] = reasoning_cfg
    resp2 = client.responses.create(**kwargs2)
    raw_text2 = getattr(resp2, "output_text", "") or ""
    extracted = _extract_json_object(raw_text2)
    return schema.model_validate_json(extracted)


def _invoke_chat_once(
    model_name: str,
    schema: type[T],
    system_prompt: str,
    user_content: str,
    temperature: float,
    timeout: int,
) -> T:
    base_llm = ChatOpenAI(
        model=model_name,
        base_url=LITELLM_BASE_URL,
        api_key=LITELLM_API_KEY,
        temperature=temperature,
        timeout=timeout,
        max_retries=2,
    )

    # Attempt 1: Native function_calling
    try:
        fc_llm = base_llm.with_structured_output(schema, method="function_calling")
        res = fc_llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_content),
        ])
        if isinstance(res, schema):
            return res
        if isinstance(res, dict):
            return schema.model_validate(res)
    except Exception as e:
        logger.warning(
            "Chat function_calling failed on %s (%s), falling back to explicit JSON mode",
            model_name,
            str(e)[:180],
        )

    # Attempt 2: Explicit JSON Schema prompt + extraction
    schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
    json_sys = (
        system_prompt
        + "\n\nCRITICAL OUTPUT FORMAT: Reply with ONLY a single raw JSON object "
        "(no markdown prose outside the JSON) strictly conforming to this JSON Schema:\n"
        + schema_json
    )
    raw = base_llm.invoke([
        SystemMessage(content=json_sys),
        HumanMessage(content=user_content),
    ])
    raw_text = raw.content if isinstance(raw.content, str) else json.dumps(raw.content, ensure_ascii=False)
    extracted = _extract_json_object(raw_text)
    return schema.model_validate_json(extracted)


def _dispatch_model_call(
    model_name: str,
    schema: type[T],
    system_prompt: str,
    user_content: str,
    temperature: float,
    timeout: int,
    reasoning_effort: str | None,
    audio_attachments: list[dict[str, str]] | None,
) -> T:
    if _is_responses_model(model_name):
        return _invoke_responses_once(
            model_name=model_name,
            schema=schema,
            system_prompt=system_prompt,
            user_content=user_content,
            timeout=timeout,
            reasoning_effort=reasoning_effort,
            audio_attachments=audio_attachments,
        )
    return _invoke_chat_once(
        model_name=model_name,
        schema=schema,
        system_prompt=system_prompt,
        user_content=user_content,
        temperature=temperature,
        timeout=timeout,
    )


def invoke_structured(
    model_name: str,
    schema: type[T],
    system_prompt: str,
    user_content: str,
    temperature: float = 0.3,
    timeout: int = 360,
    fallback_model: str = "gpt-6.2-astra",
    reasoning_effort: str | None = REASONING_EFFORT,
    audio_attachments: list[dict[str, str]] | None = None,
) -> T:
    """Invoke LiteLLM under a 3-slot semaphore with Responses API audio+reasoning & safe text-only fallbacks."""
    with _LLM_SEMAPHORE:
        try:
            return _dispatch_model_call(
                model_name=model_name,
                schema=schema,
                system_prompt=system_prompt,
                user_content=user_content,
                temperature=temperature,
                timeout=timeout,
                reasoning_effort=reasoning_effort,
                audio_attachments=audio_attachments,
            )
        except Exception as primary_err:
            fallbacks: list[str] = []
            if fallback_model and fallback_model != model_name:
                fallbacks.append(fallback_model)
            if "umx-agent-chat" != model_name and "umx-agent-chat" not in fallbacks:
                fallbacks.append("umx-agent-chat")

            last_err: Exception = primary_err
            for fb in fallbacks:
                logger.warning(
                    "Model %s failed (%s); retrying with text-only fallback %s",
                    model_name,
                    str(last_err)[:220],
                    fb,
                )
                try:
                    return _dispatch_model_call(
                        model_name=fb,
                        schema=schema,
                        system_prompt=system_prompt,
                        user_content=user_content,
                        temperature=temperature,
                        timeout=timeout,
                        reasoning_effort=reasoning_effort if _is_responses_model(fb) else None,
                        audio_attachments=None,
                    )
                except Exception as fb_err:
                    last_err = fb_err
            raise last_err
