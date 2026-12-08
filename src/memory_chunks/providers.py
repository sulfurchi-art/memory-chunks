"""Zero-dependency async OpenAI-compatible LLM provider for Memory Chunks.

Works out-of-the-box with DeepSeek, OpenAI, OpenRouter, Ollama, vLLM, and any
`/v1/chat/completions`-compatible endpoint using only Python's standard library.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import os
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


@dataclass
class ProviderUsage:
    """Cumulative token and cache-hit statistics across calls."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cache_hit_tokens: int = 0
    reasoning_tokens: int = 0


_EFFORT_ERR_RE = __import__("re").compile(
    r"reasoning_effort|thinking|unrecognized|unknown\s+parameter|extra_forbidden|unsupported.*(?:param|field|reasoning|thinking)",
    __import__("re").I,
)
_OPENAI_REASONING_MODEL_RE = __import__("re").compile(r"^(?:o[134](?:-|$)|gpt-5(?:-|$))", __import__("re").I)


class OpenAICompatProvider:
    """Async callable compatible with `DualAttentionReader`'s `LLMCallFn` protocol.

    Supports Smart Gate's per-round `reasoning_effort` (`"none"` / `"low"` / `"medium"` / `"high"`)
    and pairs API keys strictly with their matching provider endpoint (never sending an OpenAI key
    to DeepSeek or vice versa).
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 60.0,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        max_retries: int = 2,
        extra_headers: dict[str, str] | None = None,
        send_reasoning_effort: bool = True,
        default_reasoning_effort: str | None = None,
    ) -> None:
        explicit_url = (
            base_url
            or os.environ.get("MEMORY_CHUNKS_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or ""
        ).strip()
        env_mc_key = (os.environ.get("MEMORY_CHUNKS_API_KEY") or "").strip()
        env_ds_key = (os.environ.get("DEEPSEEK_API_KEY") or "").strip()
        env_oai_key = (os.environ.get("OPENAI_API_KEY") or "").strip()

        # Fix H3 & R3: strictly pair provider endpoint and API key via EXACT hostname matching (NEVER substring match!)
        m_low = str(model or os.environ.get("MEMORY_CHUNKS_MODEL") or "").lower()
        is_oai_model = any(k in m_low for k in ("gpt-", "o1", "o3", "o4"))
        if explicit_url:
            raw_url = explicit_url.rstrip("/")
            host = (urlparse(raw_url).hostname or "").lower()
            is_ds_host = host == "deepseek.com" or host.endswith(".deepseek.com")
            is_oai_host = host == "openai.com" or host.endswith(".openai.com")
            if api_key is not None:
                resolved_key = api_key.strip()
            elif env_mc_key:
                resolved_key = env_mc_key
            elif is_ds_host:
                resolved_key = env_ds_key
            elif is_oai_host:
                resolved_key = env_oai_key
            else:
                resolved_key = ""
            default_model = "gpt-4o-mini" if is_oai_host else "deepseek-chat"
        elif api_key is not None:
            resolved_key = api_key.strip()
            if is_oai_model:
                raw_url = "https://api.openai.com/v1"
                default_model = "gpt-4o-mini"
            else:
                raw_url = "https://api.deepseek.com/v1"
                default_model = "deepseek-chat"
        elif env_mc_key:
            resolved_key = env_mc_key
            if is_oai_model:
                raw_url = "https://api.openai.com/v1"
                default_model = "gpt-4o-mini"
            else:
                raw_url = "https://api.deepseek.com/v1"
                default_model = "deepseek-chat"
        elif env_ds_key:
            resolved_key = env_ds_key
            raw_url = "https://api.deepseek.com/v1"
            default_model = "deepseek-chat"
        elif env_oai_key:
            resolved_key = env_oai_key
            raw_url = "https://api.openai.com/v1"
            default_model = "gpt-4o-mini"
        else:
            resolved_key = ""
            raw_url = "https://api.deepseek.com/v1"
            default_model = "deepseek-chat"

        self.api_key = resolved_key
        parsed = urlparse(raw_url)
        if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
            raise ValueError(
                f"Invalid base_url {raw_url!r}: only http:// and https:// URLs with a valid host are allowed."
            )
        if raw_url.endswith("/chat/completions"):
            self.endpoint = raw_url
        elif raw_url.endswith("/v1") or "/v1/" in raw_url:
            self.endpoint = f"{raw_url}/chat/completions"
        else:
            self.endpoint = f"{raw_url}/v1/chat/completions"
        self.model = (
            model
            or os.environ.get("MEMORY_CHUNKS_MODEL")
            or default_model
        ).strip()
        self.timeout = float(timeout)
        self.max_tokens = max(128, int(max_tokens))
        self.temperature = float(temperature)
        self.max_retries = max(0, min(5, int(max_retries)))
        self.extra_headers = dict(extra_headers or {})
        self._send_effort = bool(send_reasoning_effort)
        self.default_reasoning_effort = (str(default_reasoning_effort).strip().lower() if default_reasoning_effort else None)
        self.usage = ProviderUsage()
        self.last_response: dict[str, Any] = {}

    def __repr__(self) -> str:
        return f"OpenAICompatProvider(endpoint={self.endpoint!r}, model={self.model!r}, api_key='***')"

    def _build_payload(
        self,
        sys_prompt: str,
        user_prompt: str,
        *,
        reasoning_effort: str | None,
        include_effort: bool,
    ) -> dict[str, Any]:
        is_oai_reasoning = bool(_OPENAI_REASONING_MODEL_RE.match(self.model.split("/")[-1]))
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if is_oai_reasoning:
            payload["max_completion_tokens"] = self.max_tokens
        else:
            payload["temperature"] = self.temperature
            payload["max_tokens"] = self.max_tokens
        if include_effort and reasoning_effort:
            eff = str(reasoning_effort).strip().lower()
            is_deepseek = "deepseek" in self.model.lower() or "deepseek" in self.endpoint.lower()
            if eff in ("none", "off", "disabled"):
                if is_deepseek:
                    payload["thinking"] = {"type": "disabled"}
                else:
                    payload["reasoning_effort"] = "none"
            elif eff in ("minimal", "low", "medium", "high"):
                payload["reasoning_effort"] = eff
        return payload

    def _post_json(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "memory-chunks/0.1.3",
            **self.extra_headers,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = Request(
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _sync_call(
        self,
        sys_prompt: str,
        user_prompt: str,
        reasoning_effort: str | None = None,
    ) -> str:
        include_effort = self._send_effort and bool(reasoning_effort)
        payload = self._build_payload(
            sys_prompt, user_prompt,
            reasoning_effort=reasoning_effort,
            include_effort=include_effort,
        )
        data: dict[str, Any] = {}
        dropped_effort = False
        for attempt in range(self.max_retries + 2):
            try:
                data = self._post_json(payload)
                break
            except HTTPError as exc:
                body = ""
                try:
                    body = exc.read().decode("utf-8", errors="replace")[:400]
                except Exception:
                    pass
                # Fix M23: only drop reasoning params when the 400/422 error actually refers to them (and per-request!)
                if include_effort and not dropped_effort and exc.code in (400, 422) and _EFFORT_ERR_RE.search(body):
                    include_effort = False
                    dropped_effort = True
                    payload.pop("reasoning_effort", None)
                    payload.pop("thinking", None)
                    continue
                if exc.code in (429, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(min(4.0, 0.5 * (2 ** attempt)))
                    continue
                raise RuntimeError(f"LLM HTTP {exc.code} from {self.endpoint}: {body}") from exc
            except URLError as exc:
                if attempt < self.max_retries:
                    time.sleep(min(4.0, 0.5 * (2 ** attempt)))
                    continue
                raise RuntimeError(f"LLM network error calling {self.endpoint}: {exc.reason}") from exc

        self.last_response = data
        self._record_usage(data.get("usage") or {})
        choices = data.get("choices") or []
        if not choices:
            return ""
        msg = choices[0].get("message") or {}
        content = msg.get("content")
        if content is None:
            return ""
        return content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)

    def _record_usage(self, usage: dict[str, Any]) -> None:
        self.usage.calls += 1
        self.usage.prompt_tokens += int(usage.get("prompt_tokens") or 0)
        self.usage.completion_tokens += int(usage.get("completion_tokens") or 0)
        self.usage.total_tokens += int(usage.get("total_tokens") or 0)
        prompt_details = usage.get("prompt_tokens_details") or {}
        comp_details = usage.get("completion_tokens_details") or {}
        self.usage.cache_hit_tokens += int(
            usage.get("prompt_cache_hit_tokens")
            or prompt_details.get("cached_tokens")
            or 0
        )
        self.usage.reasoning_tokens += int(comp_details.get("reasoning_tokens") or 0)

    async def __call__(
        self,
        sys_prompt: str,
        user_prompt: str,
        *,
        reasoning_effort: str | None = None,
        tier_hint: str | None = None,
    ) -> str:
        eff = reasoning_effort
        if not eff and tier_hint:
            th = str(tier_hint).strip().lower()
            eff = "none" if th in ("fast", "none", "off") else th
        if not eff and self.default_reasoning_effort:
            eff = self.default_reasoning_effort
        return await asyncio.to_thread(self._sync_call, sys_prompt, user_prompt, eff)
