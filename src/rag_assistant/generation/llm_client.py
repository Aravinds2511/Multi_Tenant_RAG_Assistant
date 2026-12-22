"""Provider-agnostic LLM client adapters for Ollama, OpenAI, and Gemini."""

from dataclasses import dataclass
import json
import time
from typing import Any, Protocol
import urllib.error
import urllib.request

from rag_assistant.config import Settings, get_settings


class LLMError(RuntimeError):
    """Raised when an LLM provider request fails or returns an invalid payload."""


@dataclass(frozen=True)
class LLMResult:
    """Completion text paired with token usage, latency, and provider metadata."""

    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    latency_ms: float | None = None
    provider: str = ""
    model: str = ""


class LLMClient(Protocol):
    """Protocol for chat-based LLM generation."""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a completion given a system prompt and user prompt."""
        ...


def call_llm_with_metadata(
    client: LLMClient,
    system_prompt: str,
    user_prompt: str,
) -> LLMResult:
    """Invoke generate_with_metadata() when supported, falling back to generate()."""
    meta_fn = getattr(client, "generate_with_metadata", None)
    if callable(meta_fn):
        return meta_fn(system_prompt, user_prompt)
    start = time.perf_counter()
    text = client.generate(system_prompt, user_prompt)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    return LLMResult(
        text=text,
        latency_ms=elapsed_ms,
        provider=type(client).__name__,
        model=str(getattr(client, "model", "")),
    )


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout_seconds: float = 60.0,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise LLMError(f"LLM HTTP {exc.code} from {url}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise LLMError(f"Failed to reach LLM endpoint {url}: {exc.reason}") from exc
    except TimeoutError as exc:
        raise LLMError(f"LLM request to {url} timed out after {timeout_seconds}s") from exc

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise LLMError(f"Invalid JSON response from {url}: {raw[:200]}") from exc
    if not isinstance(parsed, dict):
        raise LLMError(f"Unexpected non-object JSON response from {url}")
    return parsed


@dataclass(frozen=True)
class OllamaClient:
    """Local Ollama /api/chat client."""

    model: str = "llama3.1:8b"
    base_url: str = "http://localhost:11434"
    timeout_seconds: float = 60.0

    def generate_with_metadata(self, system_prompt: str, user_prompt: str) -> LLMResult:
        url = f"{self.base_url.rstrip('/')}/api/chat"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {"temperature": 0.0},
        }
        start = time.perf_counter()
        data = _post_json(url, payload, timeout_seconds=self.timeout_seconds)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        content = data.get("message", {}).get("content")
        if not isinstance(content, str):
            raise LLMError(f"Malformed Ollama response: missing message.content in {data!r}")
        prompt_tokens = _as_int(data.get("prompt_eval_count"))
        completion_tokens = _as_int(data.get("eval_count"))
        total_tokens = (
            prompt_tokens + completion_tokens
            if prompt_tokens is not None and completion_tokens is not None
            else None
        )
        return LLMResult(
            text=content.strip(),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            provider="ollama",
            model=self.model,
        )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return self.generate_with_metadata(system_prompt, user_prompt).text


@dataclass(frozen=True)
class OpenAIClient:
    """OpenAI-compatible /chat/completions client."""

    model: str
    api_key: str
    base_url: str = "https://api.openai.com/v1"
    timeout_seconds: float = 60.0
    provider_name: str = "openai"

    def generate_with_metadata(self, system_prompt: str, user_prompt: str) -> LLMResult:
        url = f"{self.base_url.rstrip('/')}/chat/completions"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.0,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        start = time.perf_counter()
        data = _post_json(url, payload, headers=headers, timeout_seconds=self.timeout_seconds)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Malformed OpenAI response: {data!r}") from exc
        if not isinstance(content, str):
            raise LLMError(f"Malformed OpenAI message content: {content!r}")
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        prompt_tokens = _as_int(usage.get("prompt_tokens"))
        completion_tokens = _as_int(usage.get("completion_tokens"))
        total_tokens = _as_int(usage.get("total_tokens"))
        if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
            total_tokens = prompt_tokens + completion_tokens
        return LLMResult(
            text=content.strip(),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            provider=self.provider_name,
            model=self.model,
        )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return self.generate_with_metadata(system_prompt, user_prompt).text


@dataclass(frozen=True)
class GeminiClient:
    """Google Gemini generateContent REST client."""

    model: str
    api_key: str
    timeout_seconds: float = 60.0

    def generate_with_metadata(self, system_prompt: str, user_prompt: str) -> LLMResult:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.0},
        }
        headers = {"x-goog-api-key": self.api_key}
        start = time.perf_counter()
        data = _post_json(url, payload, headers=headers, timeout_seconds=self.timeout_seconds)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        try:
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Malformed Gemini response: {data!r}") from exc
        usage = data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else {}
        prompt_tokens = _as_int(usage.get("promptTokenCount"))
        completion_tokens = _as_int(usage.get("candidatesTokenCount"))
        total_tokens = _as_int(usage.get("totalTokenCount"))
        if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
            total_tokens = prompt_tokens + completion_tokens
        return LLMResult(
            text=text.strip(),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            provider="gemini",
            model=self.model,
        )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return self.generate_with_metadata(system_prompt, user_prompt).text


def get_llm_client(settings: Settings | None = None) -> LLMClient:
    """Instantiate the configured LLMClient based on LLM_PROVIDER."""
    cfg = settings or get_settings()
    provider = cfg.llm_provider.strip().lower()

    if provider == "ollama":
        return OllamaClient(
            model=cfg.llm_model,
            base_url=cfg.ollama_base_url,
            timeout_seconds=cfg.llm_timeout_seconds,
        )
    if provider == "openai":
        if not cfg.llm_api_key:
            raise ValueError("LLM_API_KEY is required when LLM_PROVIDER=openai.")
        return OpenAIClient(
            model=cfg.llm_model,
            api_key=cfg.llm_api_key,
            base_url=cfg.llm_base_url or "https://api.openai.com/v1",
            timeout_seconds=cfg.llm_timeout_seconds,
        )
    if provider == "openrouter":
        if not cfg.llm_api_key:
            raise ValueError("LLM_API_KEY is required when LLM_PROVIDER=openrouter.")
        return OpenAIClient(
            model=cfg.llm_model,
            api_key=cfg.llm_api_key,
            base_url=cfg.llm_base_url or "https://openrouter.ai/api/v1",
            timeout_seconds=cfg.llm_timeout_seconds,
            provider_name="openrouter",
        )
    if provider == "gemini":
        if not cfg.llm_api_key:
            raise ValueError("LLM_API_KEY is required when LLM_PROVIDER=gemini.")
        return GeminiClient(
            model=cfg.llm_model,
            api_key=cfg.llm_api_key,
            timeout_seconds=cfg.llm_timeout_seconds,
        )
    raise ValueError(f"Unsupported LLM_PROVIDER: {cfg.llm_provider!r}")
