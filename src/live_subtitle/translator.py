"""Pluggable EN-to-ZH translators: zero-config multi-provider web endpoints and OpenAI-compatible LLMs."""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from typing import Optional, Protocol, Sequence

import httpx

from live_subtitle.config import AppConfig

logger = logging.getLogger(__name__)

ContextPair = tuple[str, str]

_DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0"
    )
}


class Translator(Protocol):
    def translate(
        self,
        text: str,
        *,
        context: Optional[Sequence[ContextPair]] = None,
        is_final: bool = True,
    ) -> str: ...


class FreeWebTranslator:
    """Zero-config EN->ZH translator: Microsoft Edge primary -> Google -> MyMemory with 429 cooldown."""

    def __init__(
        self,
        client: Optional[httpx.Client] = None,
        cache_size: int = 512,
        timeout_sec: float = 5.0,
        cooldown_sec: float = 120.0,
    ) -> None:
        self._client = client or httpx.Client(
            timeout=timeout_sec,
            follow_redirects=True,
            headers=_DEFAULT_HEADERS,
        )
        self._cache: OrderedDict[str, str] = OrderedDict()
        self._cache_size = cache_size
        self._cooldown_sec = cooldown_sec
        self._lock = threading.Lock()
        self._cooldown_until: dict[str, float] = {}
        self._edge_token: str = ""
        self._edge_token_expires_at: float = 0.0

    def _cache_get(self, key: str) -> Optional[str]:
        with self._lock:
            val = self._cache.get(key)
            if val is not None:
                self._cache.move_to_end(key)
            return val

    def _cache_put(self, key: str, value: str) -> None:
        with self._lock:
            self._cache[key] = value
            self._cache.move_to_end(key)
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)

    def _is_in_cooldown(self, provider: str) -> bool:
        with self._lock:
            return time.monotonic() < self._cooldown_until.get(provider, 0.0)

    def _mark_cooldown(self, provider: str, seconds: Optional[float] = None) -> None:
        dur = self._cooldown_sec if seconds is None else seconds
        with self._lock:
            self._cooldown_until[provider] = time.monotonic() + dur

    def _get_edge_token(self, force_refresh: bool = False) -> str:
        now = time.monotonic()
        with self._lock:
            if not force_refresh and self._edge_token and now < self._edge_token_expires_at:
                return self._edge_token

        resp = self._client.get("https://edge.microsoft.com/translate/auth")
        resp.raise_for_status()
        token = resp.text.strip()
        if not token:
            raise RuntimeError("Empty Edge translate auth token")

        with self._lock:
            self._edge_token = token
            # Edge JWT tokens are valid ~10 minutes; refresh after 7 minutes
            self._edge_token_expires_at = time.monotonic() + 420.0
        return token

    def _translate_edge(self, text: str) -> str:
        token = self._get_edge_token()
        url = "https://api-edge.cognitive.microsofttranslator.com/translate"
        params = {"from": "en", "to": "zh-Hans", "api-version": "3.0"}
        body = [{"Text": text}]

        resp = self._client.post(
            url,
            params=params,
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            json=body,
        )
        if resp.status_code == 401:
            token = self._get_edge_token(force_refresh=True)
            resp = self._client.post(
                url,
                params=params,
                headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                json=body,
            )
        resp.raise_for_status()
        data = resp.json()
        return str(data[0]["translations"][0]["text"]).strip()

    def _translate_google(self, text: str) -> str:
        resp = self._client.get(
            "https://translate.googleapis.com/translate_a/single",
            params={
                "client": "gtx",
                "sl": "en",
                "tl": "zh-CN",
                "dt": "t",
                "q": text,
            },
        )
        resp.raise_for_status()
        data = resp.json()
        parts = [seg[0] for seg in data[0] if seg and seg[0]]
        return "".join(parts).strip()

    def _translate_mymemory(self, text: str) -> str:
        resp = self._client.get(
            "https://api.mymemory.translated.net/get",
            params={"q": text, "langpair": "en|zh-CN"},
        )
        resp.raise_for_status()
        data = resp.json()
        return str(data.get("responseData", {}).get("translatedText", "")).strip()

    def translate(
        self,
        text: str,
        *,
        context: Optional[Sequence[ContextPair]] = None,
        is_final: bool = True,
    ) -> str:
        key = text.strip()
        if not key:
            return ""
        cached = self._cache_get(key)
        if cached is not None:
            return cached

        providers = (
            ("Edge", self._translate_edge),
            ("Google", self._translate_google),
            ("MyMemory", self._translate_mymemory),
        )

        # Try active (non-cooled-down) providers first; if all are cooling down, still try all
        active = [(n, fn) for n, fn in providers if not self._is_in_cooldown(n)]
        ordered = active if active else list(providers)

        for name, fn in ordered:
            try:
                translated = fn(key)
                if translated:
                    self._cache_put(key, translated)
                    return translated
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code if exc.response is not None else 0
                if status in (403, 429, 503):
                    self._mark_cooldown(name)
                logger.warning("%s free translation HTTP %s; trying fallback.", name, status)
            except Exception as exc:
                self._mark_cooldown(name, seconds=30.0)
                logger.warning("%s free translation failed (%s); trying fallback.", name, exc)

        return ""


class OpenAICompatibleTranslator:
    """Context-aware subtitle translator via OpenAI-compatible chat completions (Gemini/DeepSeek/OpenAI)."""

    SYSTEM_PROMPT = (
        "You are a professional real-time video subtitle translator (English to Simplified Chinese). "
        "Translate the latest English spoken line into natural, concise, idiomatic Chinese subtitles. "
        "Use the previous context to maintain continuity and silently fix obvious speech-recognition homophone errors. "
        "Output ONLY the Chinese translation with no explanations, quotes, or extra notes."
    )

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        client: Optional[httpx.Client] = None,
        timeout_sec: float = 8.0,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._client = client or httpx.Client(timeout=timeout_sec)

    def translate(
        self,
        text: str,
        *,
        context: Optional[Sequence[ContextPair]] = None,
        is_final: bool = True,
    ) -> str:
        cleaned = text.strip()
        if not cleaned:
            return ""

        lines: list[str] = []
        if context:
            lines.append("Previous subtitle context:")
            for en_prev, zh_prev in context[-2:]:
                lines.append(f"- EN: {en_prev}")
                if zh_prev:
                    lines.append(f"  ZH: {zh_prev}")
            lines.append("")
        lines.append(f"Translate this line to Simplified Chinese:\n{cleaned}")

        url = f"{self._base_url}/chat/completions"
        resp = self._client.post(
            url,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self._model,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": "\n".join(lines)},
                ],
            },
        )
        resp.raise_for_status()
        payload = resp.json()
        content = str(payload["choices"][0]["message"]["content"]).strip()
        return content.strip('"').strip("'")


class HybridTranslator:
    """Uses fast free translation for interim drafts and LLM for finalized lines with auto-fallback."""

    def __init__(
        self,
        *,
        free_translator: Translator,
        llm_translator: Optional[Translator] = None,
    ) -> None:
        self._free = free_translator
        self._llm = llm_translator

    def translate(
        self,
        text: str,
        *,
        context: Optional[Sequence[ContextPair]] = None,
        is_final: bool = True,
    ) -> str:
        if not text.strip():
            return ""

        if is_final and self._llm is not None:
            try:
                out = self._llm.translate(text, context=context)
                if out:
                    return out
            except Exception as exc:
                logger.warning("LLM translator error (%s); falling back to free translator.", exc)

        return self._free.translate(text, context=context)


def build_translator(config: AppConfig) -> Translator:
    free = FreeWebTranslator()
    if (
        config.translator_mode == "openai_compatible"
        and config.llm_api_key.strip()
        and config.llm_base_url.strip()
        and config.llm_model.strip()
    ):
        llm = OpenAICompatibleTranslator(
            api_key=config.llm_api_key.strip(),
            base_url=config.llm_base_url.strip(),
            model=config.llm_model.strip(),
        )
        return HybridTranslator(free_translator=free, llm_translator=llm)
    return HybridTranslator(free_translator=free, llm_translator=None)
