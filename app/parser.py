"""Ollama-backed address parser with timeouts, retries and a concurrency limit."""
from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from app.config import Settings
from app.postprocess import postprocess
from app.prompt import SCHEMA_JSON, build_messages

log = logging.getLogger(__name__)


class ParserError(Exception):
    status_code = 500
    code = "parser_error"
    retryable = False

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class UpstreamUnavailable(ParserError):
    status_code = 503
    code = "model_unavailable"
    retryable = True


class ModelNotFound(ParserError):
    status_code = 503
    code = "model_not_found"


class UpstreamTimeout(ParserError):
    status_code = 504
    code = "model_timeout"
    retryable = True


class InvalidModelOutput(ParserError):
    status_code = 502
    code = "invalid_model_output"
    retryable = True


class UpstreamBadRequest(ParserError):
    status_code = 502
    code = "model_rejected_request"


@dataclass
class ParseResult:
    fields: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    model: str = ""
    latency_ms: int = 0
    attempts: int = 1


class AddressParser:
    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None):
        self.s = settings
        self._client = httpx.AsyncClient(
            base_url=settings.ollama_host,
            timeout=httpx.Timeout(settings.ollama_timeout_s, connect=10.0),
            transport=transport,
        )
        self._sem = asyncio.Semaphore(settings.ollama_max_concurrency)

    async def aclose(self) -> None:
        await self._client.aclose()

    def _payload(self, address: str) -> dict[str, Any]:
        return {
            "model": self.s.ollama_model,
            "messages": build_messages(address),
            "stream": False,
            "format": SCHEMA_JSON,
            "think": self.s.ollama_think,
            "keep_alive": self.s.ollama_keep_alive,
            "options": {"temperature": self.s.ollama_temperature, "num_ctx": self.s.ollama_num_ctx},
        }

    async def _call_once(self, address: str) -> dict[str, Any]:
        try:
            async with self._sem:
                resp = await self._client.post("/api/chat", json=self._payload(address))
        except httpx.TimeoutException as e:
            raise UpstreamTimeout(f"Model did not answer within {self.s.ollama_timeout_s}s") from e
        except httpx.TransportError as e:
            raise UpstreamUnavailable(f"Cannot reach Ollama at {self.s.ollama_host}") from e

        if resp.status_code == 404:
            raise ModelNotFound(
                f"Model '{self.s.ollama_model}' is not available on Ollama at {self.s.ollama_host}"
            )
        if resp.status_code >= 500:
            raise UpstreamUnavailable(f"Ollama returned HTTP {resp.status_code}")
        if resp.status_code >= 400:
            raise UpstreamBadRequest(f"Ollama rejected the request: HTTP {resp.status_code} {resp.text[:200]}")

        try:
            content = resp.json()["message"]["content"]
            raw = json.loads(content)
        except (ValueError, KeyError, TypeError) as e:
            raise InvalidModelOutput("Model did not return valid JSON") from e
        if not isinstance(raw, dict):
            raise InvalidModelOutput("Model output is not a JSON object")
        return raw

    async def parse(self, address: str) -> ParseResult:
        t0 = time.perf_counter()
        attempts = self.s.ollama_max_retries + 1
        last: ParserError | None = None
        for attempt in range(1, attempts + 1):
            try:
                raw = await self._call_once(address)
                fields, warnings = postprocess(raw, address, self.s.drop_ungrounded)
                return ParseResult(
                    fields=fields,
                    warnings=warnings,
                    model=self.s.ollama_model,
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                    attempts=attempt,
                )
            except ParserError as e:
                last = e
                if not e.retryable or attempt == attempts:
                    break
                log.warning("parse attempt failed, retrying",
                            extra={"attempt": attempt, "error_code": e.code})
                await asyncio.sleep(min(0.5 * 2 ** (attempt - 1), 4.0))
        assert last is not None
        raise last

    async def ready(self) -> tuple[bool, str]:
        """True if Ollama is reachable and the model is installed."""
        try:
            resp = await self._client.post("/api/show", json={"model": self.s.ollama_model}, timeout=5.0)
        except httpx.HTTPError as e:
            return False, f"ollama unreachable: {type(e).__name__}"
        if resp.status_code == 200:
            return True, "ok"
        if resp.status_code == 404:
            return False, f"model '{self.s.ollama_model}' not pulled"
        return False, f"ollama HTTP {resp.status_code}"

    async def warmup(self) -> None:
        """Load the model into memory so the first real request is not slow."""
        try:
            await self.parse("Gangtok, East Sikkim 737101")
            log.info("model warm-up done", extra={"model": self.s.ollama_model})
        except Exception as e:  # noqa: BLE001 - warm-up must never crash the app
            log.warning("model warm-up failed", extra={"error": str(e)})
