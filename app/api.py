"""HTTP routes."""
from __future__ import annotations

import asyncio
import logging
import secrets

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader

from app.config import Settings
from app.logging_config import request_id_ctx
from app.parser import AddressParser, ParserError
from app.schemas import (
    AddressFields, BatchItem, BatchParseRequest, BatchParseResponse, ErrorBody,
    ErrorResponse, HealthResponse, Meta, ParseRequest, ParseResponse,
)

log = logging.getLogger(__name__)

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_parser(request: Request) -> AddressParser:
    return request.app.state.parser


def require_api_key(
    api_key: str | None = Depends(_api_key_header),
    settings: Settings = Depends(get_settings),
) -> None:
    keys = settings.api_key_set
    if not keys:
        return
    if not api_key or not any(secrets.compare_digest(api_key, k) for k in keys):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or missing API key")


def _check_length(address: str, settings: Settings) -> None:
    if len(address) > settings.max_address_length:
        raise HTTPException(
            422,
            f"address longer than {settings.max_address_length} characters",
        )


_ERRORS = {
    401: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 502: {"model": ErrorResponse},
    503: {"model": ErrorResponse}, 504: {"model": ErrorResponse},
}

router = APIRouter(prefix="/v1", tags=["parse"], dependencies=[Depends(require_api_key)])
health_router = APIRouter(prefix="/health", tags=["health"])


@router.post("/parse", response_model=ParseResponse, responses=_ERRORS)
async def parse_address(
    body: ParseRequest,
    parser: AddressParser = Depends(get_parser),
    settings: Settings = Depends(get_settings),
) -> ParseResponse:
    _check_length(body.address, settings)
    if settings.log_addresses:
        log.info("parse request", extra={"address": body.address})
    res = await parser.parse(body.address)
    if res.warnings:
        log.info("parse warnings", extra={"warnings": res.warnings})
    return ParseResponse(
        request_id=request_id_ctx.get(),
        result=AddressFields(**res.fields),
        warnings=res.warnings,
        meta=Meta(model=res.model, latency_ms=res.latency_ms, attempts=res.attempts),
    )


@router.post("/parse/batch", response_model=BatchParseResponse, responses=_ERRORS)
async def parse_batch(
    body: BatchParseRequest,
    parser: AddressParser = Depends(get_parser),
    settings: Settings = Depends(get_settings),
) -> BatchParseResponse:
    if len(body.addresses) > settings.max_batch_size:
        raise HTTPException(
            422, f"at most {settings.max_batch_size} addresses per batch"
        )
    for a in body.addresses:
        _check_length(a, settings)

    async def one(i: int, address: str) -> BatchItem:
        try:
            r = await parser.parse(address)
        except ParserError as e:
            return BatchItem(index=i, ok=False, error=ErrorBody(code=e.code, message=e.message))
        return BatchItem(
            index=i, ok=True, result=AddressFields(**r.fields), warnings=r.warnings,
            meta=Meta(model=r.model, latency_ms=r.latency_ms, attempts=r.attempts),
        )

    # Concurrency is capped inside the parser (OLLAMA_MAX_CONCURRENCY).
    items = await asyncio.gather(*(one(i, a) for i, a in enumerate(body.addresses)))
    ok = sum(1 for it in items if it.ok)
    return BatchParseResponse(
        request_id=request_id_ctx.get(), succeeded=ok, failed=len(items) - ok, items=list(items)
    )


@health_router.get("/live", response_model=HealthResponse)
async def live() -> HealthResponse:
    """Process is up (for liveness probes)."""
    return HealthResponse(status="ok")


@health_router.get("/ready", response_model=HealthResponse, responses={503: {"model": HealthResponse}})
async def ready(parser: AddressParser = Depends(get_parser)):
    """Ollama reachable and model pulled (for readiness probes / load balancers)."""
    ok, detail = await parser.ready()
    if ok:
        return HealthResponse(status="ok", detail=detail)
    return JSONResponse(status_code=503, content=HealthResponse(status="unavailable", detail=detail).model_dump())
