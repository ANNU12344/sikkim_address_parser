"""FastAPI application factory. Run with: uvicorn app.main:app"""
from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
# Starlette's class (parent of FastAPI's) so router 404/405 also get our error envelope.
from starlette.exceptions import HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.api import health_router, router
from app.config import Settings, get_settings
from app.logging_config import configure_logging, request_id_ctx
from app.parser import AddressParser, ParserError

log = logging.getLogger("app")
_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _error(status_code: int, code: str, message: str, **extra) -> JSONResponse:
    body = {"error": {"code": code, "message": message, **extra}, "request_id": request_id_ctx.get()}
    return JSONResponse(status_code=status_code, content=body)


def create_app(settings: Settings | None = None, parser: AddressParser | None = None) -> FastAPI:
    settings = settings or get_settings()
    settings.validate_for_env()
    configure_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.parser = parser or AddressParser(settings)
        if not settings.api_key_set:
            log.warning("API_KEYS is empty: the API is open to anyone who can reach it")
        log.info("starting", extra={"model": settings.ollama_model, "ollama_host": settings.ollama_host,
                                    "environment": settings.environment, "version": __version__})
        warmup = asyncio.create_task(app.state.parser.warmup()) if settings.warmup_on_startup else None
        yield
        if warmup and not warmup.done():
            warmup.cancel()
        await app.state.parser.aclose()
        log.info("stopped")

    app = FastAPI(
        title="Sikkim Address Parser",
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs" if settings.docs_enabled else None,
        redoc_url=None,
        openapi_url="/openapi.json" if settings.docs_enabled else None,
    )
    app.state.settings = settings

    if settings.cors_origin_list:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origin_list,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
        )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        incoming = request.headers.get("x-request-id", "")
        rid = incoming if _SAFE_REQUEST_ID.match(incoming) else uuid.uuid4().hex
        # Each request runs in its own task/context, so no reset is needed; keeping it set
        # lets the 500 handler (which runs outside this middleware) still report the id.
        request_id_ctx.set(rid)
        t0 = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = rid
            return response
        finally:
            log.info("request", extra={
                "method": request.method, "path": request.url.path, "status": status_code,
                "duration_ms": int((time.perf_counter() - t0) * 1000),
            })

    @app.exception_handler(ParserError)
    async def _parser_error(_: Request, exc: ParserError):
        log.warning("parser error", extra={"error_code": exc.code, "error": exc.message})
        return _error(exc.status_code, exc.code, exc.message)

    @app.exception_handler(HTTPException)
    async def _http_error(_: Request, exc: HTTPException):
        code = {401: "unauthorized", 404: "not_found", 405: "method_not_allowed",
                422: "validation_error"}.get(exc.status_code, "http_error")
        return _error(exc.status_code, code, str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError):
        details = [{"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]
        return _error(422, "validation_error", "Invalid request body", details=details)

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception):
        log.exception("unhandled error")
        return _error(500, "internal_error", "Internal server error")

    app.include_router(health_router)
    app.include_router(router)
    return app


app = create_app()
