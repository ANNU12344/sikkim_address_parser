<<<<<<< HEAD
# Sikkim Address Parser API

A REST API that splits free-text Sikkim postal addresses into 24 structured fields (plus `unassigned`). It uses Gemma 4 26B served by Ollama.

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # Linux/macOS: cp .env.example .env
ollama pull gemma4:26b
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Swagger UI: http://localhost:8000/docs

## Run with Docker (Ollama + API)

```bash
cp .env.example .env               # set ENVIRONMENT=prod and API_KEYS
docker compose up -d
docker compose exec ollama ollama pull gemma4:26b
curl localhost:8000/health/ready
```

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/parse` | Parse one address |
| POST | `/v1/parse/batch` | Parse up to `MAX_BATCH_SIZE` addresses; one failure does not fail the batch |
| GET | `/health/live` | Liveness check: the process is up |
| GET | `/health/ready` | Readiness check: Ollama is reachable and the model is pulled |

```bash
curl -X POST localhost:8000/v1/parse \
  -H "Content-Type: application/json" -H "X-API-Key: <key>" \
  -d '{"address": "c/o nisha sharma, rm 104, sharma bhawan, kitam bazar rd., kitam, south sikkim, sikkim-737126"}'
```

```json
{
  "request_id": "9f1c...",
  "result": { "care_of": "nisha sharma", "room": "Room No 104", "district": "south sikkim", "pincode": "737126", "...": null },
  "warnings": [],
  "meta": { "model": "gemma4:26b", "latency_ms": 2140, "attempts": 1 }
}
```

Every error has the same shape: `{"error": {"code", "message"}, "request_id"}`.

| HTTP | code | Meaning |
|---|---|---|
| 401 | `unauthorized` | `X-API-Key` is missing or wrong |
| 422 | `validation_error` | The address is empty, too long, or the batch is too large |
| 502 | `invalid_model_output` / `model_rejected_request` | The model gave bad JSON, even after retries |
| 503 | `model_unavailable` / `model_not_found` | Ollama is down, or the model is not pulled |
| 504 | `model_timeout` | The model took longer than `OLLAMA_TIMEOUT_S` |

## What the API does on top of the model

- **Structured output:** a JSON schema is sent to Ollama, so all keys and types are always present.
- **Deterministic fixes:** empty strings and empty lists become `null`, list items are de-duplicated, `pincode` loses its spaces (an invalid pincode goes to `unassigned`), and `state` is set by a rule in the code, not by the model.
- **Grounding check:** a value that does not appear in the input text is reported in `warnings` as `ungrounded:<key>`. With `DROP_UNGROUNDED=true` that value becomes `null`.
- **Retries** with backoff for timeouts, a down Ollama and bad JSON. A missing model (404) is not retried.
- **Concurrency limit** per worker (`OLLAMA_MAX_CONCURRENCY`), so a GPU is never flooded.
- **Security:** API key checked with a constant-time compare; prod refuses to start without `API_KEYS`; addresses are not logged by default (`LOG_ADDRESSES=false`).
- **JSON logs** with a request id (taken from the `X-Request-ID` header, or generated); the id is also sent back in the response header.

## Configuration

All settings come from environment variables or `.env`; see [.env.example](.env.example). The main ones:

- `OLLAMA_HOST`, `OLLAMA_MODEL`, `OLLAMA_TIMEOUT_S`, `OLLAMA_NUM_CTX`
- `OLLAMA_MAX_CONCURRENCY`: keep `WORKERS × OLLAMA_MAX_CONCURRENCY ≤ OLLAMA_NUM_PARALLEL` on the Ollama server.
- `API_KEYS`, `CORS_ORIGINS`, `ENVIRONMENT`, `DOCS_ENABLED`

## Improving accuracy

Add 3–5 more gold examples to `EXAMPLES` in [app/prompt.py](app/prompt.py). This gives the biggest gain. If you add many, raise `OLLAMA_NUM_CTX` to 8192.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The tests use a fake Ollama, so they need no GPU or model.
=======
# sikkim_address_parser
>>>>>>> c9aa9540bfcbea40c81f559172eb39f13dca669c
