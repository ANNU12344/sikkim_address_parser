import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.parser import AddressParser
from app.prompt import KEYS

ADDRESS = ("c/o nisha sharma, rm 104, sharma bhawan, kitam bazar rd., near kitam petrol pump, kitam, "
           "maniram-phalidara gpu, south sikkim, sikkim-737126")

MODEL_OUTPUT = {k: None for k in KEYS} | {
    "care_of": "nisha sharma", "room": "Room No 104", "building_name": "sharma bhawan",
    "road": "kitam bazar rd.", "landmark": "near kitam petrol pump", "village": "kitam",
    "gram_panchayat": "maniram-phalidara gpu", "district": "south sikkim",
    "state": "Sikkim", "pincode": "737126", "locality": ["kitam"], "unassigned": [],
}


def make_settings(**kw) -> Settings:
    base = dict(warmup_on_startup=False, ollama_max_retries=1, log_json=False)
    return Settings(_env_file=None, **(base | kw))


def ollama_transport(chat_responses):
    """Fake Ollama: returns the given responses for /api/chat in order."""
    calls = {"chat": 0}
    responses = list(chat_responses)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"details": {}})
        if request.url.path == "/api/chat":
            body = json.loads(request.content)
            assert body["stream"] is False and body["format"]["type"] == "object"
            calls["chat"] += 1
            r = responses.pop(0) if len(responses) > 1 else responses[0]
            if isinstance(r, Exception):
                raise r
            return r
        return httpx.Response(404)

    return httpx.MockTransport(handler), calls


def chat_ok(payload) -> httpx.Response:
    return httpx.Response(200, json={"message": {"role": "assistant", "content": json.dumps(payload)}})


def client_for(responses, **settings_kw):
    settings = make_settings(**settings_kw)
    transport, calls = ollama_transport(responses)
    app = create_app(settings, AddressParser(settings, transport=transport))
    return TestClient(app), calls


def test_parse_ok():
    client, _ = client_for([chat_ok(MODEL_OUTPUT)])
    with client:
        r = client.post("/v1/parse", json={"address": ADDRESS}, headers={"X-Request-ID": "abc-1"})
    assert r.status_code == 200
    body = r.json()
    assert r.headers["X-Request-ID"] == "abc-1" and body["request_id"] == "abc-1"
    res = body["result"]
    assert res["room"] == "Room No 104"
    assert res["pincode"] == "737126"
    assert res["unassigned"] is None  # empty list -> null
    assert body["warnings"] == []
    assert set(res) == set(KEYS)


def test_ungrounded_value_is_flagged_and_can_be_dropped():
    out = MODEL_OUTPUT | {"block": "Namchi Block"}  # not in the text
    client, _ = client_for([chat_ok(out)])
    with client:
        r = client.post("/v1/parse", json={"address": ADDRESS})
    assert "ungrounded:block" in r.json()["warnings"]
    assert r.json()["result"]["block"] == "Namchi Block"

    client, _ = client_for([chat_ok(out)], drop_ungrounded=True)
    with client:
        r = client.post("/v1/parse", json={"address": ADDRESS})
    assert r.json()["result"]["block"] is None


def test_retry_on_invalid_json_then_success():
    bad = httpx.Response(200, json={"message": {"content": "not json"}})
    client, calls = client_for([bad, chat_ok(MODEL_OUTPUT)])
    with client:
        r = client.post("/v1/parse", json={"address": ADDRESS})
    assert r.status_code == 200
    assert r.json()["meta"]["attempts"] == 2 and calls["chat"] == 2


def test_ollama_down_returns_503():
    client, _ = client_for([httpx.ConnectError("refused")])
    with client:
        r = client.post("/v1/parse", json={"address": ADDRESS})
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "model_unavailable"


def test_model_missing_returns_503_without_retry():
    client, calls = client_for([httpx.Response(404, json={"error": "model not found"})])
    with client:
        r = client.post("/v1/parse", json={"address": ADDRESS})
    assert r.status_code == 503 and r.json()["error"]["code"] == "model_not_found"
    assert calls["chat"] == 1


def test_timeout_returns_504():
    client, _ = client_for([httpx.ReadTimeout("slow")], ollama_max_retries=0)
    with client:
        r = client.post("/v1/parse", json={"address": ADDRESS})
    assert r.status_code == 504


@pytest.mark.parametrize("payload", [{"address": "   "}, {}, {"address": "x" * 2000}])
def test_validation(payload):
    client, _ = client_for([chat_ok(MODEL_OUTPUT)])
    with client:
        r = client.post("/v1/parse", json=payload)
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "validation_error"


def test_api_key():
    client, _ = client_for([chat_ok(MODEL_OUTPUT)], api_keys="k1,k2")
    with client:
        assert client.post("/v1/parse", json={"address": ADDRESS}).status_code == 401
        assert client.post("/v1/parse", json={"address": ADDRESS}, headers={"X-API-Key": "bad"}).status_code == 401
        assert client.post("/v1/parse", json={"address": ADDRESS}, headers={"X-API-Key": "k2"}).status_code == 200
        assert client.get("/health/live").status_code == 200  # health stays open


def test_prod_requires_api_keys():
    with pytest.raises(RuntimeError):
        create_app(make_settings(environment="prod"))


def test_batch_partial_failure():
    client, _ = client_for([chat_ok(MODEL_OUTPUT), httpx.Response(400, text="bad")], ollama_max_retries=0)
    with client:
        r = client.post("/v1/parse/batch", json={"addresses": [ADDRESS, ADDRESS]})
    body = r.json()
    assert r.status_code == 200
    assert body["succeeded"] == 1 and body["failed"] == 1
    assert body["items"][1]["error"]["code"] == "model_rejected_request"


def test_batch_size_limit():
    client, _ = client_for([chat_ok(MODEL_OUTPUT)], max_batch_size=2)
    with client:
        r = client.post("/v1/parse/batch", json={"addresses": [ADDRESS] * 3})
    assert r.status_code == 422


def test_ready():
    client, _ = client_for([chat_ok(MODEL_OUTPUT)])
    with client:
        r = client.get("/health/ready")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_unknown_route_uses_error_envelope():
    client, _ = client_for([chat_ok(MODEL_OUTPUT)])
    with client:
        r = client.post("/parse", json={"address": ADDRESS})
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "not_found"
