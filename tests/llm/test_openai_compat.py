import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from llm.base import BackendError, Sampling
from llm.openai_compat import OpenAICompatBackend

MESSAGES = [{"role": "system", "content": "rules"}, {"role": "user", "content": "Round 1 of 50."}]


def ok_body(content="<move>DEFECT</move>", **message_extra):
    return {
        "id": "cmpl-1", "model": "served-model-snapshot", "system_fingerprint": "fp_1",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": content, **message_extra}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


class FakeServer:
    """Local OpenAI-style server. Queue (status, json_body, headers) replies; requests are recorded."""

    def __init__(self):
        self.replies: list[tuple[int, dict, dict]] = []
        self.requests: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers["Content-Length"])
                outer.requests.append({
                    "path": self.path,
                    "headers": dict(self.headers),
                    "body": json.loads(self.rfile.read(length)),
                })
                status, body, headers = outer.replies.pop(0)
                payload = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                for k, v in headers.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self.httpd.server_port}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def queue(self, status=200, body=None, headers=None):
        self.replies.append((status, body if body is not None else ok_body(), headers or {}))


@pytest.fixture
def server():
    s = FakeServer()
    yield s
    s.httpd.shutdown()


def make_backend(server, sleeps=None, **kw):
    sleeps = sleeps if sleeps is not None else []
    return OpenAICompatBackend("test-model", server.base_url, "org/model", sleep=sleeps.append, **kw)


def test_request_payload_and_response_parsing(server):
    server.queue(body=ok_body("<move>COOPERATE</move>", reasoning_content="thinking..."))
    backend = make_backend(server, extra_body={"chat_template_kwargs": {"enable_thinking": True}})
    c = backend.complete(MESSAGES, Sampling(temperature=1.0, max_tokens=256))

    req = server.requests[0]
    assert req["path"] == "/v1/chat/completions"
    assert req["body"] == {
        "model": "org/model", "messages": MESSAGES, "temperature": 1.0, "max_tokens": 256,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    assert c.text == "<move>COOPERATE</move>"
    assert c.reasoning == "thinking..."
    assert c.model_id == "served-model-snapshot"
    assert c.finish_reason == "stop"
    assert c.usage["total_tokens"] == 15
    assert c.request == req["body"]
    assert c.extra == {"system_fingerprint": "fp_1", "id": "cmpl-1"}
    assert c.attempts == 1


def test_newer_vllm_reasoning_field(server):
    server.queue(body=ok_body(reasoning="thoughts"))
    assert make_backend(server).complete(MESSAGES).reasoning == "thoughts"


def test_null_content_becomes_empty_string(server):
    server.queue(body=ok_body(content=None))
    assert make_backend(server).complete(MESSAGES).text == ""


def test_seed_sent_only_with_capability(server):
    server.queue()
    server.queue()
    make_backend(server).complete(MESSAGES, Sampling(seed=42))
    make_backend(server, capabilities={"seed"}).complete(MESSAGES, Sampling(seed=42))
    assert "seed" not in server.requests[0]["body"]
    assert server.requests[1]["body"]["seed"] == 42


def test_default_sampling_used_when_none_given(server):
    server.queue()
    make_backend(server, default_sampling=Sampling(temperature=0.0, max_tokens=99)).complete(MESSAGES)
    body = server.requests[0]["body"]
    assert body["temperature"] == 0.0 and body["max_tokens"] == 99


def test_api_key_read_from_environment(server, monkeypatch):
    monkeypatch.setenv("TEST_API_KEY", "sk-test")
    server.queue()
    make_backend(server, api_key_env="TEST_API_KEY").complete(MESSAGES)
    assert server.requests[0]["headers"]["Authorization"] == "Bearer sk-test"


def test_missing_api_key_fails_before_sending(server, monkeypatch):
    monkeypatch.delenv("TEST_API_KEY", raising=False)
    with pytest.raises(BackendError, match="TEST_API_KEY"):
        make_backend(server, api_key_env="TEST_API_KEY").complete(MESSAGES)
    assert server.requests == []


def test_retries_transient_errors_with_backoff(server):
    sleeps = []
    server.queue(503, {"error": "busy"})
    server.queue(429, {"error": "slow down"}, {"Retry-After": "7"})
    server.queue()
    c = make_backend(server, sleeps).complete(MESSAGES)
    assert c.text == "<move>DEFECT</move>"
    assert c.attempts == 3
    assert len(sleeps) == 2
    assert 1.0 <= sleeps[0] <= 2.0          # first backoff: base 2s with jitter
    assert sleeps[1] == 7.0                 # Retry-After honoured


def test_client_errors_not_retried(server):
    server.queue(400, {"error": "bad request"})
    with pytest.raises(BackendError, match="HTTP 400"):
        make_backend(server).complete(MESSAGES)
    assert len(server.requests) == 1


def test_gives_up_after_max_attempts(server):
    sleeps = []
    for _ in range(3):
        server.queue(500, {"error": "boom"})
    with pytest.raises(BackendError, match="gave up after 3 attempts"):
        make_backend(server, sleeps, max_attempts=3).complete(MESSAGES)
    assert len(server.requests) == 3 and len(sleeps) == 2


def test_unreachable_server_raises_backend_error():
    sleeps = []
    backend = OpenAICompatBackend("x", "http://127.0.0.1:9/v1", "m", max_attempts=2,
                                  timeout_s=2, sleep=sleeps.append)
    with pytest.raises(BackendError, match="gave up after 2 attempts"):
        backend.complete(MESSAGES)


def test_malformed_response(server):
    server.queue(body={"unexpected": True})
    with pytest.raises(BackendError, match="malformed"):
        make_backend(server).complete(MESSAGES)


def test_provider_is_recorded(server):
    server.queue(body={**ok_body(), "provider": "DeepSeek"})
    assert make_backend(server).complete(MESSAGES).provider == "DeepSeek"


def test_error_inside_a_200_response_is_retried(server):
    server.queue(body={"error": {"code": 502, "message": "upstream failed"}})
    server.queue(body={"choices": [{"error": {"code": 503, "message": "overloaded"}}]})
    server.queue(body=ok_body())
    backend = make_backend(server, max_attempts=3)
    assert backend.complete(MESSAGES).attempts == 3


def test_out_of_credits_inside_a_200_response_fails_at_once(server):
    server.queue(body={"error": {"code": 402, "message": "insufficient credits"}})
    with pytest.raises(BackendError, match="402"):
        make_backend(server, max_attempts=3).complete(MESSAGES)


def test_ssl_error_is_retried(server, monkeypatch):
    import ssl
    import urllib.request
    real, calls = urllib.request.urlopen, []

    def flaky(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise ssl.SSLError(1, "[SSL: SSLV3_ALERT_BAD_RECORD_MAC] sslv3 alert bad record mac")
        return real(*a, **k)

    monkeypatch.setattr(urllib.request, "urlopen", flaky)
    server.queue()
    assert make_backend(server, max_attempts=3).complete(MESSAGES).attempts == 2
