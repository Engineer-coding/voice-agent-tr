"""Aşama 8: OpenTelemetry izleri ve araç metrikleri."""

import base64
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from tests.test_voice_gateway import Harness, _open, _until, _utterance_pcm
from voice_agent.telemetry import tracing

_EXPORTER = InMemorySpanExporter()


@pytest.fixture
def spans() -> Iterator[InMemorySpanExporter]:
    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(_EXPORTER))
        trace.set_tracer_provider(provider)
    _EXPORTER.clear()
    yield _EXPORTER
    _EXPORTER.clear()


def _by_name(finished: tuple[ReadableSpan, ...], name: str) -> list[ReadableSpan]:
    return [s for s in finished if s.name == name]


def test_voice_turn_trace_has_steps_and_no_pii(
    spans: InMemorySpanExporter, crm_http: TestClient
) -> None:
    harness = Harness(crm_http)
    harness.stt.texts = ["Telefon numaram 0532 123 45 67, doğum tarihim 14.05.1990"]
    with TestClient(harness.app) as client:
        with _open(client)() as ws:
            _until(ws, "audio")
            ws.receive_bytes()
            ws.send_bytes(_utterance_pcm(speech_s=2.0))
            _until(ws, "turn_end")
            ws.send_json({"type": "text", "text": "Faturamı öğrenmek istiyorum"})
            _until(ws, "turn_end")
        metrics = client.get("/metrics").text

    finished = spans.get_finished_spans()
    turns = _by_name(finished, "voice.turn")
    assert [t.attributes["source"] for t in turns] == ["voice", "text"]  # type: ignore[index]
    # Her tur kendi izidir; WebSocket bağlantısının (FastAPI) izine gömülmez, ona bağlanır.
    assert all(t.parent is None for t in turns)
    assert turns[0].context.trace_id != turns[1].context.trace_id
    voice_turn = turns[0]
    for name in ("stt", "dialogue", "tts"):
        child = _by_name(finished, name)[0]
        assert child.parent is not None and child.parent.span_id == voice_turn.context.span_id
        assert child.context.trace_id == voice_turn.context.trace_id

    dialogue = _by_name(finished, "dialogue")[0]
    tool = _by_name(finished, "tool.verify_identity")[0]
    decide = _by_name(finished, "llm.decide")[0]
    assert tool.parent is not None and tool.parent.span_id == dialogue.context.span_id
    assert decide.attributes["decision"] == "tool"  # type: ignore[index]
    assert tool.attributes["allowed"] is True  # type: ignore[index]
    assert dialogue.attributes["input.value"] == (  # type: ignore[index]
        "Telefon numaram <telefon>, doğum tarihim <tarih>"
    )
    assert "<ad>" in str(dialogue.attributes["output.value"])  # type: ignore[index]
    assert _by_name(finished, "tool.get_bill")

    values = " ".join(str(v) for s in finished for v in (s.attributes or {}).values())
    for pii in ("0532 123 45 67", "05321234567", "14.05.1990", "1990-05-14", "Ayşe"):
        assert pii not in values

    assert (
        'voice_tool_calls_total{initiator="llm",outcome="ok",tool="verify_identity"} 1.0' in metrics
    )
    assert 'voice_tool_calls_total{initiator="llm",outcome="ok",tool="get_bill"} 1.0' in metrics


def test_blocked_tool_call_is_counted(spans: InMemorySpanExporter, crm_http: TestClient) -> None:
    harness = Harness(crm_http)
    with TestClient(harness.app) as client:
        with _open(client)() as ws:
            _until(ws, "reply")
            # Kural tabanlı LLM temsilciyi kimliksiz de çağırır; get_bill ise kimlik ister.
            ws.send_json({"type": "text", "text": "Faturamı söyle"})
            _until(ws, "turn_end")
        metrics = client.get("/metrics").text
    assert "voice_tool_calls_total" in metrics
    assert all(s.status.status_code.name != "ERROR" for s in spans.get_finished_spans())


def test_tracing_is_off_without_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("OTEL_EXPORTER_OTLP_ENDPOINT", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        monkeypatch.delenv(name, raising=False)
    assert tracing.setup_tracing() is False
    assert tracing.langfuse_endpoint() is None


def test_langfuse_exporter_uses_otlp_endpoint_and_basic_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    monkeypatch.setenv("LANGFUSE_HOST", "http://langfuse:3000/")
    config = tracing.langfuse_endpoint()
    assert config is not None
    endpoint, headers = config
    assert endpoint == "http://langfuse:3000/api/public/otel/v1/traces"
    token = base64.b64encode(b"pk-lf-test:sk-lf-test").decode()
    assert headers == {"Authorization": f"Basic {token}"}
