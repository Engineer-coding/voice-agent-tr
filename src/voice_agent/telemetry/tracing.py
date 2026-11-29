"""OpenTelemetry izleri (ADR 0009).

Her sesli tur bir izdir:

    voice.turn
    ├── stt                  (konuşma → metin)
    ├── speaker.embed        (yalnızca kimlik turlarında)
    ├── dialogue             (diyalog yöneticisi; girdi ve çıktı maskeli)
    │   ├── llm.decide       (her LLM kararı: yanıt, araç ya da niyet)
    │   └── tool.<ad>        (her araç çağrısı: izin, hata, başlatan)
    └── tts                  (bütün cümleler; ilk cümle süresi öznitelikte)

İzler OTLP/HTTP ile gönderilir:

- `OTEL_EXPORTER_OTLP_ENDPOINT` (ör. compose'daki Jaeger, `http://jaeger:4318`)
- `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST`: Langfuse'un OTLP ucu
  (`/api/public/otel`). İkisi birlikte de açık olabilir.

Hiçbiri yoksa OpenTelemetry API'si iz üretmez (maliyetsiz). Span'lere kişisel veri yazılmaz:
metinler `mask_text` ile maskelenir, ses izi ve ham ses hiç yazılmaz.
"""

import base64
import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode

from voice_agent.security.masking import mask_text

log = logging.getLogger(__name__)

SERVICE_NAME = "voice-agent-gateway"
tracer = trace.get_tracer("voice_agent")


def langfuse_endpoint() -> tuple[str, dict[str, str]] | None:
    """Langfuse OTLP ucu ve kimlik doğrulama başlığı (anahtarlar yoksa None)."""
    public = os.environ.get("LANGFUSE_PUBLIC_KEY")
    secret = os.environ.get("LANGFUSE_SECRET_KEY")
    if not (public and secret):
        return None
    host = os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com").rstrip("/")
    token = base64.b64encode(f"{public}:{secret}".encode()).decode()
    return f"{host}/api/public/otel/v1/traces", {"Authorization": f"Basic {token}"}


def setup_tracing(service_name: str = SERVICE_NAME) -> bool:
    """Ortam değişkenlerine göre dışa aktarıcıları kurar. İz gönderilecekse True."""
    exporters: list[Any] = []
    if os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        exporters.append(OTLPSpanExporter())  # uç ve başlıklar OTEL_* ortamından
    if (langfuse := langfuse_endpoint()) is not None:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        endpoint, headers = langfuse
        exporters.append(OTLPSpanExporter(endpoint=endpoint, headers=headers))
    if not exporters:
        return False

    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    for exporter in exporters:
        provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    log.info("İzler gönderiliyor: %d dışa aktarıcı", len(exporters))
    return True


def set_text(span: Span, key: str, text: str, names: tuple[str | None, ...] = ()) -> None:
    """Metin özniteliği her zaman maskeli yazılır."""
    if span.is_recording():
        span.set_attribute(key, mask_text(text, names))


@contextmanager
def span(name: str, **attributes: Any) -> Iterator[Span]:
    """Hata olursa span'e işlenir; iptal (`TurnCancelled`, `CancelledError`) hata sayılmaz."""
    with tracer.start_as_current_span(
        name,
        attributes={k: v for k, v in attributes.items() if v is not None},
        record_exception=False,
        set_status_on_exception=False,
    ) as current:
        try:
            yield current
        except BaseException as exc:
            if type(exc).__name__ in {"TurnCancelled", "CancelledError"}:
                current.set_attribute("cancelled", True)
            else:
                current.set_status(Status(StatusCode.ERROR, type(exc).__name__))
                current.set_attribute("error.type", type(exc).__name__)
            raise
