"""Yerel açık kaynak LLM: Ollama (ADR 0010).

Ücretsizdir, API anahtarı istemez ve veri makineden çıkmaz. Kural tabanlı "LLM" varsayılan
kalır; `LLM_BACKEND=ollama` ile seçilir.

Güvenlik bu sınıfa dayanmaz: izin listesi, onay ve kimlik kodda (`policy.py`, `agent.py`). Yine de
iyi niyetli modelin doğru davranması için:

- Geçmiş `prompt.py` ile gider: araç sonuçları kaçışlı veri zarfında, müşteri etiket taklit
  edemez.
- Çıktı, Ollama'nın yapılandırılmış çıktı desteğiyle (`format`: JSON şeması) `LLMDecision`
  biçimine kısıtlanır. Şemadaki araç adları yalnızca o aşamada izinli olanlardır; model başka bir
  aracın adını üretemez. Argümanlar yine de yürütücüde Pydantic ile doğrulanır.
- Geçersiz çıktı hiçbir aracı çalıştırmaz: güvenli bir "tekrar eder misiniz" yanıtına düşer.
- Akış her parçada iptal kontrolüyle okunur; araya girmede HTTP bağlantısı kapanır ve Ollama
  üretimi bırakır.
"""

import json
import logging
import os
from collections.abc import Callable, Iterator
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, ClassVar

import httpx
from pydantic import ValidationError

from voice_agent.dialogue.llm import LLM, StreamingLLM
from voice_agent.dialogue.models import Intent, LLMDecision, LLMRequest
from voice_agent.dialogue.prompt import ChatMessage

log = logging.getLogger(__name__)

DEFAULT_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen3:30b-a3b-instruct-2507-q4_K_M"
FALLBACK_REPLY = "Sizi tam anlayamadım, tekrar eder misiniz?"

DECISION_RULES = """\
Yanıtını YALNIZCA şu JSON nesnesiyle ver: {"reply": ..., "tool_call": ..., "intent": ...}
- "reply": müşteriye söylenecek kısa Türkçe metin ya da null.
- "tool_call": {"name": araç adı, "arguments": {...}} ya da null. Yalnızca aşağıdaki araçlar.
- "intent": müşteri yeni bir konu açtıysa "billing" (fatura), "package_change" (paket
  değişikliği) ya da "fault_report" (arıza); yoksa null.
Aynı anda hem reply hem tool_call verme. Bilgi gerekiyorsa önce aracı çağır, sonucu gelince
müşteriye söyle. Kimlik doğrulanmadıysa telefon numarası (05 ile başlayan 11 hane) ve doğum
tarihi (YYYY-AA-GG) iste; ikisi de varsa verify_identity çağır. Kimlik doğrulandıktan sonra
müşteri fatura, paket ya da arıza derse intent ver. Paket değişikliğinde önce list_packages,
müşteri paketi seçince select_package çağır; onayı sen isteme, sistem ister.
"""


def _strip(schema: Any) -> Any:
    """Pydantic şemasından dilbilgisine dönüşmesi gerekmeyen alanları atar."""
    if isinstance(schema, dict):
        return {k: _strip(v) for k, v in schema.items() if k not in {"title", "description"}}
    if isinstance(schema, list):
        return [_strip(v) for v in schema]
    return schema


def decision_schema(request: LLMRequest) -> dict[str, Any]:
    """Bu aşamanın `LLMDecision` şeması: araç adı yalnızca izinli araçlardan biri olabilir."""
    calls: list[dict[str, Any]] = [
        {
            "type": "object",
            "properties": {
                "name": {"const": str(spec.name)},
                "arguments": _strip(deepcopy(spec.parameters)),
            },
            "required": ["name", "arguments"],
        }
        for spec in request.allowed_tools
    ]
    return {
        "type": "object",
        "properties": {
            "reply": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "tool_call": {"anyOf": [*calls, {"type": "null"}]},
            "intent": {"anyOf": [{"enum": [str(i) for i in Intent]}, {"type": "null"}]},
        },
        "required": ["reply", "tool_call", "intent"],
    }


def tool_guide(request: LLMRequest) -> str:
    if not request.allowed_tools:
        return "Bu aşamada araç yok; yalnızca reply ya da intent ver.\n"
    lines = ["Araçlar:"]
    for spec in request.allowed_tools:
        params = json.dumps(_strip(spec.parameters).get("properties", {}), ensure_ascii=False)
        lines.append(f"- {spec.name}: {spec.description} Argümanlar: {params}")
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class CallStats:
    """Ollama'nın her çağrının sonunda bildirdiği süreler (ölçüm için; metin içermez)."""

    total_s: float
    prompt_tokens: int
    prompt_s: float
    output_tokens: int
    output_s: float

    @classmethod
    def from_event(cls, event: dict[str, Any]) -> "CallStats":
        ns = 1e-9
        return cls(
            total_s=event.get("total_duration", 0) * ns,
            prompt_tokens=event.get("prompt_eval_count", 0),
            prompt_s=event.get("prompt_eval_duration", 0) * ns,
            output_tokens=event.get("eval_count", 0),
            output_s=event.get("eval_duration", 0) * ns,
        )


class OllamaLLM(StreamingLLM):
    # Bütün örneklerin çağrıları (değerlendirme raporu için).
    stats: ClassVar[list[CallStats]] = []

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        url: str = DEFAULT_URL,
        client: httpx.Client | None = None,
        options: dict[str, Any] | None = None,
        think: bool | None = None,
        on_tokens: Callable[[int], None] | None = None,
    ) -> None:
        super().__init__(on_tokens)
        self.model = model
        self.url = url.rstrip("/")
        self.client = client or httpx.Client(timeout=httpx.Timeout(300.0, connect=5.0))
        # Kısa, tutarlı yanıtlar: sıcaklık 0; bağlam penceresi bir görüşmeye yeter.
        self.options = {"temperature": 0, "num_ctx": 8192, **(options or {})}
        self.think = think

    def messages(self, request: LLMRequest) -> list[ChatMessage]:  # type: ignore[override]
        rendered = super().messages(request)
        rendered[0] = {
            "role": "system",
            "content": rendered[0]["content"] + "\n" + DECISION_RULES + tool_guide(request),
        }
        return rendered

    def payload(self, request: LLMRequest) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": self.messages(request),
            "format": decision_schema(request),
            "stream": True,
            "options": self.options,
            "keep_alive": "30m",
        }
        if self.think is not None:
            body["think"] = self.think
        return body

    def stream(self, request: LLMRequest) -> Iterator[str]:
        with self.client.stream("POST", f"{self.url}/api/chat", json=self.payload(request)) as resp:
            if resp.status_code >= 400:
                resp.read()
                raise RuntimeError(f"Ollama {resp.status_code}: {resp.text[:200]}")
            for line in resp.iter_lines():
                if not line:
                    continue
                event = json.loads(line)
                if error := event.get("error"):
                    raise RuntimeError(f"Ollama: {error}")
                if chunk := event.get("message", {}).get("content"):
                    yield chunk
                if event.get("done"):
                    self.stats.append(CallStats.from_event(event))
                    return

    def parse(self, text: str) -> LLMDecision:
        try:
            data = json.loads(text)
            if isinstance(data, dict) and data.get("reply") is not None and data.get("tool_call"):
                data["reply"] = None  # model ikisini birden verdiyse önce araç
            return LLMDecision.model_validate(data)
        except (json.JSONDecodeError, ValidationError, TypeError) as exc:
            # Geçersiz çıktı hiçbir aracı çalıştırmaz; içerik loglanmaz (kişisel veri olabilir).
            log.warning(
                "Ollama çıktısı geçersiz (%s), güvenli yanıta düşülüyor", type(exc).__name__
            )
            return LLMDecision(reply=FALLBACK_REPLY)


def llm_factory_from_env() -> Callable[[], LLM]:
    """`LLM_BACKEND` (rule|ollama) ve `OLLAMA_*` ortamına göre LLM üreticisi."""
    from voice_agent.dialogue.rule_based import RuleBasedLLM

    backend = os.environ.get("LLM_BACKEND", "rule").lower()
    if backend == "rule":
        return RuleBasedLLM
    if backend != "ollama":
        raise ValueError(f"Bilinmeyen LLM_BACKEND: {backend}")
    model = os.environ.get("OLLAMA_MODEL", DEFAULT_MODEL)
    url = os.environ.get("OLLAMA_URL", DEFAULT_URL)
    think_env = os.environ.get("OLLAMA_THINK")
    think = None if think_env is None else think_env not in {"0", "false"}
    client = httpx.Client(timeout=httpx.Timeout(300.0, connect=5.0))
    log.info("LLM: Ollama %s (%s)", model, url)
    return lambda: OllamaLLM(model=model, url=url, client=client, think=think)
