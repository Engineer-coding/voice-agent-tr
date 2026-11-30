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
import re
from collections.abc import Callable, Iterator
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, ClassVar

import httpx
from pydantic import ValidationError

from voice_agent.dialogue.agent import INTENT_SWITCH_PHASES
from voice_agent.dialogue.cancel import CancelToken
from voice_agent.dialogue.llm import LLM, StreamingLLM
from voice_agent.dialogue.models import INTENT_PHASE, Intent, LLMDecision, LLMRequest, ToolSpec
from voice_agent.dialogue.policy import ALLOWED_TOOLS
from voice_agent.dialogue.prompt import (
    SYSTEM_RULES,
    TOOL_TAG,
    ChatMessage,
    render_messages,
    session_status,
)
from voice_agent.tools.schemas import TOOL_ARGS, ToolName

log = logging.getLogger(__name__)

DEFAULT_URL = "http://localhost:11434"
# 16 GB RAM, GPU yok: ölçümde en iyi sonuç (ADR 0010). 32 GB varsa qwen3:30b-a3b denenebilir.
DEFAULT_MODEL = "qwen3:4b"
FALLBACK_REPLY = "Sizi tam anlayamadım, tekrar eder misiniz?"

DECISION_RULES = """\
Yanıtını YALNIZCA şu JSON nesnesiyle ver: {"intent": ..., "tool_call": ..., "reply": ...}
- "intent": müşteri yeni bir konu açtıysa "billing" (fatura), "package_change" (paket
  değişikliği) ya da "fault_report" (arıza); yoksa null. Konu açıldıysa tool_call ve reply null
  olsun: sistem seni o konunun araçlarıyla yeniden çağırır.
- "tool_call": {"name": araç adı, "arguments": {...}} ya da null. Yalnızca aşağıdaki araçlar.
- "reply": müşteriye söylenecek kısa Türkçe metin ya da null. Tutarları araç sonucundaki gibi,
  Türkçe biçimde söyle: "752.20" -> "752,20 TL"; fatura kalemlerinin adlarını da söyle.
Aynı anda hem reply hem tool_call verme. Bilgi gerekiyorsa önce aracı çağır, sonucu gelince
müşteriye söyle. Kimlik doğrulanmadıysa telefon numarası (05 ile başlayan 11 hane) ve doğum
tarihi iste; ikisi de varsa verify_identity çağır. Doğum tarihini YYYY-AA-GG biçimine çevir:
"14.05.1990", "14/05/1990" ve "14 Mayıs 1990" -> "1990-05-14". Kimlik doğrulandıktan sonra
müşteri fatura, paket ya da arıza derse intent ver. Faturayla ilgili her soruda (tutar, neden
yüksek, kalemler) get_bill çağır; dönem söylenmediyse "period": null (son fatura). Paket
değişikliğinde önce list_packages, müşteri paketi seçince select_package çağır; onayı sen
isteme, sistem ister. transfer_to_agent yalnızca müşteri temsilci isterse ya da istek
araçlarla karşılanamıyorsa.
"""


def _strip(schema: Any) -> Any:
    """Pydantic şemasından dilbilgisine dönüşmesi gerekmeyen alanları atar."""
    if isinstance(schema, dict):
        return {k: _strip(v) for k, v in schema.items() if k not in {"title", "description"}}
    if isinstance(schema, list):
        return [_strip(v) for v in schema]
    return schema


def decision_schema(request: LLMRequest) -> dict[str, Any]:
    """Bu aşamanın `LLMDecision` şeması: araç adı yalnızca izinli araçlardan biri olabilir.

    Son mesaj bir araç sonucuysa yalnızca yanıt verilebilir: küçük modeller aynı aracı
    döngüde yeniden çağırıyordu. Kural tabanlı politika da araç sonucundan sonra hep yanıt verir.
    """
    if request.messages and request.messages[-1].role == "tool":
        return {
            "type": "object",
            "properties": {
                "intent": {"type": "null"},
                "tool_call": {"type": "null"},
                "reply": {"type": "string", "minLength": 1},
            },
            "required": ["intent", "tool_call", "reply"],
        }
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
        # Sıra önemli: model önce konuyu, sonra aracı, en son yanıtı üretir.
        "properties": {
            "intent": {"anyOf": [{"enum": [str(i) for i in Intent]}, {"type": "null"}]},
            "tool_call": {"anyOf": [*calls, {"type": "null"}]},
            "reply": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        },
        "required": ["intent", "tool_call", "reply"],
    }


def _llm_tools() -> list[ToolSpec]:
    """LLM'in herhangi bir aşamada görebileceği araçlar (sistem araçları hariç)."""
    names = sorted({name for tools in ALLOWED_TOOLS.values() for name in tools})
    return [
        ToolSpec(
            name=name,
            description=(TOOL_ARGS[name].__doc__ or "").strip(),
            parameters=TOOL_ARGS[name].model_json_schema(),
        )
        for name in names
    ]


def _all_tools_text() -> str:
    lines = ["Araçlar (her aşamada yalnızca izinli olanları kullanabilirsin):"]
    for spec in _llm_tools():
        params = json.dumps(_strip(spec.parameters).get("properties", {}), ensure_ascii=False)
        lines.append(f"- {spec.name}: {spec.description} Argümanlar: {params}")
    return "\n".join(lines) + "\n"


def tool_guide(request: LLMRequest) -> str:
    """Değişen kısım: yalnızca izinli araç adları (açıklamalar sabit sistem mesajında)."""
    if not request.allowed_tools:
        return "Bu aşamada araç yok; yalnızca reply ya da intent ver.\n"
    return (
        "Şu an çağırabileceğin araçlar: " + ", ".join(s.name for s in request.allowed_tools) + "\n"
    )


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


STATIC_SYSTEM = SYSTEM_RULES.format(tag=TOOL_TAG) + "\n" + DECISION_RULES + _all_tools_text()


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
        """Önbelleğe uygun sıra: sabit sistem mesajı + geçmiş + değişen durum en sonda.

        Ollama bir önceki isteğin ortak önekini yeniden kullanır. Aşama ve izinli araçlar
        sistem mesajının başında olsaydı her aşama değişiminde bütün prompt baştan işlenirdi
        (4 vCPU'da ~870 token için ~10 sn).
        """
        history = render_messages(request)[1:]
        status = session_status(request) + tool_guide(request)
        return [
            {"role": "system", "content": STATIC_SYSTEM},
            *history,
            {"role": "system", "content": status},
        ]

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

    def decide(self, request: LLMRequest, cancel: CancelToken | None = None) -> LLMDecision:
        return normalize(super().decide(request, cancel), request)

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


def normalize(decision: LLMDecision, request: LLMRequest) -> LLMDecision:
    """Konu değişikliğini durum makinesinin beklediği biçime getirir.

    Küçük modeller "intent" ile birlikte bir yanıt da yazıyor ("Faturanıza bakıyorum"); yanıt
    turu bitirdiği için yeni aşamanın aracı hiç çağrılmıyordu. Burada:
    - zaten o konudaysa niyet atılır (döngü olmasın),
    - gerçek bir konu değişikliğinde yanıt ve temsilciye aktarma atılır; durum makinesi yeni aşamanın araçlarıyla
      modele yeniden sorar.
    Güvenlik buna dayanmaz: aşama değişimi ve araç izinleri yine `agent.py` / `policy.py`'de.
    """
    decision = _clean_phone(decision)
    intent = decision.intent
    if intent is None:
        return decision
    switches = request.authenticated and request.phase in INTENT_SWITCH_PHASES
    if not switches or INTENT_PHASE[intent] == request.phase:
        if decision.reply is None and decision.tool_call is None:
            return LLMDecision(reply=FALLBACK_REPLY)  # boş karar döngü yaratmasın
        return decision.model_copy(update={"intent": None})
    call = decision.tool_call
    if call is None or call.name == ToolName.TRANSFER_TO_AGENT:
        # Konu değişiminde (INTENT aşamasında tek araç temsilciye aktarmadır) küçük modeller
        # aktarmayı seçiyordu; yeni aşamada asıl araçlarla yeniden sorulur.
        return LLMDecision(intent=intent)
    return decision


_PHONE_PUNCT = re.compile(r"[\s().-]")


def _clean_phone(decision: LLMDecision) -> LLMDecision:
    """ "0532 123 45 67", "+90 532 ..." gibi yazımları 05XXXXXXXXX'e indirir.

    Yalnızca biçim temizliğidir: sonuç yine `VerifyIdentityArgs` ile doğrulanır.
    """
    call = decision.tool_call
    if call is None or call.name != ToolName.VERIFY_IDENTITY:
        return decision
    phone = call.arguments.get("phone")
    if not isinstance(phone, str):
        return decision
    digits = _PHONE_PUNCT.sub("", phone)
    if digits.startswith("+90"):
        digits = "0" + digits[3:]
    elif digits.startswith("90") and len(digits) == 12:
        digits = "0" + digits[2:]
    elif digits.startswith("5") and len(digits) == 10:
        digits = "0" + digits
    if not re.fullmatch(r"05\d{9}", digits):
        return decision
    arguments = {**call.arguments, "phone": digits}
    return decision.model_copy(
        update={"tool_call": call.model_copy(update={"arguments": arguments})}
    )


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
