"""LLM arayüzü. Sağlayıcıdan bağımsızdır; testler betikli bir sahte LLM kullanır."""

from collections.abc import Callable, Iterator, Sequence
from typing import Protocol

from voice_agent.dialogue.cancel import CancelToken
from voice_agent.dialogue.models import ConversationState, LLMDecision, LLMRequest, ToolSpec
from voice_agent.dialogue.policy import ALLOWED_TOOLS
from voice_agent.dialogue.prompt import ChatMessage, render_messages
from voice_agent.tools.schemas import TOOL_ARGS


class LLM(Protocol):
    def decide(self, request: LLMRequest, cancel: CancelToken | None = None) -> LLMDecision:
        """Verilen duruma göre yanıt, araç çağrısı veya niyet üretir.

        `cancel` iptal edilirse uygulama üretimi durdurmalı ve `TurnCancelled` fırlatmalıdır.
        """
        ...


class StreamingLLM:
    """Akışlı sağlayıcılar için temel: çıktı parça parça gelir, her parçada iptal kontrol edilir.

    İptal edilince akış üreteci kapatılır (`close`), sağlayıcı istemcisi bağlantıyı keser ve
    üretim (ve çıktı token maliyeti) durur. Alt sınıflar `stream` ve `parse` yazar.
    """

    def __init__(self, on_tokens: Callable[[int], None] | None = None) -> None:
        self.on_tokens = on_tokens

    def stream(self, request: LLMRequest) -> Iterator[str]:
        """Alt sınıf `self.messages(request)` çıktısını sağlayıcıya gönderir."""
        raise NotImplementedError

    @staticmethod
    def messages(request: LLMRequest) -> list[ChatMessage]:
        """Sistem mesajı ve geçmiş; araç sonuçları veri zarfında (`prompt.py`)."""
        return render_messages(request)

    def parse(self, text: str) -> LLMDecision:
        return LLMDecision.model_validate_json(text)

    def decide(self, request: LLMRequest, cancel: CancelToken | None = None) -> LLMDecision:
        chunks: list[str] = []
        stream = self.stream(request)
        try:
            for chunk in stream:
                if cancel is not None:
                    cancel.raise_if_cancelled()
                chunks.append(chunk)
                if self.on_tokens:
                    self.on_tokens(1)
        finally:
            if hasattr(stream, "close"):
                stream.close()
        return self.parse("".join(chunks))


def tool_specs(state: ConversationState) -> list[ToolSpec]:
    """Yalnızca mevcut aşamada izinli araçların tanımlarını döndürür."""
    specs: list[ToolSpec] = []
    for name in sorted(ALLOWED_TOOLS[state.phase]):
        model = TOOL_ARGS[name]
        specs.append(
            ToolSpec(
                name=name,
                description=(model.__doc__ or "").strip(),
                parameters=model.model_json_schema(),
            )
        )
    return specs


def build_request(state: ConversationState) -> LLMRequest:
    return LLMRequest(
        phase=state.phase,
        allowed_tools=tool_specs(state),
        messages=list(state.messages),
        customer_name=state.customer_name,
        authenticated=state.authenticated,
    )


Step = LLMDecision | Callable[[LLMRequest], LLMDecision]


class ScriptedLLM:
    """Önceden yazılmış kararları sırayla döndürür. Gelen istekleri kaydeder."""

    def __init__(self, steps: Sequence[Step]) -> None:
        self._steps = list(steps)
        self.requests: list[LLMRequest] = []

    def decide(self, request: LLMRequest, cancel: CancelToken | None = None) -> LLMDecision:
        self.requests.append(request)
        if not self._steps:
            raise AssertionError("ScriptedLLM: beklenmeyen ek çağrı")
        step = self._steps.pop(0)
        return step(request) if callable(step) else step
