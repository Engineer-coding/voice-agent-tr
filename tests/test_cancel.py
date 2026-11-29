"""Araya girmede LLM ve araç çağrılarının gerçekten durduğunu doğrular."""

import threading
import time
from collections.abc import Callable, Iterator

import pytest

from voice_agent.dialogue.agent import DialogueAgent
from voice_agent.dialogue.cancel import CancelToken, TurnCancelled
from voice_agent.dialogue.llm import ScriptedLLM, StreamingLLM
from voice_agent.dialogue.models import LLMDecision, LLMRequest, Message, ToolCall
from voice_agent.tools.schemas import ToolName

REPLY_JSON = '{"reply": "' + "çok uzun bir yanıt " * 20 + '"}'


class SlowStreamingLLM(StreamingLLM):
    """Sağlayıcıyı taklit eder: her token 10 ms. Üretilen token sayısı maliyeti temsil eder."""

    def __init__(self) -> None:
        self.generated = 0
        self.closed = False
        super().__init__(on_tokens=self._count)
        self.billed = 0

    def _count(self, n: int) -> None:
        self.billed += n

    def stream(self, request: LLMRequest) -> Iterator[str]:
        try:
            for i in range(0, len(REPLY_JSON), 4):
                time.sleep(0.01)
                self.generated += 1
                yield REPLY_JSON[i : i + 4]
        finally:
            self.closed = True  # gerçek istemcide HTTP akışı burada kapanır


def _request() -> LLMRequest:
    from voice_agent.dialogue.models import Phase

    return LLMRequest(phase=Phase.INTENT, allowed_tools=[], messages=[])


def test_streaming_llm_completes_without_cancel() -> None:
    llm = SlowStreamingLLM()
    decision = llm.decide(_request(), cancel=CancelToken())
    assert decision.reply is not None
    assert llm.closed


def test_cancelled_stream_stops_generating_and_billing() -> None:
    llm = SlowStreamingLLM()
    token = CancelToken()
    threading.Timer(0.05, token.cancel).start()

    with pytest.raises(TurnCancelled):
        llm.decide(_request(), cancel=token)

    stopped_at = llm.generated
    total = len(range(0, len(REPLY_JSON), 4))
    assert stopped_at < total / 2
    assert llm.closed, "akış kapatılmalı, yoksa sağlayıcı üretmeye devam eder"
    time.sleep(0.1)
    assert llm.generated == stopped_at
    assert llm.billed <= stopped_at


def test_cancelled_agent_turn_adds_no_reply(make_agent: Callable[..., DialogueAgent]) -> None:
    llm = SlowStreamingLLM()
    agent = make_agent(llm)
    before = list(agent.state.messages)
    token = CancelToken()
    threading.Timer(0.05, token.cancel).start()

    with pytest.raises(TurnCancelled):
        agent.handle("Merhaba", cancel=token)

    assert agent.state.messages == [*before, Message(role="user", content="Merhaba")]


def test_tool_call_after_cancel_is_not_executed(
    make_agent: Callable[..., DialogueAgent],
) -> None:
    """LLM kararı iptalden hemen sonra gelse bile araç çalışmaz."""
    token = CancelToken()

    def decide_then_cancel(request: LLMRequest) -> LLMDecision:
        token.cancel()  # müşteri tam bu anda araya girdi
        return LLMDecision(
            tool_call=ToolCall(
                name=ToolName.VERIFY_IDENTITY,
                arguments={"phone": "05321234567", "birth_date": "1990-05-14"},
            )
        )

    agent = make_agent(ScriptedLLM([decide_then_cancel]))
    with pytest.raises(TurnCancelled):
        agent.handle("0532 123 45 67, 14.05.1990", cancel=token)
    assert agent.state.tool_log == []
    assert not agent.state.authenticated
