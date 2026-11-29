"""Araya girme ve sıra alma: duraklat → onayla → iptal; gürültüde devam; cümle devamı."""

import json
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.testclient import WebSocketTestSession

from tests.fakes import FAST_AUDIO_LIMITS, FakeSTT, FakeTTS, tone
from tests.test_cancel import SlowStreamingLLM
from voice_agent.audio.io import float_to_pcm16
from voice_agent.audio.vad import SAMPLE_RATE, EnergyVAD
from voice_agent.dialogue.llm import LLM
from voice_agent.dialogue.rule_based import RuleBasedLLM
from voice_agent.gateway.app import create_app
from voice_agent.gateway.engine import Engine
from voice_agent.gateway.sessions import MemorySessionStore
from voice_agent.gateway.voice import INTERRUPTED_MARK

IDENTITY = "0532 123 45 67, 14.05.1990"


def _pcm(speech_s: float, silence_s: float = 0.9, lead_s: float = 0.0) -> bytes:
    parts = [
        np.zeros(int(lead_s * SAMPLE_RATE), dtype=np.float32),
        tone(speech_s, SAMPLE_RATE).samples,
        np.zeros(int(silence_s * SAMPLE_RATE), dtype=np.float32),
    ]
    return float_to_pcm16(np.concatenate(parts))


class Harness:
    def __init__(self, crm_http: TestClient, llm: LLM | None = None) -> None:
        self.stt = FakeSTT([])
        # Kelime başına 0,5 sn: karşılama ~8 sn sürer, müşteri araya girebilir.
        self.tts = FakeTTS(seconds_per_word=0.5)
        self.store = MemorySessionStore()
        self.llm = llm
        engine = Engine(
            stt=self.stt,
            tts=self.tts,
            vad_factory=EnergyVAD,
            crm_http=crm_http,
            llm_factory=(lambda: llm) if llm is not None else RuleBasedLLM,
        )
        self.app = create_app(
            engine_factory=lambda: engine,
            store=self.store,
            load_in_background=False,
            client_dir=None,
            limits=FAST_AUDIO_LIMITS,
        )


@pytest.fixture
def harness(crm_http: TestClient) -> Harness:
    return Harness(crm_http)


@pytest.fixture
def client(harness: Harness) -> Iterator[TestClient]:
    with TestClient(harness.app) as c:
        yield c


def _until(ws: WebSocketTestSession, kind: str, state: str | None = None) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []
    while True:
        message = ws.receive()
        if message.get("bytes") is not None:
            continue
        payload: dict[str, Any] = json.loads(message["text"])
        seen.append(payload)
        if payload["type"] == kind and (state is None or payload.get("state") == state):
            return seen


def _greeted(ws: WebSocketTestSession) -> str:
    session_id: str = ws.receive_json()["session_id"]
    _until(ws, "audio")
    ws.receive_bytes()
    return session_id


def _kinds(events: list[dict[str, Any]]) -> list[str]:
    return [e["type"] if e["type"] != "vad" else e["state"] for e in events]


def test_speech_over_assistant_pauses_then_cancels(client: TestClient, harness: Harness) -> None:
    harness.stt.texts = [IDENTITY]
    with client.websocket_connect("/ws/voice") as ws:
        session_id = _greeted(ws)
        ws.send_bytes(_pcm(1.2))  # sustained_s üstü: içerik beklenmeden iptal
        events = _until(ws, "turn_end")

    kinds = _kinds(events)
    assert kinds.index("speech_start") < kinds.index("pause") < kinds.index("speech_confirmed")
    assert kinds.index("speech_confirmed") < kinds.index("cancel") < kinds.index("transcript")
    assert "resume" not in kinds

    metrics = client.get("/metrics").text
    assert 'voice_interruptions_total{outcome="cancel"} 1.0' in metrics
    assert "voice_barge_in_seconds_count 1.0" in metrics
    # Tepki: 0,2 sn konuşma + işleme; < 0,3 sn kovasında olmalı.
    assert 'voice_barge_in_seconds_bucket{le="0.3"} 1.0' in metrics

    # Karşılamanın duyulmayan kısmı geçmişten çıkarıldı.
    import asyncio

    state = asyncio.run(harness.store.load(session_id))
    assert state is not None
    greeting = state.messages[0]
    assert greeting.role == "assistant"
    assert greeting.content == f"Merhaba, müşteri hizmetlerine hoş geldiniz. {INTERRUPTED_MARK}"


def test_sustained_speech_cancels_before_customer_finishes(
    client: TestClient, harness: Harness
) -> None:
    """Uzun araya girmede iptal, müşterinin cümlesi bitmeden gelir."""
    harness.stt.texts = [IDENTITY]
    with client.websocket_connect("/ws/voice") as ws:
        _greeted(ws)
        ws.send_bytes(_pcm(1.3))
        events = _until(ws, "turn_end")

    kinds = _kinds(events)
    assert kinds.index("pause") < kinds.index("speech_sustained") < kinds.index("cancel")
    assert kinds.index("cancel") < kinds.index("speech_end")
    assert len(harness.stt.durations) == 1


@pytest.mark.parametrize("heard", ["Evet.", "Hı hı", "tamam, tamam", ""])
def test_short_backchannel_resumes_assistant(
    client: TestClient, harness: Harness, heard: str
) -> None:
    """Onay eşiğini geçen ama kısa "Evet." asistanı kesmez; içerik STT ile kontrol edilir."""
    harness.stt.texts = [heard]
    with client.websocket_connect("/ws/voice") as ws:
        _greeted(ws)
        ws.send_bytes(_pcm(0.7))
        events = _until(ws, "resume")

    kinds = [k for k in _kinds(events) if k != "audio"]  # karşılamanın sonraki cümleleri
    assert kinds == ["speech_start", "pause", "speech_confirmed", "speech_end", "resume"]
    assert "transcript" not in kinds
    assert 'voice_interruptions_total{outcome="resume"} 1.0' in client.get("/metrics").text


def test_short_answer_over_assistant_becomes_turn(client: TestClient, harness: Harness) -> None:
    """Kısa ama geri bildirim olmayan konuşma iptal eder ve STT tekrar çalışmadan tur olur."""
    harness.stt.texts = [IDENTITY]
    with client.websocket_connect("/ws/voice") as ws:
        _greeted(ws)
        ws.send_bytes(_pcm(0.7))
        events = _until(ws, "turn_end")

    kinds = _kinds(events)
    assert kinds.index("speech_end") < kinds.index("resume")  # STT beklenmez
    assert kinds.index("resume") < kinds.index("cancel") < kinds.index("transcript")
    assert next(e for e in events if e["type"] == "transcript")["text"] == IDENTITY
    assert len(harness.stt.durations) == 1


@pytest.mark.parametrize(("speech_s", "end_event"), [(0.2, "noise_end"), (0.35, "speech_end")])
def test_cough_or_backchannel_resumes_assistant(
    client: TestClient, harness: Harness, speech_s: float, end_event: str
) -> None:
    """Öksürük (kısa) ya da "hı hı" (onay eşiğinin altında) asistanı yalnızca duraklatır."""
    with client.websocket_connect("/ws/voice") as ws:
        _greeted(ws)
        ws.send_bytes(_pcm(speech_s))
        events = _until(ws, "resume")

    kinds = _kinds(events)
    assert kinds == ["speech_start", "pause", end_event, "resume"]
    assert harness.stt.durations == []  # STT hiç çağrılmadı, tur başlamadı
    assert 'voice_interruptions_total{outcome="resume"} 1.0' in client.get("/metrics").text


def test_customer_continuing_after_short_pause_is_one_turn(
    client: TestClient, harness: Harness
) -> None:
    """Konuşma sonu kararından hemen sonra müşteri devam ederse iki parça tek tur olur."""
    harness.tts.seconds_per_word = 0.0001  # karşılama hemen biter: araya girme değil
    # İlk parçanın STT'si iptalden önce başlamış olabilir; sonucu kullanılmaz.
    harness.stt.texts = ["yarım cümle", IDENTITY]
    with client.websocket_connect("/ws/voice") as ws:
        _greeted(ws)
        first = _pcm(0.6, silence_s=0.65)
        second = _pcm(0.6, silence_s=0.9)
        ws.send_bytes(first + second)
        events = _until(ws, "turn_end")

    assert [e["text"] for e in events if e["type"] == "transcript"] == [IDENTITY]
    assert harness.stt.durations[-1] > 1.5  # iki parça birleşti
    assert 'voice_interruptions_total{outcome="merge"} 1.0' in client.get("/metrics").text


def test_barge_in_stops_streaming_llm(crm_http: TestClient) -> None:
    """Müşteri, LLM yanıt üretirken konuşursa üretim durur ve yanıt gönderilmez."""
    llm = SlowStreamingLLM()
    harness = Harness(crm_http, llm=llm)
    harness.tts.seconds_per_word = 0.0001
    with TestClient(harness.app) as client, client.websocket_connect("/ws/voice") as ws:
        _greeted(ws)
        ws.send_json({"type": "text", "text": "Merhaba"})
        _until(ws, "transcript")
        ws.send_bytes(_pcm(0.8, silence_s=0.0))  # onay eşiğini geçen konuşma
        events = _until(ws, "cancel")
        stopped_at = llm.generated

        assert "reply" not in _kinds(events)
        assert llm.closed
        total = len(range(0, 400, 4))
        assert stopped_at < total
        # Sonraki ses gelmeden önce üretim yeniden başlamamalı.
        ws.send_bytes(_pcm(0.0, silence_s=0.3))
        assert llm.generated == stopped_at
