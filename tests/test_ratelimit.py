"""Aşama 7 kabul: oran sınırlama (bağlantı, mesaj, numara başına başarısız kimlik denemesi)."""

import asyncio
import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from mock_crm.app import create_app as create_crm
from mock_crm.db import CRMRepository
from tests.fakes import FakeSTT, FakeTTS
from voice_agent.audio.vad import EnergyVAD
from voice_agent.dialogue.agent import HANDOFF_REPLY, DialogueAgent
from voice_agent.dialogue.models import Phase
from voice_agent.dialogue.rule_based import RuleBasedLLM
from voice_agent.gateway.app import TOO_MANY_CONNECTIONS, create_app
from voice_agent.gateway.engine import Engine
from voice_agent.gateway.sessions import MemorySessionStore
from voice_agent.gateway.voice import POLICY_VIOLATION, RATE_LIMITED
from voice_agent.security.ratelimit import Limits, MemoryRateLimiter, TokenBucket
from voice_agent.tools.crm_client import CRMClient

from .conftest import DEMO_BIRTH, DEMO_PHONE


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def test_fixed_window_limiter() -> None:
    clock = Clock()
    limiter = MemoryRateLimiter(clock)
    results = [asyncio.run(limiter.hit("a", 3, 60)) for _ in range(4)]
    assert results == [True, True, True, False]
    assert asyncio.run(limiter.hit("b", 3, 60))  # anahtarlar ayrı
    clock.t += 60
    assert asyncio.run(limiter.hit("a", 3, 60))


def test_token_bucket_refills_at_rate() -> None:
    clock = Clock()
    bucket = TokenBucket(rate=2.0, burst=4.0, clock=clock)
    assert all(bucket.take() for _ in range(4))
    assert not bucket.take()
    clock.t += 1.0
    assert bucket.take() and bucket.take() and not bucket.take()


def test_audio_bucket_allows_realtime_stream() -> None:
    """Tarayıcı 20 ms'lik çerçeveler gönderir: 60 sn gerçek zamanlı konuşma sınıra takılmaz."""
    clock = Clock()
    bucket = Limits().audio_bucket(clock)
    for _ in range(3000):
        clock.t += 0.02
        assert bucket.take(640)
    flood = Limits().audio_bucket(clock)
    assert not all(flood.take(64_000) for _ in range(20))  # 40 sn ses bir anda


def _gateway(crm_http: TestClient, limits: Limits) -> TestClient:
    engine = Engine(
        stt=FakeSTT([]),
        tts=FakeTTS(seconds_per_word=0.001),
        vad_factory=EnergyVAD,
        crm_http=crm_http,
    )
    app = create_app(
        engine_factory=lambda: engine,
        store=MemorySessionStore(),
        load_in_background=False,
        client_dir=None,
        limits=limits,
        limiter=MemoryRateLimiter(),
    )
    return TestClient(app)


def _greeted(ws: object) -> None:
    while True:
        message = ws.receive()  # type: ignore[attr-defined]
        if message.get("text") and json.loads(message["text"])["type"] == "audio":
            ws.receive_bytes()  # type: ignore[attr-defined]
            return


def _closed_with_error(ws: object, text: str) -> None:
    messages = []
    with pytest.raises(WebSocketDisconnect) as closed:
        while True:
            message = ws.receive()  # type: ignore[attr-defined]
            if message["type"] == "websocket.close":
                raise WebSocketDisconnect(message.get("code", 1000))
            if message.get("text"):
                messages.append(json.loads(message["text"]))
    assert closed.value.code == POLICY_VIOLATION
    assert {"type": "error", "message": text} in messages


def test_connections_per_ip_are_limited(crm_http: TestClient) -> None:
    with _gateway(crm_http, Limits(connections_per_ip=2)) as client:
        for _ in range(2):
            with client.websocket_connect("/ws/voice") as ws:
                assert ws.receive_json()["type"] == "session"
        with client.websocket_connect("/ws/voice") as ws:
            _closed_with_error(ws, TOO_MANY_CONNECTIONS)
        assert 'voice_rate_limited_total{kind="connection"} 1.0' in client.get("/metrics").text


def test_text_flood_closes_connection(crm_http: TestClient) -> None:
    client = _gateway(crm_http, Limits(text_burst=2))
    with client, client.websocket_connect("/ws/voice") as ws:
        _greeted(ws)
        for _ in range(3):
            ws.send_text(json.dumps({"type": "text", "text": "merhaba"}))
        _closed_with_error(ws, RATE_LIMITED)


def test_oversized_or_fast_audio_closes_connection(crm_http: TestClient) -> None:
    with _gateway(crm_http, Limits()) as client:
        with client.websocket_connect("/ws/voice") as ws:
            _greeted(ws)
            ws.send_bytes(b"\x00" * 70_000)  # tek çerçevede 2 sn'den fazla ses
            _closed_with_error(ws, RATE_LIMITED)
        with client.websocket_connect("/ws/voice") as ws:
            _greeted(ws)
            for _ in range(10):  # 20 sn ses bir anda (sınır: 5 sn birikim, 2 kat hız)
                ws.send_bytes(b"\x00" * 64_000)
            _closed_with_error(ws, RATE_LIMITED)
        assert 'voice_rate_limited_total{kind="audio"} 2.0' in client.get("/metrics").text


class DateClock:
    def __init__(self) -> None:
        self.now = datetime(2026, 11, 29, 12, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture
def locking_crm(crm_repo: CRMRepository) -> tuple[TestClient, DateClock]:
    clock = DateClock()
    return TestClient(create_crm(crm_repo, clock=clock)), clock


def test_crm_locks_phone_after_failed_attempts(locking_crm: tuple[TestClient, DateClock]) -> None:
    http, clock = locking_crm
    wrong = {"phone": DEMO_PHONE, "birth_date": "1990-01-01"}
    right = {"phone": DEMO_PHONE, "birth_date": "1990-05-14"}
    for _ in range(5):
        assert not http.post("/identity/verify", json=wrong).json()["verified"]
    locked = http.post("/identity/verify", json=right)
    assert locked.status_code == 429  # doğru tarih de reddedilir: deneme yanılma durur
    clock.now += timedelta(minutes=16)
    assert http.post("/identity/verify", json=right).json()["verified"]

    # Kayıtlı olmayan numara da aynı şekilde kilitlenir (numaranın varlığı sızmaz).
    unknown = {"phone": "05550000000", "birth_date": "1990-01-01"}
    codes = [http.post("/identity/verify", json=unknown).status_code for _ in range(6)]
    assert codes == [200] * 5 + [429]


def test_locked_phone_is_handed_off_across_sessions(
    locking_crm: tuple[TestClient, DateClock],
) -> None:
    """Her görüşmede 3 hak var; yeniden arayarak doğum tarihi denemek numara sınırına takılır."""
    http, _ = locking_crm
    crm = CRMClient(http)
    make: Callable[[], DialogueAgent] = lambda: DialogueAgent(RuleBasedLLM(), crm)  # noqa: E731
    first = make()
    first.greet()
    for day in (1, 2, 3):
        first.handle(f"0532 123 45 67, 0{day}.01.1990")
    assert first.state.phase == Phase.HANDOFF

    second = make()
    second.greet()
    second.handle("0532 123 45 67, 04.01.1990")
    assert second.handle("0532 123 45 67, 05.01.1990") != HANDOFF_REPLY  # 5. hata
    assert second.handle(f"0532 123 45 67, {DEMO_BIRTH}") == HANDOFF_REPLY  # kilitli
    assert not second.state.authenticated and second.state.phase == Phase.HANDOFF
