"""Aşama 6 kabul: ses iziyle kimlik doğrulama, rızalı kayıt, doğum tarihine düşme."""

import json
from collections.abc import Callable

import numpy as np
import pytest
from fastapi.testclient import TestClient

from mock_crm.db import CRMRepository
from voice_agent.dialogue.agent import (
    STEP_UP_MISMATCH,
    STEP_UP_QUESTION,
    STEP_UP_REPEAT,
    VOICE_CONSENT_QUESTION,
    VOICE_DECLINED_REPLY,
    VOICE_ENROLLED_REPLY,
    DialogueAgent,
    VoiceSample,
    average_voiceprint,
)
from voice_agent.dialogue.models import Phase, ToolCall
from voice_agent.tools.schemas import ToolName

from .conftest import DEMO_BIRTH, DEMO_ID, DEMO_PHONE

MODEL = "test-model"
DIM = 256


def _voice(seed: int, speech_s: float = 4.0, noise: float = 0.0) -> VoiceSample:
    """`seed` aynıysa aynı konuşmacı; `noise` aynı kişinin sesindeki değişkenlik."""
    base = np.random.default_rng(seed).normal(size=DIM)
    jitter = np.random.default_rng(seed * 1000 + int(noise * 100) + 7).normal(size=DIM) * noise
    emb = base + jitter
    emb /= np.linalg.norm(emb)
    return VoiceSample(embedding=emb.tolist(), model=MODEL, speech_s=speech_s)


AYSE = 1
IMPOSTOR = 2


def _enroll(crm_repo: CRMRepository, speaker: int = AYSE) -> None:
    crm_repo.set_voiceprint(DEMO_ID, _voice(speaker).embedding, MODEL)


def test_enrolled_customer_is_verified_by_voice_with_phone_only(
    make_agent: Callable[..., DialogueAgent], crm_repo: CRMRepository
) -> None:
    _enroll(crm_repo)
    agent = make_agent()
    reply = agent.handle("Telefon numaram 0532 123 45 67", voice=_voice(AYSE, noise=0.3))
    assert "sesinizden tanıdım" in reply
    assert agent.state.authenticated and agent.state.auth_method == "voice"
    assert agent.state.customer_id == DEMO_ID
    assert agent.state.phase == Phase.INTENT
    (entry,) = agent.state.tool_log
    assert entry.name == ToolName.VERIFY_VOICE and entry.initiator == "system"
    assert entry.arguments["embedding"] == f"<ses izi, {DIM} boyut>"  # biyometrik veri loglanmaz


def test_other_voice_falls_back_to_birth_date(
    make_agent: Callable[..., DialogueAgent], crm_repo: CRMRepository
) -> None:
    _enroll(crm_repo)
    agent = make_agent()
    reply = agent.handle("Numaram 0532 123 45 67", voice=_voice(IMPOSTOR))
    assert reply == "Teşekkürler. Doğum tarihinizi de söyler misiniz?"
    assert not agent.state.authenticated
    assert agent.state.auth_failures == 0  # ses denemesi kimlik hakkından düşmez

    # İkinci ses denemesi yapılmaz (deneme yanılma yok); doğum tarihiyle doğrulanır.
    reply = agent.handle(f"Doğum tarihim {DEMO_BIRTH}", voice=_voice(IMPOSTOR))
    assert "kimliğiniz doğrulandı" in reply
    assert agent.state.auth_method == "birth_date"
    names = [e.name for e in agent.state.tool_log]
    assert names == [ToolName.VERIFY_VOICE, ToolName.VERIFY_IDENTITY]


def test_no_voiceprint_and_mismatch_look_the_same(
    make_agent: Callable[..., DialogueAgent], crm_repo: CRMRepository
) -> None:
    """Kayıtsız müşteriyle eşleşmeyen ses aynı yanıtı alır: ses izi varlığı sızmaz."""
    unenrolled = make_agent()
    first = unenrolled.handle("Numaram 0532 123 45 67", voice=_voice(AYSE))
    _enroll(crm_repo)
    mismatch = make_agent()
    second = mismatch.handle("Numaram 0532 123 45 67", voice=_voice(IMPOSTOR))
    assert first == second
    assert unenrolled.state.messages[-2].content == mismatch.state.messages[-2].content


def test_typed_or_short_turn_never_uses_voice(
    make_agent: Callable[..., DialogueAgent], crm_repo: CRMRepository
) -> None:
    _enroll(crm_repo)
    typed = make_agent()
    typed.handle("05321234567")
    short = make_agent()
    short.handle("05321234567", voice=_voice(AYSE, speech_s=1.0))
    for agent in (typed, short):
        assert agent.state.tool_log == []
        assert not agent.state.authenticated


def test_consent_enrolls_averaged_voiceprint(
    make_agent: Callable[..., DialogueAgent], crm_repo: CRMRepository
) -> None:
    agent = make_agent()
    reply = agent.handle(f"Numaram 0532 123 45 67, doğum tarihim {DEMO_BIRTH}", voice=_voice(AYSE))
    assert reply == f"Teşekkürler Ayşe Yılmaz, kimliğiniz doğrulandı. {VOICE_CONSENT_QUESTION}"
    assert agent.state.voice_consent_pending

    assert agent.handle("Evet, kabul ediyorum", voice=_voice(AYSE)) == VOICE_ENROLLED_REPLY
    stored = crm_repo.get_voiceprint(DEMO_ID)
    assert stored is not None and stored[1] == MODEL
    assert np.dot(stored[0], _voice(AYSE).embedding) == pytest.approx(1.0)
    assert crm_repo.voiceprint_status(DEMO_ID).consented_at is not None
    enroll = agent.state.tool_log[-1]
    assert enroll.name == ToolName.ENROLL_VOICE and enroll.allowed
    assert not agent.state.voice_consent  # rıza tek kullanımlık

    # Sonraki aramada numara yeterli.
    caller = make_agent()
    assert "sesinizden tanıdım" in caller.handle("0532 123 45 67", voice=_voice(AYSE, noise=0.3))


def test_declined_or_ignored_consent_stores_nothing(
    make_agent: Callable[..., DialogueAgent], crm_repo: CRMRepository
) -> None:
    identity = f"Numaram 0532 123 45 67, doğum tarihim {DEMO_BIRTH}"
    declined = make_agent()
    declined.handle(identity, voice=_voice(AYSE))
    assert declined.handle("Hayır, istemiyorum") == VOICE_DECLINED_REPLY

    ignored = make_agent()
    ignored.handle(identity, voice=_voice(AYSE))
    reply = ignored.handle("Faturamı öğrenmek istiyorum")
    assert "faturanız" in reply  # rıza sorusu yanıtlanmadı: istek normal işlendi
    assert not ignored.state.voice_consent_pending

    assert crm_repo.get_voiceprint(DEMO_ID) is None
    for agent in (declined, ignored):
        assert ToolName.ENROLL_VOICE not in [e.name for e in agent.state.tool_log]


def test_consent_not_offered_without_voice_or_when_enrolled(
    make_agent: Callable[..., DialogueAgent], crm_repo: CRMRepository
) -> None:
    identity = f"Numaram 0532 123 45 67, doğum tarihim {DEMO_BIRTH}"
    typed = make_agent()
    assert VOICE_CONSENT_QUESTION not in typed.handle(identity)
    _enroll(crm_repo)
    enrolled = make_agent()
    assert VOICE_CONSENT_QUESTION not in enrolled.handle(identity, voice=_voice(AYSE))


def test_llm_cannot_call_voice_tools(
    make_agent: Callable[..., DialogueAgent], crm_repo: CRMRepository
) -> None:
    """Ses araçları yalnızca sistem içindir; rıza olmadan kayıt sistemden de yapılamaz."""
    _enroll(crm_repo)
    agent = make_agent()
    voice = _voice(AYSE)
    agent.executor.execute(
        agent.state,
        ToolCall(
            name=ToolName.VERIFY_VOICE,
            arguments={"phone": DEMO_PHONE, "embedding": voice.embedding, "model": MODEL},
        ),
        initiator="llm",
    )
    assert not agent.state.authenticated
    agent.handle(f"0532 123 45 67, {DEMO_BIRTH}")
    message = agent.executor.execute(
        agent.state,
        ToolCall(
            name=ToolName.ENROLL_VOICE,
            arguments={"embedding": _voice(IMPOSTOR).embedding, "model": MODEL},
        ),
        initiator="system",
    )
    assert message.is_error and "rıza" in json.loads(message.content)["detail"]
    stored = crm_repo.get_voiceprint(DEMO_ID)
    assert stored is not None and np.dot(stored[0], voice.embedding) == pytest.approx(1.0)


def _voice_agent_at_confirmation(
    make_agent: Callable[..., DialogueAgent], crm_repo: CRMRepository
) -> DialogueAgent:
    _enroll(crm_repo)
    agent = make_agent()
    agent.handle("Telefon numaram 0532 123 45 67", voice=_voice(AYSE, noise=0.3))
    assert agent.state.auth_method == "voice"
    agent.handle("Paketimi değiştirmek istiyorum")
    assert "Onaylıyor musunuz" in agent.handle("40 GB olan")
    return agent


def test_voice_authenticated_package_change_requires_birth_date(
    make_agent: Callable[..., DialogueAgent], crm_repo: CRMRepository
) -> None:
    """Ses kayıttan çalınabilir (ADR 0007): geri alınamayan işlemden önce doğum tarihi istenir."""
    agent = _voice_agent_at_confirmation(make_agent, crm_repo)
    assert agent.handle("Evet, onaylıyorum") == STEP_UP_QUESTION
    assert agent.handle("Neden soruyorsunuz?") == STEP_UP_REPEAT
    assert agent.handle("01.01.1990") == STEP_UP_MISMATCH
    assert agent.state.auth_failures == 1
    customer = crm_repo.get_customer(DEMO_ID)
    assert customer is not None and customer.package_id == "P10"  # henüz değişmedi

    assert "Paketiniz değiştirildi" in agent.handle(f"Doğum tarihim {DEMO_BIRTH}")
    customer = crm_repo.get_customer(DEMO_ID)
    assert customer is not None and customer.package_id == "P40"
    step_up, change = agent.state.tool_log[-2:]
    assert step_up.name == ToolName.VERIFY_IDENTITY and step_up.initiator == "system"
    assert change.name == ToolName.CHANGE_PACKAGE and change.allowed


def test_step_up_can_be_declined(
    make_agent: Callable[..., DialogueAgent], crm_repo: CRMRepository
) -> None:
    agent = _voice_agent_at_confirmation(make_agent, crm_repo)
    agent.handle("Evet")
    agent.handle("Hayır, vazgeçtim")
    assert agent.state.phase == Phase.PACKAGE_CHANGE and agent.state.pending_package_id is None
    assert not agent.state.step_up_pending
    customer = crm_repo.get_customer(DEMO_ID)
    assert customer is not None and customer.package_id == "P10"


def test_voice_auth_cannot_change_package_without_step_up(
    make_agent: Callable[..., DialogueAgent], crm_repo: CRMRepository
) -> None:
    """Akış atlansa bile izin kontrolü değişikliği ve başka numarayla ek doğrulamayı reddeder."""
    agent = _voice_agent_at_confirmation(make_agent, crm_repo)
    agent.state.package_change_confirmed = True
    change = ToolCall(name=ToolName.CHANGE_PACKAGE, arguments={"package_id": "P40"})
    message = agent.executor.execute(agent.state, change, initiator="system")
    assert message.is_error and "doğum tarihi" in json.loads(message.content)["detail"]

    agent.state.step_up_pending = True
    other = ToolCall(
        name=ToolName.VERIFY_IDENTITY,
        arguments={"phone": "05339876543", "birth_date": "1985-11-02"},  # başka müşteri
    )
    for initiator in ("llm", "system"):
        result = agent.executor.execute(agent.state, other, initiator=initiator)  # type: ignore[arg-type]
        assert result.is_error
    assert not agent.state.step_up_verified


def test_crm_voice_api_hides_voiceprint_and_checks_model(crm_http: TestClient) -> None:
    voice = _voice(AYSE)
    body = {"embedding": voice.embedding, "model": MODEL}
    status = crm_http.put(f"/customers/{DEMO_ID}/voiceprint", json=body).json()
    assert status["enrolled"] and "embedding" not in status

    verify = {"phone": DEMO_PHONE, **body}
    assert crm_http.post("/identity/verify-voice", json=verify).json()["verified"]
    other_model = {**verify, "model": "baska-model"}
    assert not crm_http.post("/identity/verify-voice", json=other_model).json()["verified"]
    assert crm_http.post("/identity/verify-voice", json={**verify, "extra": 1}).status_code == 422

    assert crm_http.delete(f"/customers/{DEMO_ID}/voiceprint").status_code == 204
    assert not crm_http.get(f"/customers/{DEMO_ID}/voiceprint").json()["enrolled"]
    assert not crm_http.post("/identity/verify-voice", json=verify).json()["verified"]


def test_average_voiceprint_weights_by_speech() -> None:
    a = VoiceSample([1.0, 0.0], MODEL, 3.0)
    b = VoiceSample([0.0, 1.0], MODEL, 1.0)
    avg = average_voiceprint([a, b])
    assert avg is not None and avg.speech_s == 4.0
    assert avg.embedding[0] == pytest.approx(3 / np.sqrt(10))
    assert average_voiceprint([]) is None


class FakeSpeaker:
    """Sesin içeriğine bakmadan sırayla verilen ses izlerini döndürür."""

    name = MODEL

    def __init__(self, voices: list[VoiceSample]) -> None:
        self.voices = list(voices)
        self.calls = 0

    def embed(self, samples: np.ndarray) -> np.ndarray:
        self.calls += 1
        return np.asarray(self.voices.pop(0).embedding, dtype=np.float32)


def test_voice_gateway_verifies_caller_by_voice(
    crm_http: TestClient, crm_repo: CRMRepository
) -> None:
    from tests.fakes import FAST_AUDIO_LIMITS, FakeSTT, FakeTTS
    from tests.test_voice_gateway import _until, _utterance_pcm
    from voice_agent.audio.vad import EnergyVAD
    from voice_agent.gateway.app import create_app
    from voice_agent.gateway.engine import Engine
    from voice_agent.gateway.sessions import MemorySessionStore

    _enroll(crm_repo)
    speaker = FakeSpeaker([_voice(AYSE, noise=0.3)])
    engine = Engine(
        stt=FakeSTT(["Telefon numaram 0532 123 45 67", "Faturamı öğrenmek istiyorum"]),
        tts=FakeTTS(seconds_per_word=0.001),
        vad_factory=EnergyVAD,
        crm_http=crm_http,
        speaker=speaker,
    )
    app = create_app(
        engine_factory=lambda: engine,
        store=MemorySessionStore(),
        load_in_background=False,
        client_dir=None,
        limits=FAST_AUDIO_LIMITS,
    )
    with TestClient(app) as client, client.websocket_connect("/ws/voice") as ws:
        _until(ws, "audio")
        ws.receive_bytes()
        ws.send_bytes(_utterance_pcm(speech_s=2.0))
        first = _until(ws, "turn_end")
        ws.send_bytes(_utterance_pcm(speech_s=2.0))
        second = _until(ws, "turn_end")

    assert "sesinizden tanıdım" in next(e for e in first if e["type"] == "reply")["text"]
    assert "faturanız" in next(e for e in second if e["type"] == "reply")["text"]
    assert speaker.calls == 1  # kimlik doğrulandıktan sonra ses izi çıkarılmaz
