"""Ses motorları ve diyalog bileşenleri.

Modeller süreç başına bir kez yüklenir ve oturumlar arasında paylaşılır. Yükleme uzun sürdüğü
için ağ geçidi açılışta arka planda yükler; `/ready` hazır olunca 200 döner.
"""

import asyncio
import logging
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass, field

from voice_agent.audio.speaker import SpeakerEmbedder
from voice_agent.audio.stt import STT
from voice_agent.audio.tts import TTS
from voice_agent.audio.vad import VAD, EndpointConfig
from voice_agent.dialogue.agent import DialogueAgent
from voice_agent.dialogue.llm import LLM
from voice_agent.dialogue.models import ConversationState
from voice_agent.dialogue.rule_based import RuleBasedLLM
from voice_agent.tools.crm_client import CRMClient, HTTPClient

log = logging.getLogger(__name__)


@dataclass
class Engine:
    """Bir oturumun ihtiyaç duyduğu her şey. Testler sahte bileşenlerle kurar."""

    stt: STT
    tts: TTS
    vad_factory: Callable[[], VAD]
    crm_http: HTTPClient
    endpoint: EndpointConfig = field(default_factory=EndpointConfig)
    llm_factory: Callable[[], LLM] = RuleBasedLLM
    speaker: SpeakerEmbedder | None = None  # yoksa sesle kimlik doğrulama kapalı
    # CTranslate2 ve ONNX modelleri aynı anda tek iş yapsın: CPU çekirdekleri paylaşılmasın.
    stt_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    tts_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def new_agent(self, state: ConversationState | None = None) -> DialogueAgent:
        return DialogueAgent(self.llm_factory(), CRMClient(self.crm_http), state=state)


def engine_from_env() -> Engine:
    """Gerçek modellerle motor kurar (Hugging Face'ten indirme gerekebilir)."""
    from voice_agent.audio.stt import FasterWhisperSTT
    from voice_agent.audio.tts import PIPER_DEFAULT_VOICE, PiperTTS, download_piper_voice
    from voice_agent.audio.vad import SileroVAD
    from voice_agent.tools.local import crm_http_from_env

    stt_model = os.environ.get("STT_MODEL", "small")
    voice = os.environ.get("PIPER_VOICE", PIPER_DEFAULT_VOICE)
    log.info("Modeller yükleniyor: STT=%s, TTS=%s", stt_model, voice)
    without_ts = os.environ.get("STT_WITHOUT_TIMESTAMPS", "1") != "0"
    endpoint = EndpointConfig(
        end_silence_s=int(os.environ.get("END_SILENCE_MS", "600")) / 1000,
        barge_in_gate_dbfs=float(os.environ.get("BARGE_IN_GATE_DBFS", "-45")),
    )
    log.info("Konuşma sonu: %s, zaman damgasız STT: %s", endpoint, without_ts)
    stt = FasterWhisperSTT(stt_model, without_timestamps=without_ts)
    tts = PiperTTS(download_piper_voice(voice))
    speaker: SpeakerEmbedder | None = None
    if os.environ.get("SPEAKER_VERIFICATION", "1") != "0":
        from voice_agent.audio.speaker import OnnxSpeakerEmbedder, download_speaker_model

        speaker = OnnxSpeakerEmbedder(download_speaker_model())
        log.info("Ses izi modeli: %s", speaker.name)
    from voice_agent.dialogue.ollama import llm_factory_from_env

    return Engine(
        llm_factory=llm_factory_from_env(),
        stt=stt,
        tts=tts,
        vad_factory=SileroVAD,
        crm_http=crm_http_from_env(),
        endpoint=endpoint,
        speaker=speaker,
    )


class EngineHolder:
    """Motoru arka planda yükler; hazır olana kadar oturumlar beklemez, hata alır."""

    def __init__(self, factory: Callable[[], Engine]) -> None:
        self._factory = factory
        self.engine: Engine | None = None
        self.error: str | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._load, name="engine-loader", daemon=True)
            self._thread.start()

    def _load(self) -> None:
        try:
            self.engine = self._factory()
            log.info("Ses motoru hazır")
        except Exception as exc:  # yükleme hatası /ready'de görünür, süreç ayakta kalır
            log.exception("Ses motoru yüklenemedi")
            self.error = f"{type(exc).__name__}: {exc}"

    def load_now(self) -> Engine:
        """Testler ve ölçüm için eşzamanlı yükleme."""
        if self.engine is None:
            self._load()
        if self.engine is None:
            raise RuntimeError(self.error or "motor yüklenemedi")
        return self.engine
