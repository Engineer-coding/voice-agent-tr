"""Testlerde gerçek modellerin yerine geçen sahte ses bileşenleri."""

import numpy as np

from voice_agent.audio.io import AudioClip
from voice_agent.audio.stt import Transcription
from voice_agent.security.ratelimit import Limits


def tone(seconds: float, rate: int = 22_050) -> AudioClip:
    t = np.arange(int(seconds * rate)) / rate
    return AudioClip((0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), rate)


class FakeTTS:
    """Her kelime için `seconds_per_word` sürelik ton üretir."""

    name = "fake-tts"

    def __init__(self, seconds_per_word: float = 0.05) -> None:
        self.calls: list[str] = []
        self.seconds_per_word = seconds_per_word

    def synthesize(self, text: str) -> AudioClip:
        self.calls.append(text)
        return tone(self.seconds_per_word * len(text.split()))


class FakeSTT:
    """Ses süresine bakmadan sırayla önceden verilen metinleri döndürür."""

    name = "fake-stt"

    def __init__(self, texts: list[str]) -> None:
        self.texts = list(texts)
        self.durations: list[float] = []

    def transcribe(self, clip: AudioClip) -> Transcription:
        self.durations.append(clip.duration_s)
        return Transcription(text=self.texts.pop(0), audio_s=clip.duration_s, processing_s=0.01)


# Testler sesi gerçek zamandan hızlı ve tek parça gönderir; ses sınırları testlerde gevşek.
FAST_AUDIO_LIMITS = Limits(audio_realtime_factor=1_000.0, max_frame_bytes=10_000_000)
