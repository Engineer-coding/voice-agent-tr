"""Konuşma algılama (VAD) ve konuşma sonu tespiti.

Ses 16 kHz'de 512 örneklik (32 ms) pencerelere bölünür. Her pencere için VAD bir konuşma
olasılığı verir; `Endpointer` bu olasılıklardan konuşmanın başladığı ve bittiği anı çıkarır.
"""

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

SAMPLE_RATE = 16_000
WINDOW = 512  # 32 ms
WINDOW_S = WINDOW / SAMPLE_RATE

FloatArray = npt.NDArray[np.float32]


class VAD(Protocol):
    """Akışlı VAD: pencere pencere çağrılır, iç durumunu korur."""

    def probability(self, window: FloatArray) -> float: ...

    def reset(self) -> None: ...


def silero_model_path() -> Path:
    """Silero VAD ONNX modeli faster-whisper paketiyle birlikte gelir; ayrıca indirilmez."""
    import faster_whisper

    return Path(faster_whisper.__file__).parent / "assets" / "silero_vad_v6.onnx"


class SileroVAD:
    """Silero VAD (ONNX, CPU). Pencere başına ~0,1 ms; durum (h, c) pencereler arasında taşınır."""

    CONTEXT = 64

    def __init__(self, model_path: Path | None = None) -> None:
        import onnxruntime

        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 4
        self._session: Any = onnxruntime.InferenceSession(
            str(model_path or silero_model_path()),
            providers=["CPUExecutionProvider"],
            sess_options=opts,
        )
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros(self.CONTEXT, dtype=np.float32)

    def probability(self, window: FloatArray) -> float:
        frame = np.concatenate([self._context, window]).reshape(1, -1).astype(np.float32)
        out, self._h, self._c = self._session.run(
            None, {"input": frame, "h": self._h, "c": self._c}
        )
        self._context = window[-self.CONTEXT :].astype(np.float32)
        return float(np.asarray(out).reshape(-1)[0])


def rms_dbfs(window: FloatArray) -> float:
    rms = float(np.sqrt(np.mean(np.square(window)))) if window.size else 0.0
    return float(20 * np.log10(rms + 1e-10))


class EnergyVAD:
    """Enerji eşiğine dayalı basit VAD. Testlerde ve model yokken kullanılır."""

    def __init__(self, threshold_db: float = -40.0) -> None:
        self.threshold_db = threshold_db

    def reset(self) -> None:
        return None

    def probability(self, window: FloatArray) -> float:
        return 1.0 if rms_dbfs(window) > self.threshold_db else 0.0


@dataclass(frozen=True)
class EndpointConfig:
    threshold: float = 0.5
    start_s: float = 0.2  # aday konuşma: asistan duraklatılır (araya girme tepkisi)
    min_speech_s: float = 0.25  # bundan kısa sesler (tık, nefes) tur sayılmaz
    confirm_s: float = 0.5  # bundan kısa ses ("hı hı", öksürük) konuşma sırasında yok sayılır
    # Asistan konuşurken bu kadar konuşma, içerik beklenmeden yanıtı iptal eder. Arada kalan
    # konuşmalar (ör. "Evet.") bitince çözülür: kısa geri bildirimse asistan devam eder.
    sustained_s: float = 1.0
    end_silence_s: float = 0.6  # bu kadar sessizlik konuşmayı bitirir
    pre_roll_s: float = 0.3  # konuşma başından önce eklenen ses (ilk hece kesilmesin)
    max_utterance_s: float = 30.0  # Whisper penceresi
    # Asistan konuşurken bu seviyenin altındaki pencereler konuşma sayılmaz: yankı gidericiden
    # sızan asistan sesi (kalıntı yankı) araya girme tetiklemesin. Mikrofona konuşan müşteri
    # tipik olarak -35..-10 dBFS'tir.
    barge_in_gate_dbfs: float = -45.0
    # Kalıntı yankı bazen sabit kapıyı aşar. Asistan konuşurken müşteri konuşmuyorken ölçülen
    # mikrofon seviyesinin (son `echo_window_s`, p90) bu kadar üstü konuşma sayılır.
    # Taban en fazla `echo_max_floor_dbfs`e çıkar: kapı en çok -22 dBFS olur, böylece asistan
    # konuşmaya başlarken konuşan müşteri tabanı kendi seviyesine çekip susturulamaz.
    echo_margin_db: float = 8.0
    echo_window_s: float = 1.5
    echo_max_floor_dbfs: float = -30.0


@dataclass(frozen=True)
class Utterance:
    """Tamamlanmış bir konuşma parçası. Zamanlar akışın başından itibaren ses saniyesidir."""

    samples: FloatArray
    start_s: float  # ön ek dahil başlangıç
    onset_s: float  # ilk konuşma penceresinin başı
    speech_end_s: float  # son konuşma penceresinin sonu
    endpoint_s: float  # konuşma sonu kararının verildiği an
    voiced_s: float  # konuşma içeren pencerelerin toplam süresi

    @property
    def duration_s(self) -> float:
        return self.samples.size / SAMPLE_RATE

    @property
    def endpoint_delay_s(self) -> float:
        """Konuşma bitti → VAD karar verdi (sessizlik bekleme süresi)."""
        return self.endpoint_s - self.speech_end_s


@dataclass(frozen=True)
class SpeechEvent:
    """Konuşma durumu değişikliği.

    - `speech_start`: `start_s` kadar konuşma algılandı (aday; gürültü olabilir)
    - `speech_confirmed`: `confirm_s` kadar konuşma (öksürük ve "hı hı" değil)
    - `speech_sustained`: `sustained_s` kadar konuşma (geri bildirim değil, araya girme)
    - `speech_end`: konuşma bitti, `utterance` dolu
    - `noise_end`: aday konuşma `min_speech_s`e ulaşmadan bitti (öksürük, tık)
    """

    kind: str
    at_s: float  # olayın algılandığı pencerenin sonu
    onset_s: float
    utterance: "Utterance | None" = None

    @property
    def detection_delay_s(self) -> float:
        """Konuşmanın başlangıcı → bu olayın algılanması."""
        return self.at_s - self.onset_s


class Endpointer:
    """Akan sesten konuşma olaylarını ve tamamlanan konuşma parçalarını çıkarır."""

    def __init__(self, vad: VAD, config: EndpointConfig | None = None) -> None:
        self.vad = vad
        self.config = config or EndpointConfig()
        self._buffer = np.zeros(0, dtype=np.float32)
        self._processed = 0  # işlenen pencere sayısı
        pre_roll = round(self.config.pre_roll_s / WINDOW_S)
        self._history: deque[FloatArray] = deque(maxlen=max(pre_roll, 1))
        self._speech: list[FloatArray] = []
        self._in_speech = False
        self._start_s = 0.0
        self._onset_s = 0.0
        self._speech_windows = 0
        self._silence_windows = 0
        self._last_voiced_end_s = 0.0
        self.gate_active = False  # oturum, asistan konuşurken açar
        self._echo_levels: deque[float] = deque(maxlen=self._windows(self.config.echo_window_s))

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    @property
    def barge_in_gate_dbfs(self) -> float:
        """Asistan konuşurken konuşma sayılmak için gereken en düşük pencere seviyesi."""
        gate = self.config.barge_in_gate_dbfs
        if self._echo_levels:
            floor = float(np.percentile(np.fromiter(self._echo_levels, float), 90))
            floor = min(floor, self.config.echo_max_floor_dbfs)
            gate = max(gate, floor + self.config.echo_margin_db)
        return gate

    def feed(self, samples: FloatArray) -> list[SpeechEvent]:
        self._buffer = np.concatenate([self._buffer, samples.astype(np.float32)])
        events: list[SpeechEvent] = []
        while self._buffer.size >= WINDOW:
            window, self._buffer = self._buffer[:WINDOW], self._buffer[WINDOW:]
            events.extend(self._step(window))
        return events

    def _windows(self, seconds: float) -> int:
        return max(1, round(seconds / WINDOW_S))

    def _step(self, window: FloatArray) -> list[SpeechEvent]:
        cfg = self.config
        start_s = self._processed * WINDOW_S
        self._processed += 1
        end_s = self._processed * WINDOW_S
        voiced = self.vad.probability(window) >= cfg.threshold
        if self.gate_active:
            level = rms_dbfs(window)
            if not self._in_speech:
                # Konuşma sırasında taban sabit kalır. Pencere kararından önce eklenir: asistan
                # sesinin ilk penceresi de (taban henüz yokken) yankı sayılır.
                self._echo_levels.append(level)
            if voiced and level < self.barge_in_gate_dbfs:
                voiced = False
        events: list[SpeechEvent] = []

        if not self._in_speech:
            if voiced:
                self._in_speech = True
                self._speech = [*self._history, window]
                self._start_s = start_s - len(self._history) * WINDOW_S
                self._onset_s = start_s
                self._speech_windows = 1
                self._silence_windows = 0
                self._last_voiced_end_s = end_s
                if self._windows(cfg.start_s) == 1:
                    events.append(SpeechEvent("speech_start", end_s, start_s))
            else:
                self._history.append(window)
            return events

        self._speech.append(window)
        if voiced:
            self._speech_windows += 1
            self._silence_windows = 0
            self._last_voiced_end_s = end_s
            if self._speech_windows == self._windows(cfg.start_s):
                events.append(SpeechEvent("speech_start", end_s, self._onset_s))
            if self._speech_windows == self._windows(cfg.confirm_s):
                events.append(SpeechEvent("speech_confirmed", end_s, self._onset_s))
            if self._speech_windows == self._windows(cfg.sustained_s):
                events.append(SpeechEvent("speech_sustained", end_s, self._onset_s))
        else:
            self._silence_windows += 1

        silence_done = self._silence_windows * WINDOW_S >= cfg.end_silence_s
        too_long = len(self._speech) * WINDOW_S >= cfg.max_utterance_s
        if not (silence_done or too_long):
            return events

        speech, self._speech = self._speech, []
        self._in_speech = False
        self._history.clear()
        voiced_s = self._speech_windows * WINDOW_S
        if voiced_s < cfg.min_speech_s:
            if self._speech_windows >= self._windows(cfg.start_s):
                events.append(SpeechEvent("noise_end", end_s, self._onset_s))
            return events
        utterance = Utterance(
            samples=np.concatenate(speech),
            start_s=self._start_s,
            onset_s=self._onset_s,
            speech_end_s=self._last_voiced_end_s,
            endpoint_s=end_s,
            voiced_s=voiced_s,
        )
        events.append(SpeechEvent("speech_end", end_s, self._onset_s, utterance))
        return events
