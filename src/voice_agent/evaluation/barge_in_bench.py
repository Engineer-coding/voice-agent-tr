"""Araya girme ölçümü: asistan konuşurken müşteri sesi, gürültü veya yankı gönderilir.

Her denemede istemci tam çift yönlü davranır: bağlantı boyunca gerçek zaman hızında mikrofon
sesi gönderir (sessizlik + enjekte edilen ses). Karşılama çalınmaya başladıktan 1,5 sn sonra
ses enjekte edilir ve sunucunun `pause` / `cancel` / `resume` olayları zamanlanır.

Ölçütler:
- tepki: sesin başlangıcı (ilk konuşma örneğinin gönderildiği an) → `pause` alındı
- iptal: sesin başlangıcı → `cancel` alındı
- yanlış araya girme: gürültü, kısa geri bildirim veya yankıda `cancel`
"""

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from voice_agent.audio.io import AudioClip, float_to_pcm16, resample
from voice_agent.audio.tts import TTS
from voice_agent.audio.vad import SAMPLE_RATE, WINDOW

INJECT_AFTER_S = 1.5
OBSERVE_S = 6.0
INTERRUPTION = "Bir dakika, faturamı değil paketimi soracaktım."
BACKCHANNEL = "Evet."


@dataclass
class Trial:
    kind: str
    pause_s: float | None = None  # başlangıç → pause (yankı denemelerinde başlangıç yok)
    cancel_s: float | None = None
    resumed: bool = False
    events: list[str] = field(default_factory=list)

    @property
    def outcome(self) -> str:
        if self.cancelled:
            return "cancel"
        if self.resumed:
            return "pause→resume"
        if self.paused:
            return "pause"
        return "yok"

    @property
    def paused(self) -> bool:
        return "pause" in self.events

    @property
    def cancelled(self) -> bool:
        return "cancel" in self.events


def _onset(samples: np.ndarray, threshold: float = 0.02) -> int:
    idx = np.flatnonzero(np.abs(samples) > threshold)
    return int(idx[0]) if idx.size else 0


def noise_clips(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Konuşma olmayan sesler (16 kHz)."""

    def burst(seconds: float, amp: float) -> np.ndarray:
        n = int(seconds * SAMPLE_RATE)
        envelope = np.exp(-np.linspace(0, 6, n))
        envelope[: n // 20] = np.linspace(0, 1, n // 20)
        return (rng.normal(0, amp, n) * envelope).astype(np.float32)

    gap = np.zeros(int(0.3 * SAMPLE_RATE), dtype=np.float32)
    cough = np.concatenate([burst(0.3, 0.3), gap, burst(0.3, 0.25)])
    clicks = np.zeros(int(1.0 * SAMPLE_RATE), dtype=np.float32)
    for start in (0.1, 0.35, 0.6, 0.85):
        i = int(start * SAMPLE_RATE)
        clicks[i : i + 200] = rng.normal(0, 0.5, 200)
    hum = np.cumsum(rng.normal(0, 1, int(2.0 * SAMPLE_RATE)))  # kahverengi gürültü
    hum = (hum - hum.mean()) / (np.abs(hum).max() + 1e-9) * 0.05
    return {"öksürük": cough, "tık": clicks, "arka plan uğultusu": hum.astype(np.float32)}


async def _trial(url: str, kind: str, inject: np.ndarray | None, echo_gain: float | None) -> Trial:
    from websockets.asyncio.client import connect

    trial = Trial(kind=kind)
    onset_at: float | None = None
    first_audio_at: float | None = None
    echo = np.zeros(0, dtype=np.float32)
    echo_pos = 0  # çalınan asistan sesinin konumu; duraklatmada ilerlemez
    paused = False
    rate = 22_050
    stop = asyncio.Event()

    async with connect(url, max_size=2**24) as ws:

        async def reader() -> None:
            nonlocal first_audio_at, echo, echo_pos, paused, rate
            while not stop.is_set():
                try:
                    raw = await asyncio.wait_for(ws.recv(), 0.5)
                except TimeoutError:
                    continue
                now = time.perf_counter()
                if isinstance(raw, bytes):
                    first_audio_at = first_audio_at or now
                    if echo_gain is not None:
                        pcm = (np.frombuffer(raw, dtype="<i2") / 32768).astype(np.float32)
                        clip = resample(AudioClip(pcm, rate), SAMPLE_RATE).samples
                        echo = np.concatenate([echo, clip * echo_gain]).astype(np.float32)
                    continue
                payload: dict[str, Any] = json.loads(raw)
                kind_ = payload["type"]
                if kind_ == "audio":
                    rate = int(payload["sample_rate"])
                elif kind_ in ("pause", "cancel", "resume"):
                    trial.events.append(kind_)
                    since = now - onset_at if onset_at is not None else None
                    if kind_ == "pause" and trial.pause_s is None:
                        trial.pause_s = since
                    elif kind_ == "cancel" and trial.cancel_s is None:
                        trial.cancel_s = since
                    elif kind_ == "resume":
                        trial.resumed = True
                    paused = kind_ == "pause"
                    if kind_ == "cancel":
                        echo = np.zeros(0, dtype=np.float32)  # istemci kuyruğu attı
                        echo_pos = 0

        task = asyncio.create_task(reader())
        start = time.perf_counter()
        sent = 0
        injected: np.ndarray | None = None
        inject_pos = 0
        onset_idx = _onset(inject) if inject is not None else 0
        deadline: float | None = None
        while True:
            now = time.perf_counter()
            if first_audio_at is not None and deadline is None:
                deadline = first_audio_at + INJECT_AFTER_S + OBSERVE_S
            if deadline is not None and now > deadline:
                break
            if now - start > 60:
                break
            window = np.zeros(WINDOW, dtype=np.float32)
            if (
                inject is not None
                and injected is None
                and first_audio_at is not None
                and now >= first_audio_at + INJECT_AFTER_S
            ):
                injected = inject
            if injected is not None and inject_pos < injected.size:
                part = injected[inject_pos : inject_pos + WINDOW]
                window[: part.size] += part
                if onset_at is None and inject_pos <= onset_idx < inject_pos + WINDOW:
                    onset_at = time.perf_counter()
                inject_pos += WINDOW
            if echo_gain is not None and not paused:
                # Çalınan asistan sesi mikrofona sızar; istemci duraklatınca yankı da durur.
                part = echo[echo_pos : echo_pos + WINDOW]
                window[: part.size] += part
                echo_pos += part.size
            await ws.send(float_to_pcm16(window))
            sent += 1
            await asyncio.sleep(max(0.0, start + sent * WINDOW / SAMPLE_RATE - time.perf_counter()))
        stop.set()
        await task
    return trial


async def run_trials(url: str, tts: TTS, speech_trials: int, noise_trials: int) -> list[Trial]:
    rng = np.random.default_rng(7)
    speech = resample(tts.synthesize(INTERRUPTION), SAMPLE_RATE).samples
    backchannel = resample(tts.synthesize(BACKCHANNEL), SAMPLE_RATE).samples
    trials: list[Trial] = []
    for _ in range(speech_trials):
        trials.append(await _trial(url, "konuşma (araya girme)", speech, None))
    for _ in range(noise_trials):
        for name, clip in noise_clips(rng).items():
            trials.append(await _trial(url, name, clip, None))
        trials.append(await _trial(url, f'kısa geri bildirim ("{BACKCHANNEL}")', backchannel, None))
        trials.append(await _trial(url, "kalıntı yankı (-30 dB)", None, 10 ** (-30 / 20)))
        trials.append(
            await _trial(url, "konuşma + kalıntı yankı (-30 dB)", speech, 10 ** (-30 / 20))
        )
    trials.append(await _trial(url, "yankı giderme yok (-12 dB)", None, 10 ** (-12 / 20)))
    return trials


def _p(values: list[float], q: float) -> str:
    return f"{np.percentile(values, q):.3f}" if values else "-"


def to_markdown(trials: list[Trial]) -> str:
    kinds = list(dict.fromkeys(t.kind for t in trials))
    lines = [
        "## Araya girme",
        "",
        "Asistanın karşılaması çalınırken (1,5 sn sonra) istemci mikrofonuna ses eklendi. "
        "Süreler saniye, sesin başlangıcından (ilk örnek > 0,02) itibaren istemcide ölçüldü. "
        "Duraklat / İptal / Devam: olayı alan deneme sayısı.",
        "",
        "| Ses | Deneme | Duraklat | İptal | Devam | Tepki p50 | Tepki p95 | İptal p50 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for kind in kinds:
        group = [t for t in trials if t.kind == kind]
        pauses = [t.pause_s for t in group if t.pause_s is not None]
        cancels = [t.cancel_s for t in group if t.cancel_s is not None]
        lines.append(
            f"| {kind} | {len(group)} | {sum(t.paused for t in group)} "
            f"| {sum(t.cancelled for t in group)} "
            f"| {sum(t.resumed for t in group)} | {_p(pauses, 50)} | {_p(pauses, 95)} "
            f"| {_p(cancels, 50)} |"
        )
    return "\n".join(lines) + "\n"
