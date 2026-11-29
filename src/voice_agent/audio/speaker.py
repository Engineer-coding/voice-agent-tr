"""Konuşmacı doğrulama: ses izi (gömme) çıkarma ve karşılaştırma.

Model: WeSpeaker ResNet34 (VoxCeleb ile eğitilmiş, ONNX, ~26 MB), CPU'da onnxruntime ile çalışır.
Girdi: 80 boyutlu Kaldi fbank. torchaudio bağımlılığı olmasın diye özellik çıkarımı numpy ile
yazıldı (`kaldi_fbank`); WeSpeaker eğitimindeki ayarlarla aynıdır.

Ses izi müşterinin sesi değil, 256 boyutlu bir vektördür; ham ses saklanmaz (ADR 0007).
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from voice_agent.audio.vad import SAMPLE_RATE

FloatArray = npt.NDArray[np.float32]

SPEAKER_MODEL_REPO = "Wespeaker/wespeaker-voxceleb-resnet34-LM"
SPEAKER_MODEL_FILE = "voxceleb_resnet34_LM.onnx"

# Kaldi fbank ayarları (WeSpeaker: 25 ms pencere, 10 ms kaydırma, hamming, dither yok).
N_MELS = 80
FRAME_LEN = 400
FRAME_SHIFT = 160
N_FFT = 512
PREEMPHASIS = 0.97
LOW_FREQ = 20.0
_EPS = float(np.finfo(np.float32).eps)

MIN_SPEECH_S = 1.0  # bundan kısa seste ses izi güvenilmez; doğrulama denenmez

# Kabul eşiği (kosinüs). Sahte CRM `VOICE_THRESHOLD` ile aynı değeri kullanır; gerekçe ve ölçüm
# ADR 0007 ve docs/benchmarks.md'de.
VOICE_THRESHOLD = 0.5


def _mel(freq: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return 1127.0 * np.log(1.0 + freq / 700.0)


@lru_cache(maxsize=1)
def _mel_banks() -> npt.NDArray[np.float64]:
    """Kaldi üçgen süzgeçleri (mel ölçeğinde üçgen), [N_FFT/2 + 1, N_MELS]."""
    high_freq = SAMPLE_RATE / 2
    mel_low, mel_high = _mel(np.array(LOW_FREQ)), _mel(np.array(high_freq))
    delta = (mel_high - mel_low) / (N_MELS + 1)
    bins = np.arange(N_FFT // 2) * SAMPLE_RATE / N_FFT
    mel = _mel(bins)[None, :]
    m = np.arange(N_MELS)[:, None]
    left, center, right = mel_low + m * delta, mel_low + (m + 1) * delta, mel_low + (m + 2) * delta
    up = (mel - left) / (center - left)
    down = (right - mel) / (right - center)
    banks = np.maximum(0.0, np.minimum(up, down))  # [N_MELS, N_FFT/2]
    banks = np.pad(banks, ((0, 0), (0, 1)))  # Nyquist kutusu sıfır ağırlık
    return banks.T


def kaldi_fbank(samples: FloatArray) -> FloatArray:
    """16 kHz [-1, 1] ses → [kare, 80] log mel enerjisi, zaman boyunca ortalaması çıkarılmış."""
    wave = samples.astype(np.float64) * 32768.0
    if wave.size < FRAME_LEN:
        return np.zeros((0, N_MELS), dtype=np.float32)
    n_frames = 1 + (wave.size - FRAME_LEN) // FRAME_SHIFT
    idx = np.arange(FRAME_LEN)[None, :] + FRAME_SHIFT * np.arange(n_frames)[:, None]
    frames = wave[idx]
    frames = frames - frames.mean(axis=1, keepdims=True)
    previous = np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
    frames = frames - PREEMPHASIS * previous
    frames = frames * np.hamming(FRAME_LEN)[None, :]
    power = np.abs(np.fft.rfft(frames, n=N_FFT, axis=1)) ** 2
    feats = np.log(np.maximum(power @ _mel_banks(), _EPS))
    feats = feats - feats.mean(axis=0, keepdims=True)
    return feats.astype(np.float32)


def cosine(a: FloatArray, b: FloatArray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


class SpeakerEmbedder(Protocol):
    name: str

    def embed(self, samples: FloatArray) -> FloatArray: ...


class OnnxSpeakerEmbedder:
    def __init__(self, model_path: Path, threads: int = 2) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self._session: Any = ort.InferenceSession(
            str(model_path), options, providers=["CPUExecutionProvider"]
        )
        self._input = self._session.get_inputs()[0].name
        self.name = f"wespeaker-{model_path.stem}"

    def embed(self, samples: FloatArray) -> FloatArray:
        feats = kaldi_fbank(samples)
        if feats.shape[0] == 0:
            raise ValueError("Ses izi için ses çok kısa")
        out = self._session.run(None, {self._input: feats[None, :, :]})[0]
        emb = np.asarray(out, dtype=np.float32).reshape(-1)
        return (emb / (np.linalg.norm(emb) + 1e-12)).astype(np.float32)


def download_speaker_model(cache_dir: Path | None = None) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(SPEAKER_MODEL_REPO, SPEAKER_MODEL_FILE, cache_dir=cache_dir))


@dataclass(frozen=True)
class VoiceMatch:
    score: float  # kosinüs benzerliği
    threshold: float

    @property
    def accepted(self) -> bool:
        return self.score >= self.threshold
