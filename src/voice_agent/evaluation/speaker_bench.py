"""Konuşmacı doğrulama ölçümü: eşit hata oranı (EER) ve eşik seçimi.

Veri: LibriSpeech test-clean (40 konuşmacı, açık lisans, OpenSLR). Türkçe, konuşmacı etiketli ve
açık erişimli bir set bulunamadı; model dilden büyük ölçüde bağımsız olsa da bu bir sınırlamadır
(ADR 0007).

Her konuşmacının ilk iki kaydından ses izi çıkarılır, kalan kayıtlar test edilir.
Her test kaydı her ses iziyle karşılaştırılır: aynı konuşmacı hedef, farklı konuşmacı sahtekâr
denemesidir. Test sesi iki koşulda ölçülür: kaydın tamamı ve ilk 3 sn (müşterinin telefon
numarasını söylediği kısa cümle kadar). Ses izi de iki koşulda çıkarılır: iki kaydın birleşimi ve
ilk kaydın ilk 5 sn'si (görüşmedeki kimlik cümlesi kadar).

    uv run python -m voice_agent.evaluation.speaker_bench --out eval/reports/speaker
"""

import argparse
import json
import tarfile
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from voice_agent.audio.speaker import (
    VOICE_THRESHOLD,
    FloatArray,
    OnnxSpeakerEmbedder,
    cosine,
    download_speaker_model,
    kaldi_fbank,
)
from voice_agent.audio.vad import SAMPLE_RATE

LIBRISPEECH_URL = "https://www.openslr.org/resources/12/test-clean.tar.gz"


@dataclass(frozen=True)
class OperatingPoint:
    name: str
    threshold: float
    far: float  # yanlış kabul: sahtekârın kabul edilme oranı
    frr: float  # yanlış ret: gerçek müşterinin reddedilme oranı


@dataclass(frozen=True)
class ConditionResult:
    condition: str
    target_trials: int
    impostor_trials: int
    eer: float
    eer_threshold: float
    points: list[OperatingPoint]
    embed_ms_p50: float


def eer(targets: np.ndarray, impostors: np.ndarray) -> tuple[float, float]:
    """(EER, eşik). Eşik üstü kabul edilir."""
    thresholds = np.unique(np.concatenate([targets, impostors]))
    frr = np.searchsorted(np.sort(targets), thresholds, side="left") / targets.size
    far = 1.0 - np.searchsorted(np.sort(impostors), thresholds, side="left") / impostors.size
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2), float(thresholds[i])


def at_far(targets: np.ndarray, impostors: np.ndarray, far: float) -> tuple[float, float]:
    """Yanlış kabulü en fazla `far` olan en düşük eşik ve o eşikteki yanlış ret."""
    ordered = np.sort(impostors)
    k = int(np.ceil((1.0 - far) * ordered.size))
    threshold = float(ordered[min(k, ordered.size - 1)]) + 1e-6
    return threshold, float(np.mean(targets < threshold))


def operating_points(targets: np.ndarray, impostors: np.ndarray) -> list[OperatingPoint]:
    points = []
    for name, far in (("FAR %1", 0.01), ("FAR %0,1", 0.001)):
        threshold, frr = at_far(targets, impostors, far)
        actual = float(np.mean(impostors >= threshold))
        points.append(OperatingPoint(name, threshold, actual, frr))
    points.append(
        OperatingPoint(
            "seçilen eşik",
            VOICE_THRESHOLD,
            float(np.mean(impostors >= VOICE_THRESHOLD)),
            float(np.mean(targets < VOICE_THRESHOLD)),
        )
    )
    return points


def _download(cache: Path) -> Path:
    root = cache / "LibriSpeech" / "test-clean"
    if root.exists():
        return root
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / "test-clean.tar.gz"
    if not archive.exists():
        urllib.request.urlretrieve(LIBRISPEECH_URL, archive)
    with tarfile.open(archive) as tar:
        tar.extractall(cache, filter="data")
    return root


def _load(path: Path) -> FloatArray:
    """FLAC → 16 kHz tek kanal (PyAV; faster-whisper ile birlikte gelir)."""
    import av

    resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
    chunks: list[np.ndarray] = []
    with av.open(str(path)) as container:
        for frame in container.decode(audio=0):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
    return (np.concatenate(chunks).astype(np.float32) / 32768.0).astype(np.float32)


def load_speakers(root: Path, per_speaker: int, min_s: float) -> dict[str, list[FloatArray]]:
    speakers: dict[str, list[FloatArray]] = {}
    for speaker_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        clips: list[FloatArray] = []
        for flac in sorted(speaker_dir.rglob("*.flac")):
            audio = _load(flac)
            if audio.size >= min_s * SAMPLE_RATE:
                clips.append(audio)
            if len(clips) == per_speaker:
                break
        if len(clips) >= 3:
            speakers[speaker_dir.name] = clips
    return speakers


def _enroll(clips: list[FloatArray], enroll_s: float | None) -> FloatArray:
    """`enroll_s` yoksa ilk iki kayıt birleşik (~15-30 sn), varsa ilk kaydın ilk `enroll_s` sn'si
    (görüşmede kimlik cümlesinden alınan ses izi kadar)."""
    if enroll_s is None:
        return np.concatenate(clips[:2])
    return clips[0][: int(enroll_s * SAMPLE_RATE)]


def run(
    embedder: OnnxSpeakerEmbedder,
    speakers: dict[str, list[FloatArray]],
    enroll_s: float | None,
    crop_s: float | None,
) -> ConditionResult:
    prints = {s: embedder.embed(_enroll(clips, enroll_s)) for s, clips in speakers.items()}
    timings: list[float] = []
    targets: list[float] = []
    impostors: list[float] = []
    for speaker, clips in speakers.items():
        for clip in clips[2:]:
            test = clip[: int(crop_s * SAMPLE_RATE)] if crop_s else clip
            started = time.perf_counter()
            emb = embedder.embed(test)
            timings.append((time.perf_counter() - started) * 1000)
            for owner, voiceprint in prints.items():
                (targets if owner == speaker else impostors).append(cosine(emb, voiceprint))
    t, i = np.array(targets), np.array(impostors)
    value, threshold = eer(t, i)
    return ConditionResult(
        condition=(
            f"{f'{enroll_s:g} sn' if enroll_s else '2 kayıt'} / "
            f"{f'{crop_s:g} sn' if crop_s else 'kaydın tamamı'}"
        ),
        target_trials=t.size,
        impostor_trials=i.size,
        eer=value,
        eer_threshold=threshold,
        points=operating_points(t, i),
        embed_ms_p50=float(np.percentile(timings, 50)),
    )


def fbank_parity(samples: FloatArray) -> float | None:
    """torchaudio kuruluysa Kaldi fbank uygulamasıyla en büyük mutlak fark."""
    try:
        import torch
        import torchaudio
    except ImportError:
        return None
    wave = torch.from_numpy(samples[None, :] * 32768.0)
    reference = torchaudio.compliance.kaldi.fbank(
        wave,
        num_mel_bins=80,
        frame_length=25,
        frame_shift=10,
        dither=0.0,
        sample_frequency=SAMPLE_RATE,
        window_type="hamming",
        use_energy=False,
    ).numpy()
    reference = reference - reference.mean(axis=0, keepdims=True)
    return float(np.max(np.abs(reference - kaldi_fbank(samples))))


def to_markdown(results: list[ConditionResult], speakers: int, parity: float | None) -> str:
    lines = [
        "## Konuşmacı doğrulama (LibriSpeech test-clean)",
        "",
        f"{speakers} konuşmacı. Koşul: ses izinin kaynağı / test sesi. Ses izi ya ilk iki kaydın "
        "birleşimi (2 kayıt) ya da ilk kaydın ilk 5 sn'si. Skor: kosinüs benzerliği.",
        "",
        "| Ses izi / test sesi | Hedef | Sahtekâr | EER | EER eşiği | Eşik (FAR %1) | FRR (FAR %1) "
        "| Eşik (FAR %0,1) | FRR (FAR %0,1) "
        f"| FAR ({VOICE_THRESHOLD:g}) | FRR ({VOICE_THRESHOLD:g}) | Gömme p50 (ms) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        p1, p01, chosen = r.points
        lines.append(
            f"| {r.condition} | {r.target_trials} | {r.impostor_trials} | {r.eer:.2%} "
            f"| {r.eer_threshold:.3f} | {p1.threshold:.3f} | {p1.frr:.2%} "
            f"| {p01.threshold:.3f} | {p01.frr:.2%} | {chosen.far:.2%} | {chosen.frr:.2%} "
            f"| {r.embed_ms_p50:.0f} |"
        )
    if parity is not None:
        lines += ["", f"fbank, torchaudio Kaldi uygulamasıyla en büyük fark: {parity:.2e}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path.home() / ".cache" / "librispeech")
    parser.add_argument("--per-speaker", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("eval/reports/speaker"))
    args = parser.parse_args()

    root = _download(args.data)
    speakers = load_speakers(root, args.per_speaker, min_s=4.0)
    embedder = OnnxSpeakerEmbedder(download_speaker_model())
    results = [
        run(embedder, speakers, enroll_s, crop_s)
        for enroll_s in (None, 5.0)
        for crop_s in (None, 3.0)
    ]
    parity = fbank_parity(next(iter(speakers.values()))[0])

    args.out.mkdir(parents=True, exist_ok=True)
    markdown = to_markdown(results, len(speakers), parity)
    (args.out / "speaker.md").write_text(markdown, encoding="utf-8")
    (args.out / "speaker.json").write_text(
        json.dumps([asdict(r) for r in results], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(markdown)


if __name__ == "__main__":
    main()
