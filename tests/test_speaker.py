"""Ses izi: özellik çıkarımı ve EER hesabı (model gerektirmez)."""

import numpy as np
import pytest

from tests.fakes import tone
from voice_agent.audio.speaker import N_MELS, _mel_banks, cosine, kaldi_fbank
from voice_agent.audio.vad import SAMPLE_RATE
from voice_agent.evaluation.speaker_bench import at_far, eer


def test_fbank_shape_and_mean_normalisation() -> None:
    feats = kaldi_fbank(tone(1.0, SAMPLE_RATE).samples)
    assert feats.shape == (1 + (SAMPLE_RATE - 400) // 160, N_MELS)
    assert np.allclose(feats.mean(axis=0), 0.0, atol=1e-4)
    assert kaldi_fbank(np.zeros(100, dtype=np.float32)).shape == (0, N_MELS)


def test_tone_energy_lands_in_matching_mel_bin() -> None:
    """440 Hz tonun en güçlü olduğu süzgeç, 440 Hz kutusuna en çok ağırlık veren süzgeçtir."""
    banks = _mel_banks()
    assert banks.shape == (257, N_MELS)
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1e-3, SAMPLE_RATE).astype(np.float32)
    feats = kaldi_fbank(np.concatenate([tone(1.0, SAMPLE_RATE).samples, noise]))
    expected = int(np.argmax(banks[round(440 * 512 / SAMPLE_RATE)]))
    assert int(np.argmax(feats[10])) == expected


def test_eer_of_separable_and_overlapping_scores() -> None:
    assert eer(np.array([0.8, 0.9, 0.7]), np.array([0.1, 0.2, 0.3]))[0] == 0.0
    rng = np.random.default_rng(0)
    targets, impostors = rng.normal(1, 1, 20000), rng.normal(-1, 1, 20000)
    value, threshold = eer(targets, impostors)
    assert value == pytest.approx(0.1587, abs=0.01)  # Φ(-1)
    assert threshold == pytest.approx(0.0, abs=0.05)
    limit, frr = at_far(targets, impostors, 0.01)
    assert np.mean(impostors >= limit) <= 0.01
    assert frr == pytest.approx(np.mean(targets < limit))


def test_cosine() -> None:
    a = np.array([1.0, 0.0], dtype=np.float32)
    assert cosine(a, a) == pytest.approx(1.0)
    assert cosine(a, np.array([0.0, 2.0], dtype=np.float32)) == pytest.approx(0.0)
