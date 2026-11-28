"""Konuşma sonu tespiti testleri. Enerji tabanlı VAD ile deterministik çalışır."""

import numpy as np
import pytest

from tests.fakes import tone
from voice_agent.audio.vad import (
    SAMPLE_RATE,
    EndpointConfig,
    Endpointer,
    EnergyVAD,
    SpeechEvent,
    Utterance,
)


def _silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)


def _speech(seconds: float) -> np.ndarray:
    return tone(seconds, SAMPLE_RATE).samples


def _utterances(events: list[SpeechEvent]) -> list[Utterance]:
    return [e.utterance for e in events if e.utterance is not None]


def _feed_in_chunks(endpointer: Endpointer, audio: np.ndarray, chunk: int) -> list[Utterance]:
    out: list[SpeechEvent] = []
    for i in range(0, audio.size, chunk):
        out.extend(endpointer.feed(audio[i : i + chunk]))
    return _utterances(out)


def test_detects_one_utterance_and_end_of_speech() -> None:
    endpointer = Endpointer(EnergyVAD())
    audio = np.concatenate([_silence(1.0), _speech(1.0), _silence(1.0)])

    events = endpointer.feed(audio)
    utterances = _utterances(events)

    assert len(utterances) == 1
    u = utterances[0]
    assert u.start_s == pytest.approx(1.0 - 0.3, abs=0.04)  # ön ek (pre-roll) dahil
    assert u.speech_end_s == pytest.approx(2.0, abs=0.04)
    assert u.endpoint_delay_s == pytest.approx(0.6, abs=0.04)
    assert u.duration_s == pytest.approx(1.0 + 0.3 + 0.6, abs=0.07)
    assert u.onset_s == pytest.approx(1.0, abs=0.04)
    assert u.voiced_s == pytest.approx(1.0, abs=0.04)
    assert [e.kind for e in events] == [
        "speech_start",
        "speech_confirmed",
        "speech_sustained",
        "speech_end",
    ]
    start, confirmed = events[0], events[1]
    assert start.detection_delay_s == pytest.approx(0.2, abs=0.04)  # araya girme tepkisi
    assert confirmed.detection_delay_s == pytest.approx(0.5, abs=0.04)


def test_chunk_size_does_not_change_result() -> None:
    audio = np.concatenate([_silence(0.5), _speech(0.8), _silence(0.8)])
    whole = _utterances(Endpointer(EnergyVAD()).feed(audio))
    for chunk in (160, 1000, 4096):
        parts = _feed_in_chunks(Endpointer(EnergyVAD()), audio, chunk)
        assert len(parts) == len(whole) == 1
        assert parts[0].speech_end_s == whole[0].speech_end_s
        assert np.array_equal(parts[0].samples, whole[0].samples)


def test_short_noise_is_ignored() -> None:
    audio = np.concatenate([_silence(0.5), _speech(0.1), _silence(1.0)])
    assert Endpointer(EnergyVAD()).feed(audio) == []


def test_noise_that_looked_like_speech_ends_as_noise() -> None:
    """0,2 sn'lik ses asistanı duraklatır ama tur olmaz: `noise_end` ile devam edilir."""
    audio = np.concatenate([_silence(0.5), _speech(0.2), _silence(1.0)])
    events = Endpointer(EnergyVAD()).feed(audio)
    assert [e.kind for e in events] == ["speech_start", "noise_end"]


def test_short_answer_is_a_turn_but_not_a_confirmed_barge_in() -> None:
    """ "Evet" gibi kısa yanıtlar tur olur; asistan konuşurken ise araya girme sayılmaz."""
    audio = np.concatenate([_silence(0.5), _speech(0.35), _silence(1.0)])
    events = Endpointer(EnergyVAD()).feed(audio)
    assert [e.kind for e in events] == ["speech_start", "speech_end"]


def test_short_pause_inside_speech_does_not_split() -> None:
    audio = np.concatenate([_speech(0.6), _silence(0.3), _speech(0.6), _silence(1.0)])
    utterances = _utterances(Endpointer(EnergyVAD()).feed(audio))
    assert len(utterances) == 1


def test_two_utterances() -> None:
    audio = np.concatenate([_speech(0.5), _silence(1.0), _speech(0.5), _silence(1.0)])
    assert len(_utterances(Endpointer(EnergyVAD()).feed(audio))) == 2


def test_long_speech_is_cut_at_max_length() -> None:
    config = EndpointConfig(max_utterance_s=2.0)
    utterances = _utterances(Endpointer(EnergyVAD(), config).feed(_speech(5.0)))
    assert len(utterances) == 2
    assert all(u.duration_s <= 2.05 for u in utterances)


def test_silero_vad_separates_silence_from_noise() -> None:
    pytest.importorskip("onnxruntime")
    pytest.importorskip("faster_whisper")
    from voice_agent.audio.vad import WINDOW, SileroVAD

    vad = SileroVAD()
    silence = [vad.probability(np.zeros(WINDOW, dtype=np.float32)) for _ in range(20)]
    assert max(silence) < 0.5
    vad.reset()
    assert 0.0 <= vad.probability(_speech(0.032)[:WINDOW]) <= 1.0


def test_quiet_echo_is_ignored_while_assistant_speaks() -> None:
    """Yankı gidericiden sızan kısık asistan sesi araya girme sayılmaz; normal konuşma sayılır."""
    quiet = (_speech(1.0) * 0.003).astype(np.float32)  # ~-53 dBFS
    audio = np.concatenate([quiet, _silence(1.0)])

    gated = Endpointer(EnergyVAD(threshold_db=-70))
    gated.gate_active = True
    assert gated.feed(audio) == []

    open_ = Endpointer(EnergyVAD(threshold_db=-70))
    assert next(e.kind for e in open_.feed(audio)) == "speech_start"

    loud = Endpointer(EnergyVAD(threshold_db=-70))
    loud.gate_active = True
    assert len(_utterances(loud.feed(np.concatenate([_speech(1.0), _silence(1.0)])))) == 1


def test_residual_echo_above_fixed_gate_is_learned() -> None:
    """Sabit kapıyı aşan yankı (-35 dBFS) tabanı yükseltir; üstüne gelen konuşma algılanır."""
    tone_ = _speech(3.0)
    echo = (tone_ / np.sqrt(np.mean(np.square(tone_))) * 10 ** (-35 / 20)).astype(np.float32)
    ep = Endpointer(EnergyVAD(threshold_db=-70))
    ep.gate_active = True
    assert ep.feed(echo[: int(0.5 * SAMPLE_RATE)]) == []  # öğrenme
    assert ep.feed(echo[int(0.5 * SAMPLE_RATE) :]) == []
    assert ep.barge_in_gate_dbfs == pytest.approx(-35 + 8, abs=1)

    speech = _speech(1.0) + echo[:SAMPLE_RATE]  # ~-13 dBFS konuşma
    events = ep.feed(np.concatenate([speech, echo[:SAMPLE_RATE]]))
    assert [e.kind for e in events][:2] == ["speech_start", "speech_confirmed"]
