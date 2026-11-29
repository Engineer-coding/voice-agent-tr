"""WebSocket üzerinden sesli görüşme: tam çift yönlü, araya girilebilir.

Protokol (`/ws/voice?session_id=...`):

İstemci → sunucu
- ikili çerçeve: 16 kHz, tek kanal, küçük endian 16 bit PCM (boyut serbest). İstemci asistan
  konuşurken de göndermeye devam eder (yankı giderme istemcide açık).
- `{"type": "text", "text": "..."}`: yazarak giriş (ör. telefon numarası)

Sunucu → istemci (JSON)
- `session`: oturum kimliği ve devam edip etmediği
- `vad`: `speech_start` / `speech_confirmed` / `speech_sustained` / `speech_end` / `noise_end`
- `transcript`: STT çıktısı
- `reply`: asistanın tam yanıt metni
- `audio`: ardından gelen ikili çerçevenin örnekleme hızı ve cümlesi; çerçeve 16 bit PCM
- `pause`: müşteri konuşmaya başladı, oynatmayı hemen duraklat
- `resume`: ses gürültü ya da kısa bir geri bildirimdi, kaldığın yerden devam et
- `cancel`: araya girme onaylandı, kuyruktaki sesi at
- `turn_end`: tur bitti, gecikme dökümü (`timings`)
- `end`: görüşme bitti (temsilciye devir)
- `error`: istemciye gösterilecek hata

Araya girme iki adımlıdır (ADR 0006): `start_s` kadar konuşma asistanı duraklatır (tepki
< 300 ms), `sustained_s` kadar konuşma turu iptal eder (LLM ve TTS durur). Konuşma `confirm_s`e
ulaşmadan biterse öksürük, gürültü sayılır ve asistan devam eder. `confirm_s` ile `sustained_s`
arasında biten konuşmada asistan devam eder ve konuşma arka planda çözülür: "evet", "tamam"
gibi geri bildirim değilse yanıt kesilir ve bu konuşma yeni tur olur.
"""

import asyncio
import contextlib
import json
import logging
import re
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from starlette.websockets import WebSocket, WebSocketDisconnect

from voice_agent.audio.io import AudioClip, float_to_pcm16, pcm16_to_float
from voice_agent.audio.speaker import MIN_SPEECH_S, SpeakerEmbedder
from voice_agent.audio.tts import split_sentences
from voice_agent.audio.vad import SAMPLE_RATE, Endpointer, SpeechEvent, Utterance
from voice_agent.dialogue.agent import DialogueAgent, VoiceSample
from voice_agent.dialogue.cancel import CancelToken, TurnCancelled
from voice_agent.dialogue.models import ConversationState
from voice_agent.gateway.engine import Engine
from voice_agent.gateway.sessions import SessionStore
from voice_agent.security.ratelimit import Limits
from voice_agent.telemetry.metrics import TurnTimings, VoiceMetrics
from voice_agent.telemetry.tracing import root_span, span

log = logging.getLogger(__name__)

MAX_TEXT_CHARS = 500
MAX_RAW_TEXT_CHARS = 4_000  # JSON zarfıyla birlikte tek yazılı mesaj
POLICY_VIOLATION = 1008  # WebSocket kapatma kodu
RATE_LIMITED = "Çok hızlı veri gönderiliyor, bağlantı kapatıldı."
INTERRUPTED_MARK = "[müşteri sözünü kesti]"
_SESSION_ID = re.compile(r"^[0-9a-f]{32}$")


def valid_session_id(value: str | None) -> str | None:
    return value if value and _SESSION_ID.match(value) else None


def merge_utterances(first: Utterance, second: Utterance) -> Utterance:
    """Müşteri kısa bir aradan sonra cümlesine devam ettiyse iki parçayı tek tur yapar."""
    return Utterance(
        samples=np.concatenate([first.samples, second.samples]),
        start_s=first.start_s,
        onset_s=first.onset_s,
        speech_end_s=second.speech_end_s,
        endpoint_s=second.endpoint_s,
        voiced_s=first.voiced_s + second.voiced_s,
    )


async def run_exclusive[T](lock: asyncio.Lock, fn: Callable[..., T], *args: Any) -> T:
    """`fn`'i iş parçacığında, kilit altında çalıştırır.

    Çağıran iptal edilirse iş parçacığı yarıda kesilemez; kilit iş bitene kadar tutulur ki
    sonraki tur aynı modeli eşzamanlı kullanmasın (CPU çekirdekleri paylaşılmasın).
    """

    async def job() -> T:
        async with lock:
            return await asyncio.to_thread(fn, *args)

    task = asyncio.ensure_future(job())
    task.add_done_callback(_consume_exception)
    return await asyncio.shield(task)


def _consume_exception(task: "asyncio.Future[Any]") -> None:
    if not task.cancelled():
        task.exception()


@dataclass
class _Turn:
    task: "asyncio.Task[None]"
    token: CancelToken
    utterance: Utterance | None  # yazarak girişte None
    snapshot: ConversationState
    tool_count: int
    audio_started: bool = False


@dataclass
class _Playback:
    """İstemcideki oynatma kuyruğunun sunucu tarafı tahmini (duraklatma ve kesme için)."""

    queued_end: float = 0.0  # kuyruğun biteceği an (perf_counter), duraklatılmamışken
    paused_at: float | None = None
    remaining_at_pause: float = 0.0
    sentences: list[tuple[str, float]] = field(default_factory=list)  # (cümle, tahmini başlangıç)

    def schedule(self, sentence: str, duration_s: float, now: float) -> None:
        if self.paused_at is not None:
            start = self.paused_at + self.remaining_at_pause
            self.remaining_at_pause += duration_s
        else:
            start = max(now, self.queued_end)
            self.queued_end = start + duration_s
        self.sentences.append((sentence, start))

    def playing(self, now: float) -> bool:
        return self.paused_at is not None or self.queued_end > now

    def pause(self, now: float) -> None:
        if self.paused_at is None:
            self.paused_at = now
            self.remaining_at_pause = max(0.0, self.queued_end - now)

    def resume(self, now: float) -> None:
        if self.paused_at is not None:
            shift = now - self.paused_at
            self.sentences = [
                (s, t + shift if t >= self.paused_at else t) for s, t in self.sentences
            ]
            self.queued_end = now + self.remaining_at_pause
            self.paused_at = None

    def spoken(self, now: float) -> list[str]:
        """Oynatılmaya başlamış cümleler."""
        cutoff = self.paused_at if self.paused_at is not None else now
        return [s for s, start in self.sentences if start < cutoff]

    def clear(self) -> None:
        self.queued_end = 0.0
        self.paused_at = None
        self.remaining_at_pause = 0.0
        self.sentences = []


class VoiceSession:
    def __init__(
        self,
        websocket: WebSocket,
        engine: Engine,
        store: SessionStore,
        metrics: VoiceMetrics,
        session_id: str,
        agent: DialogueAgent,
        resumed: bool,
        limits: Limits | None = None,
    ) -> None:
        self.ws = websocket
        self.engine = engine
        self.store = store
        self.metrics = metrics
        self.session_id = session_id
        self.agent = agent
        self.resumed = resumed
        self._send_lock = asyncio.Lock()
        self._endpointer = Endpointer(engine.vad_factory(), engine.endpoint)
        self._turn: _Turn | None = None
        self._pending: Utterance | None = None  # iptal edilen turun sesi, devamıyla birleşir
        self._agent_job: asyncio.Future[str] | None = None
        self._playback = _Playback()
        self._finished = asyncio.Event()
        self._check: asyncio.Task[None] | None = None  # kısa konuşmanın içerik kontrolü
        self.limits = limits or Limits()
        self._audio_bucket = self.limits.audio_bucket()
        self._text_bucket = self.limits.text_bucket()

    @classmethod
    async def open(
        cls,
        websocket: WebSocket,
        engine: Engine,
        store: SessionStore,
        metrics: VoiceMetrics,
        requested_id: str | None,
        limits: Limits | None = None,
    ) -> "VoiceSession":
        session_id = valid_session_id(requested_id)
        state = await store.load(session_id) if session_id else None
        resumed = state is not None
        if session_id is None or state is None:
            session_id = uuid.uuid4().hex
        agent = engine.new_agent(state)
        return cls(websocket, engine, store, metrics, session_id, agent, resumed, limits)

    # --- gönderim ---

    async def _send_json(self, payload: dict[str, object]) -> None:
        async with self._send_lock:
            await self.ws.send_json(payload)

    async def _send_audio(self, clip: AudioClip, sentence: str) -> None:
        async with self._send_lock:
            await self.ws.send_json(
                {"type": "audio", "sample_rate": clip.sample_rate, "text": sentence}
            )
            await self.ws.send_bytes(float_to_pcm16(clip.samples))
        self._playback.schedule(sentence, clip.duration_s, time.perf_counter())

    # --- ana döngü ---

    async def run(self) -> None:
        self.metrics.sessions.inc()
        await self._send_json(
            {"type": "session", "session_id": self.session_id, "resumed": self.resumed}
        )
        receiver = asyncio.create_task(self._receive_loop())
        finished = asyncio.create_task(self._finished.wait())
        try:
            if not self.resumed:
                greeting = self.agent.greet()
                await self.store.save(self.session_id, self.agent.state)
                await self._send_json({"type": "reply", "text": greeting})
                await self._speak(greeting, None)
            await asyncio.wait({receiver, finished}, return_when=asyncio.FIRST_COMPLETED)
            if finished.done() and not receiver.done():
                await self.ws.close()  # görüşme bitti (temsilciye devir)
        except WebSocketDisconnect:
            pass
        finally:
            tasks: list[asyncio.Future[Any]] = [receiver, finished]
            if self._turn is not None:
                self._turn.token.cancel()
                tasks.append(self._turn.task)
            if self._check is not None:
                tasks.append(self._check)
            for task in tasks:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, WebSocketDisconnect):
                    await task

    async def _receive_loop(self) -> None:
        while True:
            message = await self.ws.receive()
            if message["type"] == "websocket.disconnect":
                return
            if (data := message.get("bytes")) is not None:
                if len(data) > self.limits.max_frame_bytes or not self._audio_bucket.take(
                    len(data)
                ):
                    await self._reject("audio")
                    return
                received = time.perf_counter()
                self._endpointer.gate_active = self._playback.playing(received)
                for event in self._endpointer.feed(pcm16_to_float(data)):
                    await self._on_speech(event, received)
            elif (text := message.get("text")) is not None:
                if len(text) > MAX_RAW_TEXT_CHARS or not self._text_bucket.take():
                    await self._reject("text")
                    return
                await self._on_text(text)

    async def _reject(self, kind: str) -> None:
        """Oran sınırı aşıldı: bağlantı kapanır (ses akışında kısmi düşürme tutarsızlık yaratır)."""
        self.metrics.rate_limited.labels(kind=kind).inc()
        log.warning("Oran sınırı aşıldı: %s", kind)
        with contextlib.suppress(Exception):
            await self._send_json({"type": "error", "message": RATE_LIMITED})
            await self.ws.close(code=POLICY_VIOLATION)

    async def _on_text(self, raw: str) -> None:
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            await self._send_json({"type": "error", "message": "Geçersiz JSON"})
            return
        if not isinstance(payload, dict) or payload.get("type") != "text":
            await self._send_json({"type": "error", "message": "Bilinmeyen mesaj türü"})
            return
        text = str(payload.get("text", "")).strip()[:MAX_TEXT_CHARS]
        if not text:
            return
        if self._assistant_active():
            await self._interrupt(merge=False)
            await self._send_json({"type": "cancel"})
        self._start_turn(None, text, time.perf_counter())

    # --- sıra alma ve araya girme ---

    def _assistant_active(self) -> bool:
        return self._turn is not None or self._playback.playing(time.perf_counter())

    async def _on_speech(self, event: SpeechEvent, received: float) -> None:
        await self._send_json({"type": "vad", "state": event.kind, "at": round(event.at_s, 3)})
        now = time.perf_counter()
        match event.kind:
            case "speech_start":
                if self._playback.playing(now) and self._playback.paused_at is None:
                    self._playback.pause(now)
                    await self._send_json({"type": "pause"})
                    reaction = event.detection_delay_s + (time.perf_counter() - received)
                    self.metrics.barge_in_seconds.observe(reaction)
                elif (
                    self._turn is not None
                    and not self._turn.audio_started
                    and self._turn.utterance is not None
                ):
                    # Müşteri kısa bir aradan sonra devam ediyor: yanıtı hazırlamayı bırak,
                    # bu konuşmayı yenisiyle birleştir.
                    await self._interrupt(merge=True)
            case "speech_confirmed":
                if self._playback.paused_at is None and (
                    self._turn is not None and self._turn.utterance is None
                ):
                    await self._cancel()  # yazılı soru işlenirken müşteri konuşmaya başladı
            case "speech_sustained":
                if self._playback.paused_at is not None:
                    await self._cancel()
            case "noise_end":
                await self._resume_if_paused()
                if self._pending is not None and self._turn is None:
                    pending, self._pending = self._pending, None
                    self._start_turn(pending, None, now)
            case "speech_end":
                assert event.utterance is not None
                utterance = event.utterance
                if self._playback.paused_at is not None:
                    if utterance.voiced_s < self._endpointer.config.confirm_s:
                        await self._resume_if_paused()  # öksürük, "hı hı"
                        return
                    # Kısa konuşma: çoğunlukla "evet", "tamam" gibi geri bildirimdir. STT ~2 sn
                    # sürdüğü için asistan beklemeden devam eder; içerik geri bildirim değilse
                    # yanıt o zaman kesilir ve konuşma yeni tur olur.
                    await self._resume_if_paused()
                    self._check = asyncio.create_task(self._check_short_speech(utterance))
                    return
                if self._pending is not None:
                    utterance = merge_utterances(self._pending, utterance)
                    self._pending = None
                    self.metrics.interruptions.labels(outcome="merge").inc()
                self._start_turn(utterance, None, now)

    async def _check_short_speech(self, utterance: Utterance) -> None:
        started = time.perf_counter()
        clip = AudioClip(utterance.samples, SAMPLE_RATE)
        with span("stt", **{"audio.seconds": round(clip.duration_s, 3), "barge_in_check": True}):
            result = await run_exclusive(self.engine.stt_lock, self.engine.stt.transcribe, clip)
        transcript = result.text.strip()
        if is_backchannel(transcript):
            return
        if self._assistant_active():
            await self._cancel()
        self._start_turn(utterance, None, started, transcript=transcript)

    async def _cancel(self) -> None:
        await self._interrupt(merge=False)
        await self._send_json({"type": "cancel"})
        self.metrics.interruptions.labels(outcome="cancel").inc()

    async def _resume_if_paused(self) -> None:
        if self._playback.paused_at is not None:
            self._playback.resume(time.perf_counter())
            await self._send_json({"type": "resume"})
            self.metrics.interruptions.labels(outcome="resume").inc()

    async def _interrupt(self, merge: bool) -> None:
        """Etkin turu iptal eder ve oynatılmamış sesi bırakır.

        `merge`: tur henüz ses üretmeden iptal edildiyse durumu turdan önceki hâline döndür ve
        konuşmayı sonrakiyle birleştirmek üzere sakla (araç çalıştıysa geri alınmaz).
        """
        now = time.perf_counter()
        turn, self._turn = self._turn, None
        if turn is not None:
            turn.token.cancel()
            turn.task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await turn.task
            await self._wait_agent_idle()
            untouched = len(self.agent.state.tool_log) == turn.tool_count
            if merge and not turn.audio_started and turn.utterance is not None and untouched:
                self.agent.state = turn.snapshot
                self._pending = turn.utterance
        if self._playback.sentences:
            self._mark_interrupted(self._playback.spoken(now))
        self._playback.clear()
        await self.store.save(self.session_id, self.agent.state)

    def _mark_interrupted(self, spoken: list[str]) -> None:
        """Müşterinin duymadığı kısmı geçmişten çıkarır; LLM yanıtın kesildiğini bilir."""
        messages = self.agent.state.messages
        if messages and messages[-1].role == "assistant":
            heard = " ".join(spoken).strip()
            content = f"{heard} {INTERRUPTED_MARK}".strip()
            messages[-1] = messages[-1].model_copy(update={"content": content})

    async def _wait_agent_idle(self) -> None:
        """İptal edilen turun diyalog iş parçacığı bitmeden yeni tur durumu değiştirmesin."""
        job = self._agent_job
        if job is not None and not job.done():
            await asyncio.wait({job})

    # --- tur ---

    def _start_turn(
        self,
        utterance: Utterance | None,
        text: str | None,
        started: float,
        transcript: str | None = None,
    ) -> None:
        """`transcript`: araya girme kararında çözülmüş konuşma; STT tekrar çalışmaz."""
        token = CancelToken()
        snapshot = self.agent.state.model_copy(deep=True)
        task = asyncio.create_task(self._run_turn(utterance, text, started, token, transcript))
        self._turn = _Turn(
            task=task,
            token=token,
            utterance=utterance,
            snapshot=snapshot,
            tool_count=len(snapshot.tool_log),
        )

    async def _run_turn(
        self,
        utterance: Utterance | None,
        text: str | None,
        start: float,
        token: CancelToken,
        transcript: str | None,
    ) -> None:
        attributes = {
            "session.id": self.session_id,
            "source": "text" if utterance is None else "voice",
        }
        try:
            with root_span("voice.turn", **attributes):
                await self._turn_body(utterance, text, start, token, transcript)
        except (asyncio.CancelledError, TurnCancelled):
            raise asyncio.CancelledError from None
        except WebSocketDisconnect:
            return
        except Exception:
            log.exception("Tur işlenemedi")
            await self._send_json(
                {"type": "error", "message": "Bir sorun oluştu, lütfen tekrar söyleyin."}
            )
        finally:
            if self._turn is not None and self._turn.token is token:
                self._turn = None

    async def _turn_body(
        self,
        utterance: Utterance | None,
        text: str | None,
        start: float,
        token: CancelToken,
        transcript: str | None,
    ) -> None:
        if utterance is not None:
            vad_s = utterance.endpoint_delay_s
            if transcript is None:
                clip = AudioClip(utterance.samples, SAMPLE_RATE)
                with span("stt", **{"audio.seconds": round(clip.duration_s, 3)}):
                    transcription = await run_exclusive(
                        self.engine.stt_lock, self.engine.stt.transcribe, clip
                    )
                transcript = transcription.text.strip()
            user_text = transcript
            source = "voice"
        else:
            vad_s = 0.0
            user_text = text or ""
            source = "text"
        stt_done = time.perf_counter()
        token.raise_if_cancelled()
        await self._send_json({"type": "transcript", "text": user_text, "source": source})
        if not _has_words(user_text):
            return  # gürültü ya da boş çıktı: yanıt verme

        await self._wait_agent_idle()
        voice = None
        if utterance is not None and self.engine.speaker is not None and self.agent.wants_voice():
            with span("speaker.embed"):
                voice = await asyncio.to_thread(voice_sample, self.engine.speaker, utterance)
            token.raise_if_cancelled()
        first_tool = len(self.agent.state.tool_log)
        job = asyncio.ensure_future(asyncio.to_thread(self.agent.handle, user_text, token, voice))
        job.add_done_callback(_consume_exception)
        self._agent_job = job
        reply = await asyncio.shield(job)
        llm_done = time.perf_counter()
        await self.store.save(self.session_id, self.agent.state)
        self.metrics.observe_tools(self.agent.state.tool_log[first_tool:])
        await self._send_json({"type": "reply", "text": reply})

        with span("tts") as tts_span:
            tts_first, first_audio_at = await self._speak(reply, token)
            tts_span.set_attribute("tts.first_sentence_s", round(tts_first, 4))
        timings = TurnTimings(
            vad=vad_s,
            stt=stt_done - start,
            llm=llm_done - stt_done,
            tts_first=tts_first,
            first_audio=vad_s + (first_audio_at - start),
        )
        self.metrics.observe(timings, source=source)
        await self._send_json({"type": "turn_end", "timings": timings.as_dict()})
        if self.agent.finished:
            await self._send_json({"type": "end"})
            self._finished.set()

    async def _speak(self, text: str, token: CancelToken | None) -> tuple[float, float]:
        """Yanıtı cümle cümle seslendirip gönderir. (ilk cümle TTS süresi, ilk ses anı) döner."""
        tts_first = 0.0
        first_audio_at = time.perf_counter()
        for i, sentence in enumerate(split_sentences(text)):
            started = time.perf_counter()
            clip = await run_exclusive(self.engine.tts_lock, self.engine.tts.synthesize, sentence)
            if token is not None:
                token.raise_if_cancelled()
            if i == 0:
                tts_first = time.perf_counter() - started
            await self._send_audio(clip, sentence)
            if self._turn is not None and self._turn.token is token:
                self._turn.audio_started = True
            if i == 0:
                first_audio_at = time.perf_counter()
        return tts_first, first_audio_at


# Whisper'ın Türkçede sessizlik ve gürültüde sık uydurduğu altyazı kalıpları.
_HALLUCINATIONS = ("altyazı m.k", "abone olmayı unutmayın", "izlediğiniz için teşekkürler")


def voice_sample(embedder: SpeakerEmbedder, utterance: Utterance) -> VoiceSample | None:
    """Konuşmanın ses izi; sondaki sessizlik atılır. Ham ses bu fonksiyondan dışarı çıkmaz."""
    if utterance.voiced_s < MIN_SPEECH_S:
        return None
    end = int((utterance.speech_end_s - utterance.start_s) * SAMPLE_RATE)
    embedding = embedder.embed(utterance.samples[:end])
    return VoiceSample(
        embedding=[float(x) for x in embedding], model=embedder.name, speech_s=utterance.voiced_s
    )


# Asistanı kesmeden dinlediğini gösteren kısa geri bildirimler.
BACKCHANNELS = frozenset(
    {
        "evet",
        "he",
        "hı",
        "hıhı",
        "hı hı",
        "hm",
        "hmm",
        "ım",
        "aha",
        "tamam",
        "peki",
        "anladım",
        "doğru",
        "tabii",
        "tabi",
        "olur",
        "evet evet",
        "tamam tamam",
        "anlıyorum",
        "öyle",
    }
)


def is_backchannel(text: str) -> bool:
    """Boş çıktı (gürültü) ya da yalnızca geri bildirim sözcükleri."""
    words = re.sub(r"[^\w\s]", " ", text.lower()).split()
    if not words or not _has_words(text):
        return True
    return " ".join(words) in BACKCHANNELS or all(w in BACKCHANNELS for w in words)


def _has_words(text: str) -> bool:
    lowered = text.lower()
    return bool(re.search(r"\w", text)) and not any(h in lowered for h in _HALLUCINATIONS)
