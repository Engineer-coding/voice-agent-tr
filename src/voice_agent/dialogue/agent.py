"""LangGraph ile diyalog yöneticisi.

Her kullanıcı turu bir graf çalıştırmasıdır:

    ingest ──► agent ──► (araç çağrısı) ──► tools ──► agent ──► ... ──► END
                  └────► (yanıt) ───────────────────────────────────► END

- `ingest`: mesajı geçmişe ekler. Onay aşamasındaysa evet/hayır kararını KOD verir.
- `agent`: LLM'e yalnızca mevcut aşamanın izinli araçlarını gösterir.
- `tools`: izin listesi ve Pydantic doğrulamasından geçen çağrıyı yürütür.
"""

import math
from dataclasses import dataclass
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from voice_agent.dialogue.cancel import CancelToken
from voice_agent.dialogue.confirmation import parse_confirmation
from voice_agent.dialogue.executor import ToolExecutor
from voice_agent.dialogue.llm import LLM, build_request
from voice_agent.dialogue.models import (
    INTENT_PHASE,
    ConversationState,
    LLMDecision,
    Message,
    Phase,
    ToolCall,
)
from voice_agent.dialogue.rule_based import find_birth_date, find_phone
from voice_agent.security.audit import log_turn
from voice_agent.telemetry.tracing import set_text, span
from voice_agent.tools.crm_client import CRMClient, CRMError
from voice_agent.tools.schemas import ToolName

GREETING = (
    "Merhaba, müşteri hizmetlerine hoş geldiniz. Kimliğinizi doğrulamak için telefon "
    "numaranızı ve doğum tarihinizi söyler misiniz?"
)
HANDOFF_REPLY = "Sizi bir müşteri temsilcisine aktarıyorum, lütfen hatta kalın."
MAX_STEPS = 6

# Ses izi (ADR 0007). Rıza metni KVKK aydınlatmasının kısa hâlidir: ne saklandığı ve silinebildiği.
VOICE_CONSENT_QUESTION = (
    "Bir sonraki aramanızda sizi sesinizden tanıyabilmemiz için ses izinizi kaydetmemize izin "
    "verir misiniz? Ses kaydınız saklanmaz, yalnızca sesinizden çıkarılan bir ses izi saklanır "
    "ve istediğiniz zaman silinir."
)
VOICE_ENROLLED_REPLY = (
    "Ses iziniz kaydedildi. Bir sonraki aramanızda telefon numaranızı söylemeniz yeterli olacak. "
    "Size nasıl yardımcı olabilirim?"
)
VOICE_DECLINED_REPLY = "Anlaşıldı, ses iziniz kaydedilmedi. Size nasıl yardımcı olabilirim?"
VOICE_ENROLL_FAILED_REPLY = "Ses izinizi şu anda kaydedemedim. Size nasıl yardımcı olabilirim?"
# Sesle doğrulanan müşteride paket değişikliği öncesi ek doğrulama (ADR 0008).
STEP_UP_QUESTION = (
    "Güvenliğiniz için, sesinizden doğruladığımız aramalarda paket değişikliğinden önce doğum "
    "tarihinizi de soruyoruz. Doğum tarihinizi söyler misiniz?"
)
STEP_UP_REPEAT = (
    "Paket değişikliği için doğum tarihinizi gün, ay ve yıl olarak söyler misiniz? "
    "Vazgeçmek isterseniz hayır diyebilirsiniz."
)
STEP_UP_MISMATCH = "Doğum tarihi eşleşmedi. Tekrar söyler misiniz?"
MIN_VERIFY_SPEECH_S = 1.5  # bundan kısa seste ses doğrulaması denenmez
MIN_ENROLL_SPEECH_S = 3.0  # ses izi için gereken toplam konuşma


@dataclass(frozen=True)
class VoiceSample:
    """Bir kullanıcı turunun ses izi. Ağ geçidi çıkarır; ham ses diyalog katmanına gelmez."""

    embedding: list[float]
    model: str
    speech_s: float


def average_voiceprint(samples: list[VoiceSample]) -> VoiceSample | None:
    """Konuşma süresiyle ağırlıklı ortalama (aynı modelden), birim uzunlukta."""
    if not samples:
        return None
    model = samples[-1].model
    same = [v for v in samples if v.model == model]
    total = [0.0] * len(same[0].embedding)
    for sample in same:
        for i, x in enumerate(sample.embedding):
            total[i] += x * sample.speech_s
    norm = math.sqrt(sum(x * x for x in total)) or 1.0
    return VoiceSample(
        embedding=[x / norm for x in total],
        model=model,
        speech_s=sum(v.speech_s for v in same),
    )


# Niyet değişikliğine izin verilen aşamalar (hepsi kimlik doğrulaması gerektirir).
INTENT_SWITCH_PHASES = {
    Phase.INTENT,
    Phase.BILLING,
    Phase.PACKAGE_CHANGE,
    Phase.FAULT_REPORT,
    Phase.CLOSING,
}


class TurnState(TypedDict):
    conv: ConversationState
    cancel: CancelToken | None
    voice: VoiceSample | None
    user_text: str
    decision: LLMDecision | None
    steps: int
    reply: str | None


class DialogueAgent:
    def __init__(self, llm: LLM, crm: CRMClient, state: ConversationState | None = None) -> None:
        self.llm = llm
        self.executor = ToolExecutor(crm)
        self.state = state or ConversationState()
        self._graph = self._build()
        # Kimlik doğrulama turlarının ses izleri; yalnızca bellekte, oturum deposuna yazılmaz.
        self._voice_samples: list[VoiceSample] = []

    # --- genel API ---

    def greet(self) -> str:
        self.state.phase = Phase.AUTHENTICATION
        self.state.messages.append(Message(role="assistant", content=GREETING))
        return GREETING

    def wants_voice(self) -> bool:
        """Bu turun ses izi işe yarar mı (ağ geçidi gereksiz yere hesaplamasın)."""
        return self.state.phase == Phase.AUTHENTICATION and not self.state.authenticated

    def handle(
        self, user_text: str, cancel: CancelToken | None = None, voice: VoiceSample | None = None
    ) -> str:
        """Bir kullanıcı turunu işler ve maskelenmiş denetim kaydını yazar (`log_turn`).

        `cancel` iptal edilirse `TurnCancelled` fırlatır: yanıt geçmişe eklenmez, iptal
        sonrası yeni LLM çağrısı veya araç çağrısı yapılmaz.

        `voice`: sesli turda müşterinin ses izi (yazılı turda yok)."""
        first_tool = len(self.state.tool_log)
        with span("dialogue", phase=str(self.state.phase)) as current:
            set_text(current, "input.value", user_text, (self.state.customer_name,))
            reply = self._handle(user_text, cancel, voice)
            names = (self.state.customer_name,)
            set_text(current, "output.value", reply, names)
            current.set_attribute("phase.after", str(self.state.phase))
            current.set_attribute("authenticated", self.state.authenticated)
        log_turn(self.state, user_text, reply, self.state.tool_log[first_tool:])
        return reply

    def _handle(self, user_text: str, cancel: CancelToken | None, voice: VoiceSample | None) -> str:
        if self.state.phase == Phase.GREETING:
            self.greet()
        if self.state.phase == Phase.HANDOFF:
            return HANDOFF_REPLY
        if self.state.voice_consent_pending:
            consent_reply = self._consent(user_text)
            if consent_reply is not None:
                self.state.messages.append(Message(role="assistant", content=consent_reply))
                return consent_reply
        if voice is not None and self.wants_voice():
            self._voice_samples.append(voice)
        was_authenticated = self.state.authenticated
        result = self._graph.invoke(
            {
                "conv": self.state,
                "cancel": cancel,
                "voice": voice,
                "user_text": user_text,
                "decision": None,
                "steps": 0,
                "reply": None,
            }
        )
        if cancel is not None:
            cancel.raise_if_cancelled()
        reply = result["reply"] or HANDOFF_REPLY
        if not was_authenticated and self._should_offer_enrollment():
            reply = (
                f"Teşekkürler {self.state.customer_name}, kimliğiniz doğrulandı. "
                f"{VOICE_CONSENT_QUESTION}"
            )
            self.state.voice_consent_pending = True
        self.state.messages.append(Message(role="assistant", content=reply))
        return reply

    # --- ses izi ---

    def _should_offer_enrollment(self) -> bool:
        """Doğum tarihiyle yeni doğrulandı, başka bir istek yok, yeterli ses var, ses izi yok."""
        conv = self.state
        if not (conv.authenticated and conv.auth_method == "birth_date"):
            return False
        if conv.phase != Phase.INTENT or conv.customer_id is None:
            return False
        voiceprint = average_voiceprint(self._voice_samples)
        if voiceprint is None or voiceprint.speech_s < MIN_ENROLL_SPEECH_S:
            return False
        try:
            return not self.executor.crm.voiceprint_status(conv.customer_id).enrolled
        except CRMError:
            return False

    def _consent(self, user_text: str) -> str | None:
        """Rıza yanıtını KOD yorumlar. Evet/hayır değilse rıza yok sayılır, tur normal işlenir."""
        conv = self.state
        conv.voice_consent_pending = False
        answer = parse_confirmation(user_text)
        if answer is None:
            return None
        conv.messages.append(Message(role="user", content=user_text))
        voiceprint = average_voiceprint(self._voice_samples)
        self._voice_samples.clear()
        if answer == "no" or voiceprint is None:
            return VOICE_DECLINED_REPLY
        conv.voice_consent = True
        result = self.executor.execute(
            conv,
            ToolCall(
                name=ToolName.ENROLL_VOICE,
                arguments={"embedding": voiceprint.embedding, "model": voiceprint.model},
            ),
            initiator="system",
        )
        conv.voice_consent = False
        return VOICE_ENROLL_FAILED_REPLY if result.is_error else VOICE_ENROLLED_REPLY

    @property
    def finished(self) -> bool:
        return self.state.phase == Phase.HANDOFF

    # --- graf ---

    def _build(self) -> CompiledStateGraph[TurnState, None, TurnState, TurnState]:
        graph = StateGraph(TurnState)
        graph.add_node("ingest", self._ingest)
        graph.add_node("agent", self._agent)
        graph.add_node("tools", self._tools)
        graph.add_edge(START, "ingest")
        graph.add_conditional_edges(
            "ingest",
            lambda state: "end" if state["reply"] else "agent",
            {"agent": "agent", "end": END},
        )
        graph.add_conditional_edges(
            "agent", self._route, {"tools": "tools", "agent": "agent", "end": END}
        )
        graph.add_edge("tools", "agent")
        return graph.compile()

    def _ingest(self, state: TurnState) -> dict[str, object]:
        conv = state["conv"]
        conv.messages.append(Message(role="user", content=state["user_text"]))
        self._try_voice(conv, state["user_text"], state["voice"])
        if conv.phase == Phase.CONFIRMATION and conv.pending_package_id:
            if conv.step_up_pending:
                return self._step_up(conv, state["user_text"])
            answer = parse_confirmation(state["user_text"])
            if answer == "yes":
                conv.package_change_confirmed = True
                if conv.auth_method == "voice" and not conv.step_up_verified:
                    conv.step_up_pending = True
                    return {"reply": STEP_UP_QUESTION}
                self._change_package(conv)
            elif answer == "no":
                self._cancel_package_change(conv)
        return {}

    def _change_package(self, conv: ConversationState) -> None:
        self.executor.execute(
            conv,
            ToolCall(
                name=ToolName.CHANGE_PACKAGE, arguments={"package_id": conv.pending_package_id}
            ),
            initiator="system",
        )

    @staticmethod
    def _cancel_package_change(conv: ConversationState) -> None:
        conv.pending_package_id = None
        conv.package_change_confirmed = False
        conv.step_up_pending = False
        conv.phase = Phase.PACKAGE_CHANGE

    def _step_up(self, conv: ConversationState, text: str) -> dict[str, object]:
        """Sesle doğrulanan müşteri onay verdi; değişiklikten önce doğum tarihi doğrulanır.

        Ses kayıttan çalınabilir ya da klonlanabilir (ADR 0007); geri alınamayan işlem için
        bilinen bir bilgi de istenir. Kararı KOD verir, tarih yoksa işlem yapılmaz.
        """
        birth = find_birth_date(text)
        if birth is None:
            if parse_confirmation(text) == "no":
                self._cancel_package_change(conv)
                return {}
            return {"reply": STEP_UP_REPEAT}
        if conv.auth_phone is None:  # olmamalı: ses doğrulaması numarayı kaydeder
            conv.phase = Phase.HANDOFF
            return {"reply": HANDOFF_REPLY}
        self.executor.execute(
            conv,
            ToolCall(
                name=ToolName.VERIFY_IDENTITY,
                arguments={"phone": conv.auth_phone, "birth_date": birth.isoformat()},
            ),
            initiator="system",
        )
        conv.step_up_pending = False
        if conv.phase == Phase.HANDOFF:
            return {"reply": HANDOFF_REPLY}
        if not conv.step_up_verified:
            conv.step_up_pending = True
            return {"reply": STEP_UP_MISMATCH}
        self._change_package(conv)
        return {}  # LLM değişiklik sonucunu müşteriye söyler

    def _try_voice(self, conv: ConversationState, text: str, voice: VoiceSample | None) -> None:
        """Müşteri yalnızca numarasını söylediyse ses iziyle doğrulamayı dener (KOD karar verir).

        Doğum tarihi de söylendiyse normal doğrulama yapılır. Görüşme başına tek deneme; başarısız
        olursa LLM doğum tarihini ister.
        """
        if voice is None or voice.speech_s < MIN_VERIFY_SPEECH_S:
            return
        if conv.phase != Phase.AUTHENTICATION or conv.authenticated or conv.voice_attempted:
            return
        phone = find_phone(text)
        if phone is None or find_birth_date(text) is not None:
            return
        self.executor.execute(
            conv,
            ToolCall(
                name=ToolName.VERIFY_VOICE,
                arguments={"phone": phone, "embedding": voice.embedding, "model": voice.model},
            ),
            initiator="system",
        )

    @staticmethod
    def _check(state: TurnState) -> None:
        if (cancel := state["cancel"]) is not None:
            cancel.raise_if_cancelled()

    def _agent(self, state: TurnState) -> dict[str, object]:
        self._check(state)
        conv = state["conv"]
        steps = state["steps"] + 1
        if conv.phase == Phase.HANDOFF:
            return {"decision": None, "reply": state["reply"] or HANDOFF_REPLY, "steps": steps}
        if steps > MAX_STEPS:
            conv.phase = Phase.HANDOFF
            return {"decision": None, "reply": HANDOFF_REPLY, "steps": steps}
        with span("llm.decide", phase=str(conv.phase), step=steps) as current:
            decision = self.llm.decide(build_request(conv), cancel=state["cancel"])
            current.set_attribute("decision", _decision_kind(decision))
            if decision.tool_call is not None:
                current.set_attribute("tool.name", str(decision.tool_call.name))
        if (
            decision.intent is not None
            and conv.authenticated
            and conv.phase in INTENT_SWITCH_PHASES
        ):
            conv.phase = INTENT_PHASE[decision.intent]
        return {"decision": decision, "reply": decision.reply, "steps": steps}

    def _route(self, state: TurnState) -> Literal["tools", "agent", "end"]:
        decision = state["decision"]
        if decision is None or decision.reply is not None:
            return "end"
        if decision.tool_call is not None:
            return "tools"
        return "agent"  # yalnızca niyet değişti, yeni aşamanın araçlarıyla tekrar sor

    def _tools(self, state: TurnState) -> dict[str, object]:
        self._check(state)
        decision = state["decision"]
        assert decision is not None and decision.tool_call is not None
        self.executor.execute(state["conv"], decision.tool_call, initiator="llm")
        return {}


def _decision_kind(decision: LLMDecision) -> str:
    if decision.tool_call is not None:
        return "tool"
    return "reply" if decision.reply is not None else "intent"
