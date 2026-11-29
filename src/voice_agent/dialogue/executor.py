"""Araç çağrılarını doğrular, izin kontrolünden geçirir, yürütür ve durum geçişlerini uygular."""

import json
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from voice_agent.dialogue.models import ConversationState, Message, Phase, ToolCall, ToolLogEntry
from voice_agent.dialogue.policy import ToolNotAllowedError, check_tool_allowed
from voice_agent.telemetry.tracing import set_text, span
from voice_agent.tools.crm_client import CRMClient, CRMError
from voice_agent.tools.schemas import (
    TOOL_ARGS,
    ChangePackageArgs,
    CreateFaultTicketArgs,
    EnrollVoiceArgs,
    GetBillArgs,
    SelectPackageArgs,
    ToolName,
    TransferToAgentArgs,
    VerifyIdentityArgs,
    VerifyVoiceArgs,
)

MAX_AUTH_FAILURES = 3  # görüşme başına; numara başına sınır CRM'de (ADR 0008)
LOCKED_STATUS = 429


class ToolExecutor:
    def __init__(self, crm: CRMClient) -> None:
        self.crm = crm

    def execute(
        self,
        state: ConversationState,
        call: ToolCall,
        initiator: Literal["llm", "system"] = "llm",
    ) -> Message:
        """Aracı çalıştırır ve sonucu `tool` mesajı olarak geçmişe ekler.

        Hata durumunda istisna fırlatmaz; hatayı veri olarak döndürür ki LLM müşteriye
        uygun bir yanıt verebilsin.
        """
        with span(
            f"tool.{call.name}", **{"tool.name": str(call.name), "initiator": initiator}
        ) as s:
            message = self._execute(state, call, initiator)
            entry = state.tool_log[-1]
            s.set_attribute("allowed", entry.allowed)
            if entry.error:
                set_text(s, "tool.error", entry.error)
            return message

    def _execute(
        self, state: ConversationState, call: ToolCall, initiator: Literal["llm", "system"]
    ) -> Message:
        log = ToolLogEntry(
            name=call.name, arguments=_redact(call.arguments), initiator=initiator, allowed=False
        )
        state.tool_log.append(log)
        try:
            check_tool_allowed(state, call, initiator)
            args = TOOL_ARGS[call.name].model_validate(call.arguments)
            log.allowed = True
            result = self._run(state, call.name, args)
            message = Message(role="tool", tool_name=call.name, content=_to_json(result))
        except ToolNotAllowedError as exc:
            log.error = str(exc)
            message = _error(call.name, "not_allowed", str(exc))
        except ValidationError as exc:
            log.error = "geçersiz argüman"
            message = _error(call.name, "invalid_arguments", _short(exc))
        except CRMError as exc:
            log.error = exc.detail
            if exc.status_code == LOCKED_STATUS and call.name == ToolName.VERIFY_IDENTITY:
                # Numara çok fazla başarısız deneme yüzünden kilitli: temsilciye aktar.
                state.phase = Phase.HANDOFF
            message = _error(call.name, "crm_error", exc.detail)
        state.messages.append(message)
        return message

    def _run(self, state: ConversationState, name: ToolName, args: BaseModel) -> Any:
        customer_id = state.customer_id or ""
        match name, args:
            case ToolName.VERIFY_IDENTITY, VerifyIdentityArgs():
                identity = self.crm.verify_identity(args.phone, args.birth_date.isoformat())
                if state.authenticated:
                    return self._step_up(state, identity.verified, identity.customer_id)
                if identity.verified:
                    state.authenticated = True
                    state.auth_method = "birth_date"
                    state.customer_id = identity.customer_id
                    state.customer_name = identity.customer_name
                    state.phase = Phase.INTENT
                    return {"verified": True, "customer_name": identity.customer_name}
                state.auth_failures += 1
                if state.auth_failures >= MAX_AUTH_FAILURES:
                    state.phase = Phase.HANDOFF
                return {
                    "verified": False,
                    "remaining_attempts": MAX_AUTH_FAILURES - state.auth_failures,
                }
            case ToolName.VERIFY_VOICE, VerifyVoiceArgs():
                state.voice_attempted = True
                try:
                    identity = self.crm.verify_voice(args.phone, args.embedding, args.model)
                except CRMError as exc:
                    if exc.status_code != LOCKED_STATUS:
                        raise
                    return {"verified": False}  # kilitli numara: doğum tarihi de reddedilecek
                if identity.verified:
                    state.authenticated = True
                    state.auth_method = "voice"
                    state.auth_phone = args.phone
                    state.customer_id = identity.customer_id
                    state.customer_name = identity.customer_name
                    state.phase = Phase.INTENT
                    return {"verified": True, "customer_name": identity.customer_name}
                # Başarısız ses denemesi kimlik hakkından düşmez: doğum tarihine geçilir.
                # Sonuç ses izi olmamasıyla eşleşmemeyi ayırt etmez (bilgi sızdırmaz).
                return {"verified": False}
            case ToolName.ENROLL_VOICE, EnrollVoiceArgs():
                status = self.crm.enroll_voice(customer_id, args.embedding, args.model)
                state.voice_consent = False  # rıza tek kayıt içindir
                return {"enrolled": status.enrolled}
            case ToolName.GET_BILL, GetBillArgs():
                return self.crm.get_bill(customer_id, args.period)
            case ToolName.LIST_PACKAGES, _:
                current = self.crm.get_customer(customer_id).package_id
                return {"current_package_id": current, "packages": self.crm.list_packages()}
            case ToolName.SELECT_PACKAGE, SelectPackageArgs():
                packages = {p.id: p for p in self.crm.list_packages()}
                if args.package_id not in packages:
                    raise CRMError(422, "Geçersiz paket")
                if self.crm.get_customer(customer_id).package_id == args.package_id:
                    raise CRMError(409, "Müşteri zaten bu pakette")
                state.pending_package_id = args.package_id
                state.package_change_confirmed = False
                state.phase = Phase.CONFIRMATION
                return {
                    "selected_package": packages[args.package_id],
                    "awaiting_confirmation": True,
                }
            case ToolName.CHANGE_PACKAGE, ChangePackageArgs():
                change = self.crm.change_package(customer_id, args.package_id)
                state.pending_package_id = None
                state.package_change_confirmed = False
                state.phase = Phase.CLOSING
                return change
            case ToolName.CREATE_FAULT_TICKET, CreateFaultTicketArgs():
                ticket = self.crm.create_ticket(customer_id, args.category, args.description)
                state.phase = Phase.CLOSING
                return ticket
            case ToolName.TRANSFER_TO_AGENT, TransferToAgentArgs():
                state.phase = Phase.HANDOFF
                return {"transferred": True, "reason": args.reason}
        raise AssertionError(f"İşlenmeyen araç: {name}")

    @staticmethod
    def _step_up(state: ConversationState, verified: bool, customer_id: str | None) -> Any:
        """Doğrulanmış oturumda ek doğrulama: aynı müşteri olmalı; hata kimlik hakkından düşer."""
        if verified and customer_id == state.customer_id:
            state.step_up_verified = True
            return {"verified": True, "step_up": True}
        state.auth_failures += 1
        if state.auth_failures >= MAX_AUTH_FAILURES:
            state.phase = Phase.HANDOFF
        return {"verified": False, "remaining_attempts": MAX_AUTH_FAILURES - state.auth_failures}


def _redact(arguments: dict[str, Any]) -> dict[str, Any]:
    """Ses izi biyometrik veridir: araç günlüğüne yazılmaz."""
    return {
        k: f"<ses izi, {len(v)} boyut>" if k == "embedding" and isinstance(v, list) else v
        for k, v in arguments.items()
    }


def _to_json(value: Any) -> str:
    def default(obj: Any) -> Any:
        if isinstance(obj, BaseModel):
            return obj.model_dump(mode="json")
        return str(obj)

    return json.dumps(value, default=default, ensure_ascii=False)


def _error(name: ToolName, kind: str, detail: str) -> Message:
    return Message(
        role="tool",
        tool_name=name,
        is_error=True,
        content=json.dumps({"error": kind, "detail": detail}, ensure_ascii=False),
    )


def _short(exc: ValidationError) -> str:
    return "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
