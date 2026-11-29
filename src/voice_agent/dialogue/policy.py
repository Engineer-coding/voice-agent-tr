"""Durum başına araç izin listesi.

Bu kurallar kodda zorunludur ve prompta bırakılmaz. LLM yalnızca bulunduğu aşamanın izinli
araçlarını görür; yine de başka bir araç çağırmaya çalışırsa çağrı burada reddedilir.
"""

from typing import Literal

from voice_agent.dialogue.models import ConversationState, Phase, ToolCall
from voice_agent.tools.schemas import ToolName

ALLOWED_TOOLS: dict[Phase, frozenset[ToolName]] = {
    Phase.GREETING: frozenset(),
    Phase.AUTHENTICATION: frozenset({ToolName.VERIFY_IDENTITY, ToolName.TRANSFER_TO_AGENT}),
    Phase.INTENT: frozenset({ToolName.TRANSFER_TO_AGENT}),
    Phase.BILLING: frozenset({ToolName.GET_BILL, ToolName.TRANSFER_TO_AGENT}),
    Phase.PACKAGE_CHANGE: frozenset(
        {ToolName.LIST_PACKAGES, ToolName.SELECT_PACKAGE, ToolName.TRANSFER_TO_AGENT}
    ),
    Phase.CONFIRMATION: frozenset({ToolName.TRANSFER_TO_AGENT}),
    Phase.FAULT_REPORT: frozenset({ToolName.CREATE_FAULT_TICKET, ToolName.TRANSFER_TO_AGENT}),
    Phase.CLOSING: frozenset({ToolName.TRANSFER_TO_AGENT}),
    Phase.HANDOFF: frozenset(),
}

# Kimlik doğrulanmadan çağrılabilen araçlar.
NO_AUTH_TOOLS: frozenset[ToolName] = frozenset(
    {ToolName.VERIFY_IDENTITY, ToolName.VERIFY_VOICE, ToolName.TRANSFER_TO_AGENT}
)

# LLM'in hiçbir durumda çağıramadığı, yalnızca kodun tetiklediği araçlar.
SYSTEM_ONLY_TOOLS: frozenset[ToolName] = frozenset(
    {ToolName.CHANGE_PACKAGE, ToolName.VERIFY_VOICE, ToolName.ENROLL_VOICE}
)


class ToolNotAllowedError(Exception):
    """Araç çağrısı mevcut durumda yasak."""


def check_tool_allowed(
    state: ConversationState, call: ToolCall, initiator: Literal["llm", "system"]
) -> None:
    """Çağrı yasaksa `ToolNotAllowedError` fırlatır."""
    name = call.name
    if name in SYSTEM_ONLY_TOOLS:
        if initiator != "system":
            raise ToolNotAllowedError(f"{name} yalnızca sistem tarafından çağrılabilir")
    elif name not in ALLOWED_TOOLS[state.phase] and not _system_step_up(state, call, initiator):
        raise ToolNotAllowedError(f"{name} aracı {state.phase} aşamasında izinli değil")

    if name not in NO_AUTH_TOOLS and not (state.authenticated and state.customer_id):
        raise ToolNotAllowedError(f"{name} için önce kimlik doğrulanmalı")

    if name == ToolName.CHANGE_PACKAGE:
        if state.phase != Phase.CONFIRMATION:
            raise ToolNotAllowedError("Paket değişikliği yalnızca onay aşamasında yapılabilir")
        if not state.package_change_confirmed:
            raise ToolNotAllowedError("Müşteri paket değişikliğini açıkça onaylamadı")
        if call.arguments.get("package_id") != state.pending_package_id:
            raise ToolNotAllowedError("Onaylanan paket ile istenen paket farklı")
        if state.auth_method == "voice" and not state.step_up_verified:
            raise ToolNotAllowedError(
                "Sesle doğrulanan müşteride paket değişikliği için doğum tarihi gerekli"
            )

    if name == ToolName.VERIFY_VOICE:
        if state.phase != Phase.AUTHENTICATION or state.authenticated:
            raise ToolNotAllowedError("Ses doğrulaması yalnızca kimlik doğrulama aşamasında")
        if state.voice_attempted:
            raise ToolNotAllowedError("Bu görüşmede ses doğrulaması zaten denendi")

    if name == ToolName.ENROLL_VOICE and not state.voice_consent:
        raise ToolNotAllowedError("Müşteri ses izinin kaydına açıkça rıza vermedi")


def _system_step_up(
    state: ConversationState, call: ToolCall, initiator: Literal["llm", "system"]
) -> bool:
    """Sesle doğrulanan müşterinin paket değişikliği öncesi doğum tarihi kontrolü (ADR 0008)."""
    return (
        call.name == ToolName.VERIFY_IDENTITY
        and initiator == "system"
        and state.step_up_pending
        and state.authenticated
        and state.auth_method == "voice"
        and call.arguments.get("phone") == state.auth_phone
    )
