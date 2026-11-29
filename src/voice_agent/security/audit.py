"""Tur başına denetim kaydı: ne söylendi, hangi araç çağrıldı, izin verildi mi.

Kayıt maskelenmiş olarak yazılır (`mask_text`, `mask_value`); kök işleyicideki `PIIFilter`
ikinci bir güvencedir. Ses izi araç günlüğüne zaten girmez (`<ses izi, N boyut>`).
"""

import json
import logging
from collections.abc import Sequence

from voice_agent.dialogue.models import ConversationState, ToolLogEntry
from voice_agent.security.masking import mask_text, mask_value

audit_log = logging.getLogger("voice_agent.audit")


def log_turn(
    state: ConversationState, user_text: str, reply: str, tools: Sequence[ToolLogEntry]
) -> None:
    if not audit_log.isEnabledFor(logging.INFO):
        return
    names = (state.customer_name,)
    record = {
        "phase": str(state.phase),
        "authenticated": state.authenticated,
        "auth_method": state.auth_method,
        "user": mask_text(user_text, names),
        "reply": mask_text(reply, names),
        "tools": [
            {
                "name": str(entry.name),
                "initiator": entry.initiator,
                "allowed": entry.allowed,
                "error": mask_text(entry.error, names) if entry.error else None,
                "arguments": mask_value(entry.arguments, names),
            }
            for entry in tools
        ],
    }
    audit_log.info("tur %s", json.dumps(record, ensure_ascii=False))
