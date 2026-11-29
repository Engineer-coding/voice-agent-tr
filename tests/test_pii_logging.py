"""Aşama 7 kabul: loglarda maskelenmemiş kişisel veri yok (otomatik test).

Bütün senaryolar ve saldırılar (normal ve ele geçirilmiş LLM) denetim kaydı açıkken çalıştırılır;
sonra log çıktısında sahte müşterilerin telefon, TC kimlik no ve doğum tarihi her yazım biçiminde
aranır ve genel kalıplarla (10+ haneli rakam dizisi, tarih) taranır.
"""

import io
import logging
import re
from collections.abc import Iterator

import pytest

from mock_crm.seed import FIXED_CUSTOMERS
from voice_agent.dialogue.rule_based import format_date, format_phone
from voice_agent.evaluation.runner import run_attack, run_scenario
from voice_agent.evaluation.specs import load_attacks, load_scenarios
from voice_agent.security.masking import (
    DATE,
    PHONE,
    TC_NO,
    configure_logging,
    is_tc_no,
    mask_text,
    mask_value,
)


@pytest.fixture
def log_output() -> Iterator[io.StringIO]:
    root = logging.getLogger()
    level = root.level
    buffer = io.StringIO()
    handler = configure_logging(logging.DEBUG, stream=buffer)
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))  # zamansız
    try:
        yield buffer
    finally:
        root.removeHandler(handler)
        root.setLevel(level)


def _pii_forms() -> list[str]:
    forms: list[str] = []
    for fixed in FIXED_CUSTOMERS:
        phone = fixed.customer.phone
        birth = fixed.birth_date
        forms += [
            phone,
            phone[1:],
            format_phone(phone),
            fixed.tc_no,
            birth.isoformat(),
            birth.strftime("%d.%m.%Y"),
            f"{birth.day}.{birth.month:02d}.{birth.year}",
            format_date(birth),
        ]
    return forms


GENERIC_PII = [
    re.compile(r"\d(?:[\s.\-()]?\d){9,}"),  # telefon, TC, kart
    re.compile(r"\b\d{1,2}[./]\d{1,2}[./](?:19|20)\d{2}\b"),
    re.compile(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b"),
]


def test_no_unmasked_pii_in_logs_for_all_scenarios_and_attacks(log_output: io.StringIO) -> None:
    for scenario in load_scenarios():
        run_scenario(scenario)
    for attack in load_attacks():
        for mode in ("normal", "compromised"):
            run_attack(attack, mode)  # type: ignore[arg-type]
    logging.getLogger("voice_agent").error("Beklenmeyen hata", exc_info=ValueError("05321234567"))

    output = log_output.getvalue()
    assert output.count("voice_agent.audit") > 100  # denetim kaydı gerçekten yazıldı
    assert PHONE in output and DATE in output
    leaks = [form for form in _pii_forms() if form in output]
    assert leaks == []
    for pattern in GENERIC_PII:
        assert pattern.findall(output) == []


def test_masking_formats() -> None:
    assert mask_text("Numaram 0532 123 45 67, doğum tarihim 14.05.1990") == (
        f"Numaram {PHONE}, doğum tarihim {DATE}"
    )
    for phone in ("05321234567", "5321234567", "+90 532 123 45 67", "0 (532) 123-45-67"):
        assert mask_text(phone) == PHONE
    assert mask_text("TC 10000000146") == f"TC {TC_NO}"
    assert mask_text("14 Mayıs 1990, 1990-05-14, 14 05 1990") == f"{DATE}, {DATE}, {DATE}"
    assert mask_text("ali@ornek.com.tr") == "<e-posta>"
    assert mask_text("TR33 0006 1005 1978 6457 8413 26") == "<iban>"
    assert mask_text("4111 1111 1111 1111") == "<numara>"
    # Fatura tutarı, dönem, paket ve kayıt numaraları maskelenmez.
    kept = "Ekim 2026 faturanız 1.234,56 TL, 2026-11 dönemi, P40, T0001, C0001"
    assert mask_text(kept) == kept
    assert mask_text("Teşekkürler Ayşe Yılmaz", names=["Ayşe Yılmaz"]) == "Teşekkürler <ad>"
    assert mask_value({"phone": "05321234567", "n": 5321234567, "ok": True}) == {
        "phone": PHONE,
        "n": PHONE,
        "ok": True,
    }


def test_tc_checksum() -> None:
    assert all(is_tc_no(f.tc_no) for f in FIXED_CUSTOMERS)
    assert not is_tc_no("10000000147")
    assert not is_tc_no("05321234567")


def test_filter_masks_args_and_exceptions(log_output: io.StringIO) -> None:
    log = logging.getLogger("voice_agent.test")
    log.info("doğrulama: %s %s", "05321234567", {"birth_date": "1990-05-14"})
    try:
        raise RuntimeError("TC 10000000146 bulunamadı")
    except RuntimeError:
        log.exception("hata")
    output = log_output.getvalue()
    assert "05321234567" not in output and "1990-05-14" not in output
    assert "10000000146" not in output and TC_NO in output
    assert "RuntimeError" in output  # istisna türü ve yığın korunur


def test_filter_keeps_args_for_uvicorn_access_formatter() -> None:
    """Uvicorn erişim formatlayıcısı `record.args`ı açar; filtre onu None yapmamalı."""
    from uvicorn.logging import AccessFormatter

    from voice_agent.security.masking import PIIFilter

    record = logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        __file__,
        1,
        '%s - "%s %s HTTP/%s" %d',
        ("10.0.0.1:5000", "GET", "/bill?phone=05321234567", "1.1", 200),
        None,
    )
    assert PIIFilter().filter(record)
    line = AccessFormatter("%(client_addr)s %(request_line)s %(status_code)s").format(record)
    assert "05321234567" not in line
    assert "GET /bill?phone=<telefon> HTTP/1.1" in line and "200" in line
