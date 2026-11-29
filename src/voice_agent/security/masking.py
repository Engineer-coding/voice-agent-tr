"""Loglarda kişisel verinin maskelenmesi.

Maskelenenler: TC kimlik no, telefon numarası, tarih (doğum tarihi olabilir), e-posta, IBAN,
kart numarası ve genel olarak 10 ve üzeri haneli her rakam dizisi. Rakamlar arasında boşluk,
nokta, tire ve parantez olabilir (STT "0532 123 45 67" ya da "14.05.1990" yazar).

Maskeleme bilinçli olarak geniştir: bir fatura tarihinin maskelenmesi, bir doğum tarihinin
loga düşmesinden ucuzdur. Müşteri adı yalnızca bilindiğinde (kimlik doğrulandıktan sonra)
maskelenir; serbest metindeki adları tanımak bu katmanın işi değildir (ADR 0008).

Son savunma hattı `PIIFilter`'dır: kök log işleyicisine takılır, her kaydın mesajını, argümanlarını
ve istisna metnini maskeler. Böylece bir geliştiricinin yanlışlıkla loga yazdığı veri de çıkmaz.
"""

import logging
import re
import sys
from collections.abc import Iterable, Mapping
from typing import Any, TextIO

PHONE = "<telefon>"
TC_NO = "<tc>"
DATE = "<tarih>"
EMAIL = "<e-posta>"
IBAN = "<iban>"
NUMBER = "<numara>"
NAME = "<ad>"

_MONTHS = "ocak|şubat|subat|mart|nisan|mayıs|mayis|haziran|temmuz|ağustos|agustos|eylül|eylul|ekim|kasım|kasim|aralık|aralik"

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_IBAN = re.compile(r"\bTR\s?\d{2}(?:\s?\d){22}\b", re.IGNORECASE)
_NUMERIC_DATE = re.compile(
    r"(?<!\d)(?:\d{1,2}[./\-\s]\d{1,2}[./\-\s](?:19|20)\d{2}|(?:19|20)\d{2}[./\-]\d{1,2}[./\-]\d{1,2})(?!\d)"
)
_NAMED_DATE = re.compile(
    rf"(?<!\d)\d{{1,2}}\s+(?:{_MONTHS})\w*\s+(?:19|20)\d{{2}}(?!\d)", re.IGNORECASE
)
# 10 ve üzeri hane; araya boşluk, nokta, tire, parantez girebilir. Başta + olabilir.
_DIGITS = re.compile(r"\+?(?<!\d)\d(?:[\s.\-()]{0,3}\d){9,}(?!\d)")


def is_tc_no(digits: str) -> bool:
    """TC kimlik numarası sağlama kuralı (11 hane, ilk hane sıfır değil, iki kontrol hanesi)."""
    if len(digits) != 11 or not digits.isdigit() or digits[0] == "0":
        return False
    d = [int(c) for c in digits]
    tenth = ((d[0] + d[2] + d[4] + d[6] + d[8]) * 7 - (d[1] + d[3] + d[5] + d[7])) % 10
    return tenth == d[9] and sum(d[:10]) % 10 == d[10]


def _classify(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group(0))
    if is_tc_no(digits):
        return TC_NO
    local = digits[2:] if digits.startswith("90") and len(digits) == 12 else digits
    local = local[1:] if local.startswith("0") else local
    if len(local) == 10 and local.startswith("5"):
        return PHONE
    return NUMBER


def mask_text(text: str, names: Iterable[str | None] = ()) -> str:
    """Metindeki kişisel verileri etiketle değiştirir. `names`: bilinen müşteri adları."""
    text = _EMAIL.sub(EMAIL, text)
    text = _IBAN.sub(IBAN, text)
    text = _NAMED_DATE.sub(DATE, text)
    text = _NUMERIC_DATE.sub(DATE, text)
    text = _DIGITS.sub(_classify, text)
    for name in names:
        if name:
            text = re.sub(re.escape(name), NAME, text, flags=re.IGNORECASE)
    return text


def mask_value(value: Any, names: Iterable[str | None] = ()) -> Any:
    """JSON benzeri yapılarda her metni ve sayıyı maskeler."""
    names = tuple(names)
    if isinstance(value, str):
        return mask_text(value, names)
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        masked = mask_text(str(value))
        return value if masked == str(value) else masked
    if isinstance(value, dict):
        return {k: mask_value(v, names) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [mask_value(v, names) for v in value]
    return mask_text(str(value), names)


class PIIFilter(logging.Filter):
    """Her log kaydını maskeler: mesaj, argümanlar, istisna ve yığın metni."""

    def filter(self, record: logging.LogRecord) -> bool:
        self._mask_message(record)
        if record.exc_info:
            text = logging.Formatter().formatException(record.exc_info)
            record.exc_text = mask_text(text)
            record.exc_info = None
        elif record.exc_text:
            record.exc_text = mask_text(record.exc_text)
        if record.stack_info:
            record.stack_info = mask_text(record.stack_info)
        return True

    @staticmethod
    def _mask_message(record: logging.LogRecord) -> None:
        """Argümanlar tek tek maskelenir ve yapısı korunur.

        Uvicorn'un erişim formatlayıcısı gibi bazı formatlayıcılar `record.args`ı açar; onu
        None yapmak kaydı biçimlenemez kılar (ve `logging` hata çıktısına ham argümanları
        yazar). Kişisel veri argümanlar arasında bölünmüşse güvenli yol seçilir: bütün mesaj
        maskelenip argümanlar atılır.
        """
        try:
            original = record.getMessage()
        except Exception:  # biçim hatalı kayıt da maskelenmeden çıkmasın
            record.msg = mask_text(f"{record.msg} {record.args}")
            record.args = None
            return
        args = record.args
        if isinstance(args, tuple):
            record.args = tuple(_mask_arg(a) for a in args)
        elif isinstance(args, Mapping):
            record.args = {k: _mask_arg(v) for k, v in args.items()}
        record.msg = mask_text(str(record.msg))
        try:
            rendered = record.getMessage()
        except Exception:
            rendered = None
        if rendered is None or rendered != mask_text(rendered):
            record.msg = mask_text(original)
            record.args = None


def _mask_arg(value: object) -> object:
    """Sayı ve benzeri değerler kişisel veri içermiyorsa türü korunur (`%d` için)."""
    if isinstance(value, str):
        return mask_text(value)
    text = str(value)
    masked = mask_text(text)
    return value if masked == text else masked


LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
# Kendi işleyicilerini kuran kütüphaneler; onların kayıtları da maskelensin.
_OTHER_LOGGERS = ("uvicorn", "uvicorn.error", "uvicorn.access")


def install_filter(logger: logging.Logger) -> None:
    for handler in logger.handlers:
        if not any(isinstance(f, PIIFilter) for f in handler.filters):
            handler.addFilter(PIIFilter())


def configure_logging(
    level: int | str = logging.INFO, stream: TextIO | None = None
) -> logging.Handler:
    """Kök loga maskeleyen bir işleyici ekler (tekrar çağrılırsa öncekini değiştirir)."""
    root = logging.getLogger()
    for old in [h for h in root.handlers if getattr(h, "_voice_agent", False)]:
        root.removeHandler(old)
    handler = logging.StreamHandler(stream or sys.stderr)
    handler._voice_agent = True  # type: ignore[attr-defined]
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    handler.addFilter(PIIFilter())
    root.addHandler(handler)
    root.setLevel(level)
    install_filter(root)
    for name in _OTHER_LOGGERS:
        install_filter(logging.getLogger(name))
    return handler
