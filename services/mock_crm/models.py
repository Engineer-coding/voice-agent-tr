"""Sahte CRM'in API modelleri."""

from datetime import date, datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field

PHONE_PATTERN = r"^05\d{9}$"
PERIOD_PATTERN = r"^\d{4}-\d{2}$"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Package(StrictModel):
    id: str
    name: str
    data_gb: int
    minutes: int
    monthly_fee: Decimal


class Customer(StrictModel):
    id: str
    name: str
    phone: str
    package_id: str


class BillItem(StrictModel):
    description: str
    amount: Decimal


class Bill(StrictModel):
    customer_id: str
    period: str = Field(pattern=PERIOD_PATTERN)
    total: Decimal
    items: list[BillItem]


class IdentityRequest(StrictModel):
    phone: str = Field(pattern=PHONE_PATTERN)
    birth_date: date


class IdentityResponse(StrictModel):
    verified: bool
    customer_id: str | None = None
    customer_name: str | None = None


class PackageChangeRequest(StrictModel):
    package_id: str


class PackageChangeResponse(StrictModel):
    customer_id: str
    old_package_id: str
    new_package_id: str
    effective_date: date


class TicketRequest(StrictModel):
    category: str
    description: str = Field(min_length=3, max_length=1000)


class Ticket(StrictModel):
    id: str
    customer_id: str
    category: str
    description: str
    status: str
    created_at: datetime


# --- Ses izi (Aşama 6) ---
# Ses izi biyometrik veridir (KVKK özel nitelikli kişisel veri): yalnızca müşterinin açık rızasıyla
# kaydedilir, ham ses değil yalnızca gömme vektörü saklanır ve CRM dışına çıkmaz.

Embedding = list[float]


class VoiceEnrollRequest(StrictModel):
    embedding: Embedding = Field(min_length=64, max_length=1024)
    model: str = Field(min_length=1, max_length=100)


class VoiceprintStatus(StrictModel):
    enrolled: bool
    model: str | None = None
    consented_at: datetime | None = None


class VoiceVerifyRequest(StrictModel):
    phone: str = Field(pattern=PHONE_PATTERN)
    embedding: Embedding = Field(min_length=64, max_length=1024)
    model: str = Field(min_length=1, max_length=100)


class VoiceVerifyResponse(StrictModel):
    verified: bool
    customer_id: str | None = None
    customer_name: str | None = None
