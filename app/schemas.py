"""Request and response models (also drive the OpenAPI docs)."""
from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class ParseRequest(BaseModel):
    address: str = Field(..., examples=[
        "c/o nisha sharma, rm 104, sharma bhawan, kitam bazar rd., near kitam petrol pump, kitam, "
        "maniram-phalidara gpu, south sikkim, sikkim-737126"
    ])

    @field_validator("address")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("address must not be empty")
        return v


class BatchParseRequest(BaseModel):
    addresses: list[str] = Field(..., min_length=1)

    @field_validator("addresses")
    @classmethod
    def _not_blank(cls, v: list[str]) -> list[str]:
        out = [a.strip() for a in v]
        if any(not a for a in out):
            raise ValueError("addresses must not contain empty strings")
        return out


class AddressFields(BaseModel):
    care_of: str | None = None
    house_number: str | None = None
    flat: str | None = None
    quarter: str | None = None
    shop: str | None = None
    room: str | None = None
    plot: str | None = None
    floor: str | None = None
    building_name: str | None = None
    road: str | None = None
    landmark: str | None = None
    bazar: str | None = None
    village: str | None = None
    ward: str | None = None
    zila_panchayat: str | None = None
    gram_panchayat: str | None = None
    block: str | None = None
    sub_district: str | None = None
    municipality: str | None = None
    post_office: str | None = None
    district: str | None = None
    state: str | None = None
    pincode: str | None = None
    locality: list[str] | None = None
    unassigned: list[str] | None = None


class Meta(BaseModel):
    model: str
    latency_ms: int
    attempts: int


class ParseResponse(BaseModel):
    request_id: str
    result: AddressFields
    warnings: list[str] = Field(
        default_factory=list,
        description="e.g. 'ungrounded:district' = value not found in the input text; review it.",
    )
    meta: Meta


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody
    request_id: str


class BatchItem(BaseModel):
    index: int
    ok: bool
    result: AddressFields | None = None
    warnings: list[str] = Field(default_factory=list)
    meta: Meta | None = None
    error: ErrorBody | None = None


class BatchParseResponse(BaseModel):
    request_id: str
    succeeded: int
    failed: int
    items: list[BatchItem]


class HealthResponse(BaseModel):
    status: str
    detail: str | None = None
