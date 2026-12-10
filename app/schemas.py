"""Pydantic request and response schemas for IE105 FastAPI service."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

TxType = Literal["TRANSFER", "CASH_OUT", "CASH_IN", "PAYMENT", "DEBIT"]
WireScope = Literal["domestic", "international", "not_wire"]
FiRole = Literal["originator", "intermediary", "beneficiary"]
ReviewStatus = Literal["pending", "confirmed_fraud", "false_positive", "escalated_str"]


class SingleTransactionRequest(BaseModel):
    """Unified transaction payload combining PaySim features and optional VN AML fields."""

    step: float = Field(..., ge=0, description="Giờ mô phỏng PaySim (1 step = 1 giờ)")
    type: TxType = Field(..., description="Loại giao dịch PaySim")
    amount: float = Field(..., ge=0, description="Số tiền giao dịch (PaySim)")
    nameOrig: str = Field(..., min_length=1, description="Tài khoản nguồn")
    nameDest: str = Field(..., min_length=1, description="Tài khoản đích")
    oldbalanceOrig: float = Field(..., ge=0, description="Số dư nguồn trước giao dịch")
    oldbalanceDest: float = Field(..., ge=0, description="Số dư đích trước giao dịch")

    # Optional Vietnamese regulatory / AML fields (kept None/NA if unknown)
    customer_id: str | None = Field(default=None, description="Mã khách hàng hợp nhất")
    timestamp: str | None = Field(default=None, description="ISO timestamp có múi giờ")
    amount_vnd: float | None = Field(default=None, ge=0, description="Giá trị quy đổi VND")
    amount_usd: float | None = Field(default=None, ge=0, description="Giá trị quy đổi USD")
    cash_eligible: bool | None = Field(default=None, description="Giao dịch tiền mặt/ngoại tệ tiền mặt")
    wire_scope: WireScope | None = Field(default=None, description="Phạm vi chuyển tiền điện tử")
    fi_role: FiRole | None = Field(default=None, description="Vai trò tổ chức tài chính")
    wire_exempt: bool | None = Field(default=None, description="Thuộc diện miễn theo Khoản 2, 5 Đ.9 TT27")
    verified_list_match: bool | None = Field(default=None, description="Trùng danh sách xác minh hợp lệ")
    kyc_inconsistent: bool | None = Field(default=None, description="Dấu hiệu KYC bất nhất")
    geography_risk_verified: bool | None = Field(default=None, description="Quốc gia rủi ro đã xác minh")

    # Inference options
    run_all_models: bool = Field(default=True, description="Chấm cả 8 mô hình hay chỉ 2 đại diện")
    commit_state: bool = Field(
        default=True,
        description="Lưu giao dịch vào state lịch sử 24h & đưa vào hàng đợi nếu có cảnh báo",
    )
    as_of: str | None = Field(default=None, description="Ngày phiên bản pháp lý (mặc định 2026-11-24)")


class QueueUpdateRequest(BaseModel):
    """Analyst triage decision for a flagged transaction in the review queue."""

    status: ReviewStatus
    analyst_note: str = Field(default="", max_length=1000)
