"""THE GUARD starter API. No trained fraud or IDS model is implied here."""
from datetime import datetime
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field, model_validator

from fraud_detection.rules import Transaction, assess_transaction

app = FastAPI(
    title="THE GUARD API",
    description="India-focused cyber defense research API; fraud screening uses explicit rules, not a trained fraud model.",
    version="0.1.0",
)


class TransactionRequest(BaseModel):
    amount_inr: float = Field(gt=0, le=10_000_000)
    payer_id: str = Field(min_length=1, max_length=128)
    payee_id: str = Field(min_length=1, max_length=128)
    timestamp: datetime
    transactions_last_10m: int = Field(default=0, ge=0)
    is_new_payee: bool = False
    is_new_device: bool = False
    device_location_changed: bool = False
    account_age_days: int = Field(default=365, ge=0)

    @model_validator(mode="after")
    def validate_transaction(self):
        if not self.payer_id.strip() or not self.payee_id.strip():
            raise ValueError("payer_id and payee_id must contain non-whitespace characters")
        if self.payer_id.strip().lower() == self.payee_id.strip().lower():
            raise ValueError("payer_id and payee_id must differ")
        if self.timestamp.tzinfo is None:
            raise ValueError("timestamp must include a timezone")
        return self


class TransactionResponse(BaseModel):
    risk_score: int
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    decision: Literal["MONITOR", "REVIEW"]
    reasons: list[str]
    model_type: str
    warning: str = "Illustrative rules only; not calibrated or authorized for payment blocking."


@app.get("/health")
def health():
    return {"service": "THE GUARD", "status": "ok", "version": "0.1.0"}


@app.get("/readiness")
def readiness():
    return {
        "service": "THE GUARD",
        "fraud_rules": "available_research_only",
        "network_ml": "not_integrated",
        "production_ready": False,
    }


@app.post("/api/v1/fraud/assess", response_model=TransactionResponse)
def fraud_assess(request: TransactionRequest):
    decision = assess_transaction(Transaction(**request.model_dump()))
    return TransactionResponse(
        risk_score=decision.risk_score,
        severity=decision.severity,
        decision=decision.decision,
        reasons=list(decision.reasons),
        model_type=decision.model_type,
    )
