"""Transparent fraud-screening baseline; NOT a trained fraud model.

Thresholds are illustrative and must be calibrated using permissioned Indian
payment data before any production use. No payment authorization decisions.
"""
from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class Transaction:
    amount_inr: float
    payer_id: str
    payee_id: str
    timestamp: datetime
    transactions_last_10m: int = 0
    is_new_payee: bool = False
    is_new_device: bool = False
    device_location_changed: bool = False
    account_age_days: int = 365


@dataclass(frozen=True)
class Assessment:
    risk_score: int
    severity: str
    decision: str
    reasons: tuple[str, ...]
    model_type: str = "rules_baseline_v1"


def assess_transaction(transaction: Transaction) -> Assessment:
    """Return explainable review hints, not a probability of fraud."""
    if not (0 < transaction.amount_inr <= 10_000_000):
        raise ValueError("amount_inr must be between 0 and 10,000,000")
    if transaction.transactions_last_10m < 0:
        raise ValueError("transactions_last_10m cannot be negative")
    if transaction.account_age_days < 0:
        raise ValueError("account_age_days cannot be negative")
    if not transaction.payer_id.strip() or not transaction.payee_id.strip():
        raise ValueError("payer_id and payee_id are required")
    if transaction.payer_id.strip().lower() == transaction.payee_id.strip().lower():
        raise ValueError("payer_id and payee_id must differ")
    if transaction.timestamp.tzinfo is None:
        raise ValueError("timestamp must have timezone information")
    score = 0
    reasons: list[str] = []

    def add(weight: int, reason: str) -> None:
        nonlocal score
        score += weight
        reasons.append(reason)

    if transaction.amount_inr >= 100_000:
        add(22, "HIGH_AMOUNT")
    elif transaction.amount_inr >= 25_000:
        add(10, "ELEVATED_AMOUNT")
    if transaction.transactions_last_10m >= 10:
        add(35, "HIGH_VELOCITY")
    elif transaction.transactions_last_10m >= 5:
        add(18, "ELEVATED_VELOCITY")
    if transaction.is_new_payee:
        add(15, "NEW_PAYEE")
    if transaction.is_new_device:
        add(15, "NEW_DEVICE")
    if transaction.device_location_changed:
        add(12, "DEVICE_LOCATION_CHANGE")
    if transaction.account_age_days <= 7:
        add(15, "RECENT_ACCOUNT")
    elif transaction.account_age_days <= 30:
        add(7, "YOUNG_ACCOUNT")

    score = min(score, 100)
    severity = "CRITICAL" if score >= 75 else "HIGH" if score >= 50 else "MEDIUM" if score >= 25 else "LOW"
    decision = "REVIEW" if score >= 50 else "MONITOR"
    return Assessment(score, severity, decision, tuple(reasons))
