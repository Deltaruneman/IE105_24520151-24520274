"""Shared configuration, constants, and data contracts for IE105."""

from pathlib import Path

SEED = 42

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ARTIFACTS_DIR = BASE_DIR / "artifacts_vn_8models"
DEFAULT_DB_PATH = BASE_DIR / "data" / "ie105_app.db"
DEFAULT_BATCH_DIR = BASE_DIR / "data" / "batches"

PAYSIM_TYPES = ("TRANSFER", "CASH_OUT", "CASH_IN", "PAYMENT", "DEBIT")

REQUIRED_PAYSIM_COLUMNS = (
    "step",
    "type",
    "amount",
    "nameOrig",
    "nameDest",
    "oldbalanceOrig",
    "oldbalanceDest",
)

FORBIDDEN_COLUMNS = frozenset(
    {"isFraud", "isFlaggedFraud", "newbalanceOrig", "newbalanceOrg", "newbalanceDest"}
)

FEATURE_COLUMNS = (
    "log_amount",
    "log_oldbalanceOrig",
    "log_oldbalanceDest",
    "amount_to_balance",
    "history_count",
    "amount_to_history",
    "cold_start",
    "tx_count_24h_prior",
    "log_sum_24h_prior",
    "fan_in_24h_prior",
    "fan_out_24h_prior",
    "log_inflow_24h_prior",
    "prospective_outflow_to_inflow",
    "has_prior_inflow",
    "balance_to_prior_inflow",
    "type_TRANSFER",
    "type_CASH_OUT",
    "type_CASH_IN",
    "type_PAYMENT",
    "type_DEBIT",
)

CONFIG = {
    "legal_as_of": "2026-11-24",
    "legal_min_date": "2025-11-01",
    "legal_cutoff_date": "2026-12-01",
    "cash_daily_vnd": 400_000_000,
    "domestic_wire_vnd": 500_000_000,
    "international_wire_usd": 1_000,
    # Technical policy parameters (illustrative, NOT statutory thresholds).
    "window_hours": 24,
    "near_fraction": 0.8,
    "structuring_min_count": 3,
    "fan_in_min": 5,
    "passthrough_ratio": 0.9,
    "low_balance_ratio": 0.1,
    "validation_alert_budget": 0.02,
    "lof_max_train_rows": 5_000,
}
