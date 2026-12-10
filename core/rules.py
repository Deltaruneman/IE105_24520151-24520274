"""Vectorized Vietnamese regulatory reporting & AML technical review rules.

Preserves strict NA semantics: missing or unverified inputs stay pd.NA and
are never coerced to False.
"""

from __future__ import annotations

from collections import deque
from typing import Mapping

import numpy as np
import pandas as pd

from core.config import CONFIG

_TRUE_STRINGS = {"true", "1", "yes", "y"}
_FALSE_STRINGS = {"false", "0", "no", "n"}


def to_nullable_bool(series: pd.Series) -> pd.Series:
    """Convert heterogeneous boolean-like values into pandas nullable boolean."""
    if pd.api.types.is_bool_dtype(series.dtype) or str(series.dtype) == "boolean":
        return series.astype("boolean")

    def _convert(val):
        if pd.isna(val):
            return pd.NA
        if isinstance(val, (bool, np.bool_)):
            return bool(val)
        if isinstance(val, (int, float, np.integer, np.floating)):
            if val == 1:
                return True
            if val == 0:
                return False
            return pd.NA
        text = str(val).strip().lower()
        if text in _TRUE_STRINGS:
            return True
        if text in _FALSE_STRINGS:
            return False
        return pd.NA

    return pd.Series((_convert(v) for v in series), index=series.index, dtype="boolean")


def validate_legal_as_of(as_of: str, config: Mapping = CONFIG) -> pd.Timestamp:
    """Ensure rule version date falls inside the reviewed legal window."""
    date = pd.Timestamp(as_of)
    min_date = pd.Timestamp(config["legal_min_date"])
    cutoff = pd.Timestamp(config["legal_cutoff_date"])
    if not min_date <= date < cutoff:
        raise ValueError(
            "Ngoài phiên bản pháp lý đã rà soát "
            f"[{config['legal_min_date']}, {config['legal_cutoff_date']}): cần cập nhật quy tắc."
        )
    return date


def reporting_candidates(
    tx: pd.DataFrame,
    as_of: str = CONFIG["legal_as_of"],
    config: Mapping = CONFIG,
) -> pd.DataFrame:
    """Identify threshold-based reporting candidates (vectorized).

    Independent output #1:
    - cash_daily_report_candidate: Luật 14/2022/QH15 & QĐ 11/2023/QĐ-TTg (>= 400M VND/day)
    - wire_report_candidate: Thông tư 27/2025/TT-NHNN (>= 500M VND domestic / >= 1,000 USD intl)
    """
    date = validate_legal_as_of(as_of, config)
    out = pd.DataFrame(index=tx.index)
    for col in ("cash_daily_report_candidate", "wire_report_candidate"):
        out[col] = pd.Series(pd.NA, index=tx.index, dtype="boolean")

    if len(tx) == 0:
        return out

    x = tx.copy()
    min_day = pd.Timestamp(config["legal_min_date"], tz="Asia/Ho_Chi_Minh")
    max_day = pd.Timestamp(date.date(), tz="Asia/Ho_Chi_Minh")

    # 1. Daily cash threshold (>= 400M VND)
    cash_needed = {"customer_id", "timestamp", "amount_vnd", "cash_eligible"}
    if cash_needed <= set(x.columns):
        ts = pd.to_datetime(x["timestamp"], utc=True, errors="coerce").dt.tz_convert(
            "Asia/Ho_Chi_Minh"
        )
        day = ts.dt.normalize()
        cash_eligible = to_nullable_bool(x["cash_eligible"])
        amount_vnd = pd.to_numeric(x["amount_vnd"], errors="coerce")
        cust = x["customer_id"].replace("", pd.NA)

        supported = ts.notna() & day.ge(min_day) & day.le(max_day)
        known = (
            cust.notna()
            & supported
            & cash_eligible.notna()
            & amount_vnd.notna()
            & amount_vnd.ge(0)
        )
        is_cash = cash_eligible.eq(True).fillna(False)
        cash_amount = amount_vnd.where(is_cash, 0.0).fillna(0.0)

        # Any incomplete row invalidates conclusion for that (customer, day)
        complete = known.groupby([cust, day], dropna=False).transform("all")
        daily_sum = cash_amount.groupby([cust, day], dropna=False).transform("sum")
        conclusive = known & complete
        out.loc[conclusive, "cash_daily_report_candidate"] = (
            is_cash & daily_sum.ge(config["cash_daily_vnd"])
        )[conclusive]

    # 2. Electronic wire threshold (vectorized, no iterrows)
    wire_needed = {"timestamp", "wire_scope", "fi_role", "wire_exempt", "amount_vnd", "amount_usd"}
    if wire_needed <= set(x.columns):
        ts_wire = pd.to_datetime(x["timestamp"], utc=True, errors="coerce")
        ts_vn = ts_wire.dt.tz_convert("Asia/Ho_Chi_Minh")
        wire_day = ts_vn.dt.normalize()
        supported_wire = ts_vn.notna() & wire_day.ge(min_day) & wire_day.le(max_day)

        scope = x["wire_scope"].astype("string").str.strip()
        fi_role = x["fi_role"].astype("string").str.strip()
        wire_exempt = to_nullable_bool(x["wire_exempt"])
        amt_vnd = pd.to_numeric(x["amount_vnd"], errors="coerce")
        amt_usd = pd.to_numeric(x["amount_usd"], errors="coerce")

        not_wire = supported_wire & scope.eq("not_wire").fillna(False)
        out.loc[not_wire, "wire_report_candidate"] = False

        in_scope = supported_wire & scope.isin(["domestic", "international"]).fillna(False)
        is_intermediary_or_exempt = in_scope & (
            fi_role.eq("intermediary").fillna(False) | wire_exempt.eq(True).fillna(False)
        )
        out.loc[is_intermediary_or_exempt, "wire_report_candidate"] = False

        eligible_party = (
            in_scope
            & ~is_intermediary_or_exempt
            & fi_role.isin(["originator", "beneficiary"]).fillna(False)
            & wire_exempt.eq(False).fillna(False)
        )

        dom_mask = eligible_party & scope.eq("domestic").fillna(False) & amt_vnd.ge(0).fillna(False)
        out.loc[dom_mask, "wire_report_candidate"] = (
            amt_vnd[dom_mask] >= config["domestic_wire_vnd"]
        )

        intl_mask = (
            eligible_party & scope.eq("international").fillna(False) & amt_usd.ge(0).fillna(False)
        )
        out.loc[intl_mask, "wire_report_candidate"] = (
            amt_usd[intl_mask] >= config["international_wire_usd"]
        )

    return out


def aml_review_flags(tx: pd.DataFrame, config: Mapping = CONFIG) -> pd.DataFrame:
    """Compute technical AML review flags; missing inputs remain pd.NA."""
    out = pd.DataFrame(index=tx.index)
    columns = (
        "structuring_review",
        "near_threshold_review",
        "verified_list_review",
        "kyc_review",
        "geography_review",
    )
    for col in columns:
        out[col] = pd.Series(pd.NA, index=tx.index, dtype="boolean")

    if len(tx) == 0:
        return out

    # Verified external flags (must come from effective-dated sources, never synthetic)
    for source, dest in (
        ("verified_list_match", "verified_list_review"),
        ("kyc_inconsistent", "kyc_review"),
        ("geography_risk_verified", "geography_review"),
    ):
        if source in tx.columns:
            out[dest] = to_nullable_bool(tx[source])

    needed = {"customer_id", "timestamp", "cash_eligible", "amount_vnd"}
    if not needed <= set(tx.columns):
        return out

    ts = pd.to_datetime(tx["timestamp"], utc=True, errors="coerce")
    cash_eligible = to_nullable_bool(tx["cash_eligible"])
    amount_vnd = pd.to_numeric(tx["amount_vnd"], errors="coerce")
    cust = tx["customer_id"].replace("", pd.NA)

    known = (
        cust.notna()
        & ts.notna()
        & cash_eligible.eq(True).fillna(False)
        & amount_vnd.notna()
        & amount_vnd.ge(0)
    )
    if not known.any():
        return out

    work = pd.DataFrame(
        {
            "_cust": cust[known],
            "_ts": ts[known],
            "_amt": amount_vnd[known].astype(float),
        },
        index=tx.index[known],
    )

    window = pd.Timedelta(hours=config["window_hours"])
    threshold = float(config["cash_daily_vnd"])
    near_floor = float(config["near_fraction"]) * threshold
    min_count = int(config["structuring_min_count"])

    structuring_vals = {}
    near_vals = {}

    for _, group in work.groupby("_cust", sort=False):
        q: deque[tuple[pd.Timestamp, float]] = deque()
        for moment, batch in group.sort_values("_ts", kind="stable").groupby("_ts", sort=True):
            cutoff = moment - window
            while q and q[0][0] < cutoff:
                q.popleft()
            prior_small = [amt for _, amt in q if 0 < amt < threshold]
            prior_near = [amt for amt in prior_small if amt >= near_floor]
            prior_small_count = len(prior_small)
            prior_small_sum = sum(prior_small)
            prior_near_count = len(prior_near)

            for idx, amt in zip(batch.index, batch["_amt"]):
                is_small = 0 < amt < threshold
                structuring_vals[idx] = bool(
                    is_small
                    and (prior_small_count + 1) >= min_count
                    and (prior_small_sum + amt) >= threshold
                )
                near_vals[idx] = bool(
                    is_small
                    and amt >= near_floor
                    and (prior_near_count + 1) >= min_count
                )
            for amt in batch["_amt"]:
                q.append((moment, float(amt)))

    if structuring_vals:
        idx_list = list(structuring_vals.keys())
        out.loc[idx_list, "structuring_review"] = pd.Series(
            [structuring_vals[i] for i in idx_list], index=idx_list, dtype="boolean"
        )
        out.loc[idx_list, "near_threshold_review"] = pd.Series(
            [near_vals[i] for i in idx_list], index=idx_list, dtype="boolean"
        )

    return out


def passthrough_flags(features: pd.DataFrame, config: Mapping = CONFIG) -> pd.Series:
    """Vectorized pass-through / mule indicator computed strictly from causal features."""
    if len(features) == 0:
        return pd.Series(dtype="boolean")
    return (
        features["has_prior_inflow"].eq(1)
        & features["fan_in_24h_prior"].ge(config["fan_in_min"])
        & features["prospective_outflow_to_inflow"].ge(config["passthrough_ratio"])
        & features["balance_to_prior_inflow"].le(config["low_balance_ratio"])
    )
