"""Causal feature engineering shared between batch training and online serving."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from core.config import CONFIG, FEATURE_COLUMNS, PAYSIM_TYPES, REQUIRED_PAYSIM_COLUMNS


def compute_row_features(
    amount: float,
    oldbalance_orig: float,
    oldbalance_dest: float,
    tx_type: str,
    outgoing_window: Iterable[tuple[float, float, str]],
    incoming_window: Iterable[tuple[float, float, str]],
    history_count: int,
    history_total: float,
) -> dict[str, float]:
    """Compute the exact 20 causal features for one transaction from prior state.

    Used identically by both batch `causal_features()` and online state scoring
    to guarantee zero training-serving skew.
    """
    oq = list(outgoing_window)
    iq = list(incoming_window)
    out_sum = sum(z[1] for z in oq)
    in_sum = sum(z[1] for z in iq)

    mean_hist = (history_total / history_count) if history_count > 0 else 0.0
    features: dict[str, float] = {
        "log_amount": float(np.log1p(amount)),
        "log_oldbalanceOrig": float(np.log1p(oldbalance_orig)),
        "log_oldbalanceDest": float(np.log1p(oldbalance_dest)),
        "amount_to_balance": float(amount / max(oldbalance_orig, 1.0)),
        "history_count": float(history_count),
        "amount_to_history": float(amount / max(mean_hist, 1.0)) if history_count > 0 else 0.0,
        "cold_start": float(int(history_count == 0)),
        "tx_count_24h_prior": float(len(oq)),
        "log_sum_24h_prior": float(np.log1p(out_sum)),
        "fan_in_24h_prior": float(len({z[2] for z in iq})),
        "fan_out_24h_prior": float(len({z[2] for z in oq})),
        "log_inflow_24h_prior": float(np.log1p(in_sum)),
        "prospective_outflow_to_inflow": (
            float((out_sum + amount) / max(in_sum, 1.0)) if in_sum > 0 else 0.0
        ),
        "has_prior_inflow": float(int(in_sum > 0)),
        "balance_to_prior_inflow": (
            float(oldbalance_orig / max(in_sum, 1.0)) if in_sum > 0 else 0.0
        ),
    }
    for k in PAYSIM_TYPES:
        features[f"type_{k}"] = float(int(tx_type == k))
    return features


def prepare_paysim_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize column aliases and validate PaySim required inputs."""
    x = raw.rename(columns={"oldbalanceOrg": "oldbalanceOrig"}).copy()
    missing_cols = [c for c in REQUIRED_PAYSIM_COLUMNS if c not in x.columns]
    if missing_cols:
        raise ValueError(f"Thiếu cột bắt buộc của dữ liệu giao dịch: {missing_cols}")

    for num_col in ("step", "amount", "oldbalanceOrig", "oldbalanceDest"):
        x[num_col] = pd.to_numeric(x[num_col], errors="coerce")

    if x[list(REQUIRED_PAYSIM_COLUMNS)].isna().any().any():
        raise ValueError("Dữ liệu chứa giá trị thiếu ở các cột bắt buộc; cần xử lý theo hợp đồng dữ liệu.")
    if (x[["amount", "oldbalanceOrig", "oldbalanceDest"]] < 0).any().any():
        raise ValueError("Số tiền hoặc số dư không được âm.")
    return x


def causal_features(
    raw: pd.DataFrame,
    config: Mapping = CONFIG,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build strictly causal features grouped by step (state updated after each step)."""
    x = prepare_paysim_frame(raw)
    if len(x) == 0:
        return x, pd.DataFrame(columns=list(FEATURE_COLUMNS), dtype=float)

    x = x.sort_values("step", kind="stable").reset_index(drop=True)
    outgoing: dict[str, deque] = defaultdict(deque)
    incoming: dict[str, deque] = defaultdict(deque)
    history: dict[str, list[float]] = defaultdict(lambda: [0, 0.0])

    window_hours = config["window_hours"]
    rows: list[dict[str, float]] = []

    for step, batch in x.groupby("step", sort=True):
        cutoff = step - window_hours
        for r in batch.itertuples(index=False):
            oq = outgoing[r.nameOrig]
            iq = incoming[r.nameOrig]
            while oq and oq[0][0] < cutoff:
                oq.popleft()
            while iq and iq[0][0] < cutoff:
                iq.popleft()
            count, total = history[r.nameOrig]
            rows.append(
                compute_row_features(
                    amount=float(r.amount),
                    oldbalance_orig=float(r.oldbalanceOrig),
                    oldbalance_dest=float(r.oldbalanceDest),
                    tx_type=str(r.type),
                    outgoing_window=oq,
                    incoming_window=iq,
                    history_count=int(count),
                    history_total=float(total),
                )
            )
        for r in batch.itertuples(index=False):
            outgoing[r.nameOrig].append((step, float(r.amount), r.nameDest))
            incoming[r.nameDest].append((step, float(r.amount), r.nameOrig))
            history[r.nameOrig][0] += 1
            history[r.nameOrig][1] += float(r.amount)

    feat_df = (
        pd.DataFrame(rows, index=x.index, columns=list(FEATURE_COLUMNS))
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )
    return x, feat_df


def explain_signals(features_row: Mapping[str, float], config: Mapping = CONFIG) -> list[str]:
    """Generate concise human-readable technical signals from causal features."""
    signals: list[str] = []
    if features_row.get("amount_to_balance", 0.0) >= 0.95 and features_row.get("log_amount", 0.0) > 0:
        signals.append("Số tiền giao dịch gần như rút cạn số dư ban đầu (amount_to_balance >= 0.95)")
    if features_row.get("cold_start", 0.0) == 1.0:
        signals.append("Tài khoản nguồn chưa có lịch sử giao dịch trước đó (cold_start = 1)")
    if features_row.get("fan_in_24h_prior", 0.0) >= config["fan_in_min"]:
        signals.append(
            f"Nhận tiền từ nhiều nguồn trong 24h trước (fan_in = {int(features_row['fan_in_24h_prior'])})"
        )
    if (
        features_row.get("has_prior_inflow", 0.0) == 1.0
        and features_row.get("prospective_outflow_to_inflow", 0.0) >= config["passthrough_ratio"]
    ):
        signals.append("Dòng tiền ra gần tương đương dòng tiền vào trong 24h (nghi vấn trung chuyển)")
    if features_row.get("tx_count_24h_prior", 0.0) >= 5:
        signals.append(
            f"Tần suất giao dịch 24h cao ({int(features_row['tx_count_24h_prior'])} giao dịch trước đó)"
        )
    if features_row.get("amount_to_history", 0.0) >= 5.0:
        signals.append(
            f"Giá trị vượt {features_row['amount_to_history']:.1f}x mức trung bình lịch sử tài khoản"
        )
    return signals
