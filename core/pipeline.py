"""Unified inference engine separating the 3 independent risk outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import joblib
import pandas as pd

from core.config import CONFIG, DEFAULT_ARTIFACTS_DIR, FEATURE_COLUMNS
from core.features import causal_features, compute_row_features, explain_signals
from core.modeling import model_scores
from core.rules import (
    aml_review_flags,
    passthrough_flags,
    reporting_candidates,
    validate_legal_as_of,
)


def _na_to_none(value: Any) -> bool | None:
    """Convert pandas boolean / pd.NA safely to Python bool or None for JSON."""
    if value is None or pd.isna(value):
        return None
    return bool(value)


class RiskEngine:
    """Thread-safe inference wrapper loaded once at FastAPI startup."""

    def __init__(self, artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.bundle: dict[str, Any] | None = None
        self.metrics: dict[str, Any] | None = None
        self.load()

    def load(self) -> None:
        model_path = self.artifacts_dir / "models.joblib"
        metrics_path = self.artifacts_dir / "metrics.json"
        if model_path.exists():
            self.bundle = joblib.load(model_path)
        else:
            self.bundle = None
        if metrics_path.exists():
            self.metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        else:
            self.metrics = None

    @property
    def is_ready(self) -> bool:
        return self.bundle is not None

    @property
    def config(self) -> dict[str, Any]:
        if self.bundle and "config" in self.bundle:
            return dict(self.bundle["config"])
        return dict(CONFIG)

    @property
    def feature_columns(self) -> list[str]:
        if self.bundle and "features" in self.bundle:
            return list(self.bundle["features"])
        return list(FEATURE_COLUMNS)

    def _require_bundle(self) -> dict[str, Any]:
        if self.bundle is None:
            raise RuntimeError(
                f"Chưa tìm thấy models.joblib trong {self.artifacts_dir}. "
                "Hãy chạy `python train.py` trước khi chấm điểm mô hình."
            )
        return self.bundle

    def _check_legal_warning(self, timestamp: str | None, as_of: str) -> str | None:
        cfg = self.config
        try:
            validate_legal_as_of(as_of, cfg)
        except ValueError as exc:
            return str(exc)
        if timestamp:
            ts = pd.to_datetime(timestamp, utc=True, errors="coerce")
            if pd.notna(ts):
                vn_date = ts.tz_convert("Asia/Ho_Chi_Minh").date()
                cutoff = pd.Timestamp(cfg["legal_cutoff_date"]).date()
                min_d = pd.Timestamp(cfg["legal_min_date"]).date()
                if vn_date >= cutoff:
                    return (
                        f"Giao dịch ngày {vn_date} nằm từ mốc {cutoff} trở đi "
                        "(Luật 23/2026/QH16 có hiệu lực); kết quả rule chỉ mang tính tham chiếu phiên bản 2026-11-24."
                    )
                if vn_date < min_d:
                    return f"Giao dịch ngày {vn_date} trước mốc hiệu lực {min_d}; cờ báo cáo giữ NA."
        return None

    def score_single(
        self,
        tx: Mapping[str, Any],
        storage: Any,
        run_all_models: bool = True,
        commit_state: bool = True,
        as_of: str | None = None,
    ) -> dict[str, Any]:
        """Score a single transaction using SQLite 24h causal & VN AML history."""
        bundle = self._require_bundle()
        cfg = self.config
        effective_as_of = as_of or cfg["legal_as_of"]

        step = float(tx["step"])
        amount = float(tx["amount"])
        old_orig = float(tx["oldbalanceOrig"])
        old_dest = float(tx["oldbalanceDest"])
        tx_type = str(tx["type"])
        name_orig = str(tx["nameOrig"])

        # 1. Fetch prior causal state (strictly < current step, within 24h window)
        prior_out, prior_in, hist_count, hist_total = storage.get_causal_prior(
            name_orig=name_orig,
            current_step=step,
            window_hours=cfg["window_hours"],
        )
        feat_dict = compute_row_features(
            amount=amount,
            oldbalance_orig=old_orig,
            oldbalance_dest=old_dest,
            tx_type=tx_type,
            outgoing_window=prior_out,
            incoming_window=prior_in,
            history_count=hist_count,
            history_total=hist_total,
        )
        X_row = pd.DataFrame([feat_dict], columns=self.feature_columns)

        # 2. Score ML & anomaly models
        selected_name = bundle["selected_model"]
        anomaly_name = "isolation_forest"
        models = bundle["models"]
        kinds = bundle["model_kinds"]
        thresholds = bundle["thresholds"]

        target_names = list(models.keys()) if run_all_models else [selected_name, anomaly_name]
        all_models_out: dict[str, dict[str, Any]] = {}
        for m_name in dict.fromkeys(target_names):
            score_val = float(model_scores(models[m_name], X_row, kinds[m_name])[0])
            thresh_val = float(thresholds[m_name])
            all_models_out[m_name] = {
                "group": "supervised" if kinds[m_name] == "supervised" else "unsupervised",
                "score": score_val,
                "threshold": thresh_val,
                "flagged": bool(score_val >= thresh_val),
            }

        fraud_score = all_models_out[selected_name]["score"]
        model_review = all_models_out[selected_name]["flagged"]
        anomaly_score = all_models_out[anomaly_name]["score"]
        anomaly_review = all_models_out[anomaly_name]["flagged"]

        # 3. Pass-through technical indicator
        pt_review = bool(passthrough_flags(X_row, config=cfg).iloc[0])

        # 4. Vietnamese reporting & AML flags (include prior 24h & same-day customer history)
        vn_prior_rows = storage.get_vn_customer_prior(
            customer_id=tx.get("customer_id"),
            timestamp=tx.get("timestamp"),
            window_hours=cfg["window_hours"],
        )
        current_vn_row = {
            "customer_id": tx.get("customer_id"),
            "timestamp": tx.get("timestamp"),
            "amount_vnd": tx.get("amount_vnd"),
            "amount_usd": tx.get("amount_usd"),
            "cash_eligible": tx.get("cash_eligible"),
            "wire_scope": tx.get("wire_scope"),
            "fi_role": tx.get("fi_role"),
            "wire_exempt": tx.get("wire_exempt"),
            "verified_list_match": tx.get("verified_list_match"),
            "kyc_inconsistent": tx.get("kyc_inconsistent"),
            "geography_risk_verified": tx.get("geography_risk_verified"),
        }
        vn_df = pd.DataFrame([*vn_prior_rows, current_vn_row])

        legal_warning = self._check_legal_warning(tx.get("timestamp"), effective_as_of)
        try:
            rep_df = reporting_candidates(vn_df, as_of=effective_as_of, config=cfg)
            rep_row = rep_df.iloc[-1]
            cash_cand = _na_to_none(rep_row["cash_daily_report_candidate"])
            wire_cand = _na_to_none(rep_row["wire_report_candidate"])
        except ValueError:
            cash_cand, wire_cand = None, None

        aml_df = aml_review_flags(vn_df, config=cfg)
        aml_row = aml_df.iloc[-1]

        daily_cash_sum_vnd = None
        if tx.get("customer_id") and tx.get("timestamp") and tx.get("cash_eligible") is not None:
            ts_cur = pd.to_datetime(tx.get("timestamp"), utc=True, errors="coerce")
            if pd.notna(ts_cur):
                cur_day = ts_cur.tz_convert("Asia/Ho_Chi_Minh").date()
                total_day = 0.0
                for row in [*vn_prior_rows, current_vn_row]:
                    if row.get("cash_eligible") is True and row.get("amount_vnd") is not None:
                        rts = pd.to_datetime(row.get("timestamp"), utc=True, errors="coerce")
                        if pd.notna(rts) and rts.tz_convert("Asia/Ho_Chi_Minh").date() == cur_day:
                            total_day += float(row["amount_vnd"])
                daily_cash_sum_vnd = total_day

        reasons = [
            name
            for name, flag in (
                ("model_review", model_review),
                ("anomaly_review", anomaly_review),
                ("passthrough_review", pt_review),
                ("cash_daily_report_candidate", cash_cand is True),
                ("wire_report_candidate", wire_cand is True),
                ("structuring_review", _na_to_none(aml_row["structuring_review"]) is True),
                ("near_threshold_review", _na_to_none(aml_row["near_threshold_review"]) is True),
                ("verified_list_review", _na_to_none(aml_row["verified_list_review"]) is True),
                ("kyc_review", _na_to_none(aml_row["kyc_review"]) is True),
                ("geography_review", _na_to_none(aml_row["geography_review"]) is True),
            )
            if flag
        ]
        needs_review = bool(reasons)

        if commit_state:
            storage.record_tx_event(tx=tx)

        result = {
            "transaction": dict(tx),
            "needs_review": needs_review,
            "review_reasons": reasons,
            "top_signals": explain_signals(feat_dict, config=cfg),
            "reporting_candidates": {
                "legal_as_of": effective_as_of,
                "legal_warning": legal_warning,
                "cash_daily_report_candidate": cash_cand,
                "wire_report_candidate": wire_cand,
                "daily_cash_sum_vnd": daily_cash_sum_vnd,
            },
            "aml_flags": {
                "passthrough_review": pt_review,
                "structuring_review": _na_to_none(aml_row["structuring_review"]),
                "near_threshold_review": _na_to_none(aml_row["near_threshold_review"]),
                "verified_list_review": _na_to_none(aml_row["verified_list_review"]),
                "kyc_review": _na_to_none(aml_row["kyc_review"]),
                "geography_review": _na_to_none(aml_row["geography_review"]),
            },
            "model_scoring": {
                "selected_model": selected_name,
                "fraud_score": fraud_score,
                "model_threshold": float(thresholds[selected_name]),
                "model_review": model_review,
                "anomaly_model": anomaly_name,
                "anomaly_score": anomaly_score,
                "anomaly_threshold": float(thresholds[anomaly_name]),
                "anomaly_review": anomaly_review,
                "all_models": all_models_out,
            },
            "feature_snapshot": feat_dict,
        }
        return result

    def score_batch(
        self,
        raw_df: pd.DataFrame,
        run_all_models: bool = False,
        as_of: str | None = None,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Score an uploaded CSV batch vectorizing rules and causal features."""
        bundle = self._require_bundle()
        cfg = self.config
        effective_as_of = as_of or cfg["legal_as_of"]

        df, features = causal_features(raw_df, config=cfg)
        X = features[self.feature_columns]

        selected_name = bundle["selected_model"]
        anomaly_name = "isolation_forest"
        models = bundle["models"]
        kinds = bundle["model_kinds"]
        thresholds = bundle["thresholds"]

        target_names = list(models.keys()) if run_all_models else [selected_name, anomaly_name]
        out = df.copy()
        for m_name in dict.fromkeys(target_names):
            scores = model_scores(models[m_name], X, kinds[m_name])
            out[f"{m_name}_score"] = scores
            out[f"{m_name}_review"] = scores >= float(thresholds[m_name])

        out["fraud_score"] = out[f"{selected_name}_score"]
        out["model_review"] = out[f"{selected_name}_review"]
        out["anomaly_score"] = out[f"{anomaly_name}_score"]
        out["anomaly_review"] = out[f"{anomaly_name}_review"]
        out["passthrough_review"] = passthrough_flags(X, config=cfg)

        rep = reporting_candidates(out, as_of=effective_as_of, config=cfg)
        aml = aml_review_flags(out, config=cfg)
        out = out.join(rep).join(aml)

        flag_cols = [
            "model_review",
            "anomaly_review",
            "passthrough_review",
            "cash_daily_report_candidate",
            "wire_report_candidate",
            "structuring_review",
            "near_threshold_review",
            "verified_list_review",
            "kyc_review",
            "geography_review",
        ]
        bool_matrix = pd.DataFrame(
            {c: out[c].fillna(False).astype(bool) for c in flag_cols}, index=out.index
        )
        out["needs_review"] = bool_matrix.any(axis=1)
        out["review_reasons"] = bool_matrix.apply(
            lambda r: "; ".join(col for col in flag_cols if r[col]), axis=1
        )

        summary = {
            "total_rows": int(len(out)),
            "needs_review_count": int(out["needs_review"].sum()),
            "needs_review_rate": float(out["needs_review"].mean()) if len(out) else 0.0,
            "model_review_count": int(out["model_review"].sum()),
            "anomaly_review_count": int(out["anomaly_review"].sum()),
            "passthrough_review_count": int(out["passthrough_review"].sum()),
            "cash_candidate_count": int(out["cash_daily_report_candidate"].fillna(False).sum()),
            "wire_candidate_count": int(out["wire_report_candidate"].fillna(False).sum()),
            "structuring_review_count": int(out["structuring_review"].fillna(False).sum()),
            "selected_model": selected_name,
            "anomaly_model": anomaly_name,
            "ran_all_models": run_all_models,
        }
        return out, summary
