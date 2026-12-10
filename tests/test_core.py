"""Unit and integration tests for IE105 rules, causal parity, and FastAPI endpoints."""

from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.storage import AppStorage
from core.features import causal_features
from core.modeling import fit_models, generate_synthetic_smoke_data
from core.pipeline import RiskEngine
from core.rules import aml_review_flags, reporting_candidates


def test_reporting_candidates_cash_and_missing_na():
    df = pd.DataFrame(
        [
            {
                "customer_id": "C1",
                "timestamp": "2026-11-20T09:00:00+07:00",
                "amount_vnd": 250_000_000,
                "cash_eligible": True,
            },
            {
                "customer_id": "C1",
                "timestamp": "2026-11-20T14:00:00+07:00",
                "amount_vnd": 200_000_000,
                "cash_eligible": True,
            },
            {
                "customer_id": "C2",
                "timestamp": "2026-11-20T10:00:00+07:00",
                "amount_vnd": 300_000_000,
                "cash_eligible": True,
            },
            {
                "customer_id": "C2",
                "timestamp": "2026-11-20T11:00:00+07:00",
                "amount_vnd": None,
                "cash_eligible": True,
            },
        ]
    )
    out = reporting_candidates(df)
    assert bool(out.loc[0, "cash_daily_report_candidate"]) is True
    assert bool(out.loc[1, "cash_daily_report_candidate"]) is True
    # Missing row for C2 on same day invalidates conclusion for C2/day -> pd.NA
    assert pd.isna(out.loc[2, "cash_daily_report_candidate"])
    assert pd.isna(out.loc[3, "cash_daily_report_candidate"])


def test_reporting_candidates_wire_and_cutoff():
    df = pd.DataFrame(
        [
            {
                "timestamp": "2026-11-20T10:00:00+07:00",
                "wire_scope": "domestic",
                "fi_role": "originator",
                "wire_exempt": False,
                "amount_vnd": 500_000_000,
                "amount_usd": 20_000,
            },
            {
                "timestamp": "2026-11-20T11:00:00+07:00",
                "wire_scope": "international",
                "fi_role": "intermediary",
                "wire_exempt": False,
                "amount_vnd": 50_000_000,
                "amount_usd": 2_000,
            },
            {
                "timestamp": "2026-11-20T12:00:00+07:00",
                "wire_scope": "international",
                "fi_role": "beneficiary",
                "wire_exempt": False,
                "amount_vnd": 30_000_000,
                "amount_usd": 1_200,
            },
        ]
    )
    out = reporting_candidates(df)
    assert bool(out.loc[0, "wire_report_candidate"]) is True
    assert bool(out.loc[1, "wire_report_candidate"]) is False
    assert bool(out.loc[2, "wire_report_candidate"]) is True

    with pytest.raises(ValueError):
        reporting_candidates(df, as_of="2026-12-01")


def test_aml_structuring_24h():
    df = pd.DataFrame(
        [
            {
                "customer_id": "C_STR",
                "timestamp": "2026-11-20T08:00:00+07:00",
                "cash_eligible": True,
                "amount_vnd": 150_000_000,
            },
            {
                "customer_id": "C_STR",
                "timestamp": "2026-11-20T10:00:00+07:00",
                "cash_eligible": True,
                "amount_vnd": 150_000_000,
            },
            {
                "customer_id": "C_STR",
                "timestamp": "2026-11-20T12:00:00+07:00",
                "cash_eligible": True,
                "amount_vnd": 150_000_000,
            },
        ]
    )
    flags = aml_review_flags(df)
    assert bool(flags.loc[0, "structuring_review"]) is False
    assert bool(flags.loc[1, "structuring_review"]) is False
    assert bool(flags.loc[2, "structuring_review"]) is True
    assert pd.isna(flags.loc[2, "kyc_review"])


def test_online_and_batch_causal_parity_and_api(tmp_path):
    raw = generate_synthetic_smoke_data(n_rows=600, n_steps=20, seed=42)
    df, X = causal_features(raw)
    art_dir = tmp_path / "artifacts"
    fit_models(df, X, output_dir=art_dir, dataset_description="test")

    # Verify online state produces identical feature vector to batch causal_features
    sample_txs = [
        {
            "step": 1.0,
            "type": "CASH_IN",
            "amount": 100.0,
            "nameOrig": "A1",
            "nameDest": "B1",
            "oldbalanceOrig": 500.0,
            "oldbalanceDest": 200.0,
        },
        {
            "step": 2.0,
            "type": "TRANSFER",
            "amount": 300.0,
            "nameOrig": "B1",
            "nameDest": "C1",
            "oldbalanceOrig": 300.0,
            "oldbalanceDest": 0.0,
        },
    ]
    _, batch_feats = causal_features(pd.DataFrame(sample_txs))
    engine = RiskEngine(artifacts_dir=art_dir)
    storage = AppStorage(db_path=tmp_path / "app.db")

    engine.score_single(sample_txs[0], storage=storage, run_all_models=False, commit_state=True)
    res2 = engine.score_single(
        sample_txs[1], storage=storage, run_all_models=True, commit_state=True
    )
    for col in batch_feats.columns:
        assert res2["feature_snapshot"][col] == pytest.approx(float(batch_feats.loc[1, col]))

    # FastAPI end-to-end check
    app = create_app(
        artifacts_dir=art_dir,
        db_path=tmp_path / "api.db",
        batch_dir=tmp_path / "batches",
    )
    with TestClient(app) as client:
        assert client.get("/api/health").json()["model_ready"] is True
        assert client.get("/api/metrics").status_code == 200

        # Trigger 3x structuring via single API
        cash_tx = {
            "step": 10,
            "type": "CASH_IN",
            "amount": 150000.0,
            "nameOrig": "C_STR_1",
            "nameDest": "BRANCH",
            "oldbalanceOrig": 500000.0,
            "oldbalanceDest": 900000.0,
            "customer_id": "CUST_STR",
            "timestamp": "2026-11-20T09:00:00+07:00",
            "amount_vnd": 150_000_000,
            "cash_eligible": True,
        }
        client.post("/api/predict/single", json=cash_tx)
        cash_tx["step"] = 11
        cash_tx["timestamp"] = "2026-11-20T10:00:00+07:00"
        client.post("/api/predict/single", json=cash_tx)
        cash_tx["step"] = 12
        cash_tx["timestamp"] = "2026-11-20T11:00:00+07:00"
        r3 = client.post("/api/predict/single", json=cash_tx).json()
        assert r3["aml_flags"]["structuring_review"] is True
        assert r3["reporting_candidates"]["cash_daily_report_candidate"] is True

        q_data = client.get("/api/queue").json()
        assert q_data["total"] >= 1
        item_id = q_data["items"][0]["id"]
        upd = client.patch(
            f"/api/queue/{item_id}",
            json={"status": "escalated_str", "analyst_note": "Kiểm tra structuring"},
        )
        assert upd.status_code == 200
        assert upd.json()["status"] == "escalated_str"


@pytest.mark.parametrize("timestamps", [
    [None], [None, "2026-11-20T09:00:00+07:00"], ["invalid"], [pd.NaT],
])
def test_reporting_candidates_missing_timestamp_stays_na(timestamps):
    tx = pd.DataFrame({
        "timestamp": timestamps,
        "customer_id": "C1",
        "amount_vnd": 600_000_000,
        "cash_eligible": True,
        "wire_scope": "domestic",
        "fi_role": "originator",
        "wire_exempt": False,
        "amount_usd": 24_000,
    })
    result = reporting_candidates(tx)
    for index, timestamp in enumerate(timestamps):
        if pd.isna(pd.to_datetime(timestamp, errors="coerce")):
            assert result.loc[index].isna().all()
        else:
            assert result.loc[index].all()
