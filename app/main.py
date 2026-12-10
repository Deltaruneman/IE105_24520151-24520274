"""FastAPI entrypoint serving REST APIs and the static frontend dashboard."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from app.schemas import QueueUpdateRequest, SingleTransactionRequest
from app.storage import AppStorage
from core.config import BASE_DIR, DEFAULT_ARTIFACTS_DIR, DEFAULT_BATCH_DIR, DEFAULT_DB_PATH
from core.modeling import generate_synthetic_smoke_data
from core.pipeline import RiskEngine

FRONTEND_DIR = BASE_DIR / "frontend"

SAMPLE_PRESETS: list[dict[str, Any]] = [
    {
        "id": "normal_payment",
        "label": "Thanh toán bình thường (PAYMENT)",
        "description": "Giao dịch thanh toán giá trị nhỏ, số dư ổn định, không có cờ pháp lý.",
        "payload": {
            "step": 25,
            "type": "PAYMENT",
            "amount": 12500.0,
            "nameOrig": "C_NORMAL_01",
            "nameDest": "M_SHOP_99",
            "oldbalanceOrig": 250000.0,
            "oldbalanceDest": 15000.0,
            "customer_id": "CUST_VN_001",
            "timestamp": "2026-11-20T09:15:00+07:00",
            "amount_vnd": 12_500_000,
            "amount_usd": 500,
            "cash_eligible": False,
            "wire_scope": "not_wire",
            "fi_role": "originator",
            "wire_exempt": False,
            "verified_list_match": False,
            "kyc_inconsistent": False,
            "geography_risk_verified": False,
        },
    },
    {
        "id": "drain_transfer",
        "label": "Nghi vấn rút cạn số dư (TRANSFER)",
        "description": "Tài khoản mới chuyển đi 100% số dư sang tài khoản đích có số dư 0.",
        "payload": {
            "step": 30,
            "type": "TRANSFER",
            "amount": 350000.0,
            "nameOrig": "C_DRAIN_77",
            "nameDest": "C_MULE_88",
            "oldbalanceOrig": 350000.0,
            "oldbalanceDest": 0.0,
            "customer_id": "CUST_VN_002",
            "timestamp": "2026-11-20T14:00:00+07:00",
            "amount_vnd": 350_000_000,
            "amount_usd": 14_000,
            "cash_eligible": False,
            "wire_scope": "domestic",
            "fi_role": "originator",
            "wire_exempt": False,
            "verified_list_match": False,
            "kyc_inconsistent": False,
            "geography_risk_verified": False,
        },
    },
    {
        "id": "vn_cash_structuring",
        "label": "Tiền mặt 150tr VND (Test chia nhỏ)",
        "description": "Gửi 3 lần liên tiếp cùng khách hàng trong 24h sẽ kích hoạt structuring_review & ngưỡng 400tr/ngày.",
        "payload": {
            "step": 32,
            "type": "CASH_IN",
            "amount": 150000.0,
            "nameOrig": "C_CASH_101",
            "nameDest": "C_BRANCH_01",
            "oldbalanceOrig": 500000.0,
            "oldbalanceDest": 1000000.0,
            "customer_id": "CUST_CASH_101",
            "timestamp": "2026-11-20T15:30:00+07:00",
            "amount_vnd": 150_000_000,
            "amount_usd": None,
            "cash_eligible": True,
            "wire_scope": "not_wire",
            "fi_role": None,
            "wire_exempt": None,
            "verified_list_match": False,
            "kyc_inconsistent": False,
            "geography_risk_verified": False,
        },
    },
    {
        "id": "vn_intl_wire",
        "label": "Chuyển tiền quốc tế 1,500 USD",
        "description": "Vượt ngưỡng 1,000 USD theo Điều 9 Thông tư 27/2025/TT-NHNN.",
        "payload": {
            "step": 35,
            "type": "TRANSFER",
            "amount": 38000.0,
            "nameOrig": "C_WIRE_505",
            "nameDest": "C_FOREIGN_99",
            "oldbalanceOrig": 200000.0,
            "oldbalanceDest": 50000.0,
            "customer_id": "CUST_WIRE_505",
            "timestamp": "2026-11-20T16:45:00+07:00",
            "amount_vnd": 38_000_000,
            "amount_usd": 1_500,
            "cash_eligible": False,
            "wire_scope": "international",
            "fi_role": "originator",
            "wire_exempt": False,
            "verified_list_match": False,
            "kyc_inconsistent": False,
            "geography_risk_verified": True,
        },
    },
    {
        "id": "missing_data_na",
        "label": "Thiếu dữ liệu pháp lý (Kiểm chứng NA)",
        "description": "Chỉ có trường PaySim, thiếu dữ liệu VN/KYC — cờ pháp lý phải giữ NA thay vì False.",
        "payload": {
            "step": 36,
            "type": "CASH_OUT",
            "amount": 95000.0,
            "nameOrig": "C_MISSING_01",
            "nameDest": "C_ATM_02",
            "oldbalanceOrig": 120000.0,
            "oldbalanceDest": 30000.0,
            "customer_id": None,
            "timestamp": None,
            "amount_vnd": None,
            "amount_usd": None,
            "cash_eligible": None,
            "wire_scope": None,
            "fi_role": None,
            "wire_exempt": None,
            "verified_list_match": None,
            "kyc_inconsistent": None,
            "geography_risk_verified": None,
        },
    },
]


def _df_to_json_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in df.to_dict("records"):
        clean = {}
        for k, v in row.items():
            if pd.isna(v):
                clean[k] = None
            elif hasattr(v, "item"):
                clean[k] = v.item()
            else:
                clean[k] = v
        records.append(clean)
    return records


def create_app(
    artifacts_dir: str | Path | None = None,
    db_path: str | Path | None = None,
    batch_dir: str | Path | None = None,
) -> FastAPI:
    """Create configured FastAPI application instance."""
    resolved_artifacts = Path(
        artifacts_dir or os.environ.get("IE105_ARTIFACTS_DIR", str(DEFAULT_ARTIFACTS_DIR))
    )
    resolved_db = Path(db_path or os.environ.get("IE105_DB_PATH", str(DEFAULT_DB_PATH)))
    resolved_batch = Path(batch_dir or os.environ.get("IE105_BATCH_DIR", str(DEFAULT_BATCH_DIR)))
    resolved_batch.mkdir(parents=True, exist_ok=True)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engine = RiskEngine(artifacts_dir=resolved_artifacts)
        app.state.storage = AppStorage(db_path=resolved_db)
        app.state.batch_dir = resolved_batch
        yield

    app = FastAPI(
        title="IE105 Transaction Anomaly & AML Review API",
        version="2.0.0",
        description="API phát hiện bất thường giao dịch & hỗ trợ rà soát AML (FastAPI + SQLite state).",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_index():
        index_file = FRONTEND_DIR / "index.html"
        if not index_file.exists():
            return JSONResponse({"message": "Frontend chưa được tạo; hãy dùng /docs để xem API."})
        return FileResponse(str(index_file))

    @app.get("/api/health")
    async def health():
        engine: RiskEngine = app.state.engine
        storage: AppStorage = app.state.storage
        return {
            "status": "ok",
            "model_ready": engine.is_ready,
            "artifacts_dir": str(engine.artifacts_dir),
            "selected_model": engine.metrics.get("model") if engine.metrics else None,
            "anomaly_model": engine.metrics.get("anomaly_model") if engine.metrics else None,
            "dataset": engine.metrics.get("dataset") if engine.metrics else None,
            "legal_as_of": engine.config.get("legal_as_of"),
            "legal_cutoff_date": engine.config.get("legal_cutoff_date"),
            "storage_stats": storage.get_stats(),
        }

    @app.post("/api/models/reload")
    async def reload_models():
        engine: RiskEngine = app.state.engine
        engine.load()
        return {"model_ready": engine.is_ready, "selected_model": engine.metrics.get("model") if engine.metrics else None}

    @app.get("/api/metrics")
    async def get_metrics():
        engine: RiskEngine = app.state.engine
        if not engine.metrics:
            raise HTTPException(
                status_code=404,
                detail="Chưa có metrics.json. Hãy chạy `python train.py` để huấn luyện 8 mô hình.",
            )
        return engine.metrics

    @app.get("/api/presets")
    async def get_presets():
        return {"presets": SAMPLE_PRESETS}

    @app.get("/api/sample-csv")
    async def download_sample_csv():
        sample = generate_synthetic_smoke_data(n_rows=120, n_steps=24, seed=7).drop(columns=["isFraud"])
        # Bổ sung trường nghiệp vụ cho CSV mẫu.
        sample["customer_id"] = [f"CUST_{i % 25}" for i in range(len(sample))]
        base_ts = pd.Timestamp("2026-11-20T08:00:00+07:00")
        sample["timestamp"] = [(base_ts + pd.Timedelta(minutes=int(s) * 20)).isoformat() for s in sample["step"]]
        sample["amount_vnd"] = (sample["amount"] * 1000).round(0)
        sample["amount_usd"] = (sample["amount_vnd"] / 25_000).round(2)
        sample["cash_eligible"] = sample["type"].isin(["CASH_IN", "CASH_OUT"])
        sample["wire_scope"] = sample["type"].map(
            lambda t: "domestic" if t == "TRANSFER" else "not_wire"
        )
        sample["fi_role"] = "originator"
        sample["wire_exempt"] = False

        csv_bytes = sample.to_csv(index=False).encode("utf-8")
        return Response(
            content=csv_bytes,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="ie105_sample_transactions.csv"'},
        )

    @app.post("/api/predict/single")
    async def predict_single(req: SingleTransactionRequest):
        engine: RiskEngine = app.state.engine
        storage: AppStorage = app.state.storage
        if not engine.is_ready:
            raise HTTPException(
                status_code=503,
                detail="Mô hình chưa sẵn sàng (thiếu models.joblib). Hãy chạy train.py trước.",
            )
        tx_dict = req.model_dump(exclude={"run_all_models", "commit_state", "as_of"})
        try:
            result = engine.score_single(
                tx=tx_dict,
                storage=storage,
                run_all_models=req.run_all_models,
                commit_state=req.commit_state,
                as_of=req.as_of,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        queue_id = None
        if req.commit_state and result["needs_review"]:
            queue_id = storage.enqueue_review(result, source="single")

        return {**result, "queue_id": queue_id, "storage_stats": storage.get_stats()}

    @app.post("/api/predict/batch")
    async def predict_batch(
        file: UploadFile = File(...),
        run_all_models: bool = Form(default=False),
        enqueue_flagged: bool = Form(default=True),
        max_rows: int = Form(default=100_000, ge=1, le=500_000),
        as_of: str | None = Form(default=None),
    ):
        engine: RiskEngine = app.state.engine
        storage: AppStorage = app.state.storage
        if not engine.is_ready:
            raise HTTPException(
                status_code=503,
                detail="Mô hình chưa sẵn sàng (thiếu models.joblib). Hãy chạy train.py trước.",
            )

        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="File CSV rỗng.")
        try:
            df = pd.read_csv(BytesIO(raw_bytes), nrows=max_rows)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Không đọc được CSV: {exc}") from exc

        try:
            scored_df, summary = engine.score_batch(
                df, run_all_models=run_all_models, as_of=as_of
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        batch_id = uuid4().hex[:12]
        out_path = app.state.batch_dir / f"batch_{batch_id}.csv"
        out_path.write_text(scored_df.to_csv(index=False), encoding="utf-8", newline="")

        flagged = scored_df[scored_df["needs_review"]]
        enqueued_count = 0
        if enqueue_flagged and len(flagged) > 0:
            enqueued_count = storage.enqueue_batch_rows(flagged, max_items=200)

        preview_df = scored_df.sort_values(
            ["needs_review", "fraud_score"], ascending=[False, False]
        ).head(100)
        preview_cols = [
            c
            for c in (
                "step",
                "type",
                "nameOrig",
                "nameDest",
                "amount",
                "fraud_score",
                "anomaly_score",
                "model_review",
                "anomaly_review",
                "passthrough_review",
                "cash_daily_report_candidate",
                "wire_report_candidate",
                "structuring_review",
                "near_threshold_review",
                "needs_review",
                "review_reasons",
            )
            if c in preview_df.columns
        ]

        return {
            "batch_id": batch_id,
            "filename": file.filename,
            "enqueued_count": enqueued_count,
            "summary": summary,
            "preview_rows": _df_to_json_records(preview_df[preview_cols]),
            "download_url": f"/api/batches/{batch_id}/download",
        }

    @app.get("/api/batches/{batch_id}/download")
    async def download_batch(batch_id: str):
        if not batch_id.isalnum():
            raise HTTPException(status_code=400, detail="Mã batch không hợp lệ.")
        path = app.state.batch_dir / f"batch_{batch_id}.csv"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Không tìm thấy kết quả batch.")
        return FileResponse(
            str(path),
            media_type="text/csv; charset=utf-8",
            filename=f"ie105_review_{batch_id}.csv",
        )

    @app.get("/api/queue")
    async def list_queue(
        status: str = Query(default="all"),
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ):
        storage: AppStorage = app.state.storage
        return storage.list_queue(status=status, limit=limit, offset=offset)

    @app.patch("/api/queue/{item_id}")
    async def update_queue(item_id: int, req: QueueUpdateRequest):
        storage: AppStorage = app.state.storage
        updated = storage.update_queue_item(
            item_id=item_id, status=req.status, analyst_note=req.analyst_note
        )
        if updated is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy hồ sơ trong hàng đợi.")
        return updated

    @app.post("/api/state/reset")
    async def reset_state(clear_queue: bool = Query(default=False)):
        storage: AppStorage = app.state.storage
        storage.reset_state(clear_queue=clear_queue)
        return {"ok": True, "storage_stats": storage.get_stats()}

    return app


app = create_app()
