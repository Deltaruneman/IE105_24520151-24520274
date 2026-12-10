"""SQLite persistence for online 24h causal state and AML analyst review queue."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Mapping

import pandas as pd

from core.config import DEFAULT_DB_PATH


class AppStorage:
    """Thread-safe SQLite store for causal history, VN cash history, and review queue."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                PRAGMA journal_mode=WAL;

                CREATE TABLE IF NOT EXISTS tx_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    step REAL NOT NULL,
                    tx_type TEXT NOT NULL,
                    amount REAL NOT NULL,
                    name_orig TEXT NOT NULL,
                    name_dest TEXT NOT NULL,
                    oldbalance_orig REAL NOT NULL,
                    oldbalance_dest REAL NOT NULL,
                    customer_id TEXT,
                    timestamp_utc TEXT,
                    amount_vnd REAL,
                    cash_eligible INTEGER,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_tx_orig_step ON tx_events(name_orig, step);
                CREATE INDEX IF NOT EXISTS idx_tx_dest_step ON tx_events(name_dest, step);
                CREATE INDEX IF NOT EXISTS idx_tx_cust_ts ON tx_events(customer_id, timestamp_utc);

                CREATE TABLE IF NOT EXISTS account_stats (
                    account_id TEXT PRIMARY KEY,
                    tx_count INTEGER NOT NULL DEFAULT 0,
                    tx_total REAL NOT NULL DEFAULT 0.0
                );

                CREATE TABLE IF NOT EXISTS review_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    source TEXT NOT NULL,
                    step REAL,
                    tx_type TEXT,
                    amount REAL,
                    name_orig TEXT,
                    name_dest TEXT,
                    customer_id TEXT,
                    fraud_score REAL,
                    anomaly_score REAL,
                    model_review INTEGER NOT NULL DEFAULT 0,
                    anomaly_review INTEGER NOT NULL DEFAULT 0,
                    passthrough_review INTEGER NOT NULL DEFAULT 0,
                    review_reasons TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    analyst_note TEXT NOT NULL DEFAULT '',
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_queue_status ON review_queue(status, id DESC);
                """
            )

    def get_causal_prior(
        self,
        name_orig: str,
        current_step: float,
        window_hours: float = 24.0,
    ) -> tuple[list[tuple[float, float, str]], list[tuple[float, float, str]], int, float]:
        """Return prior [step - window_hours, step) events and lifetime stats for name_orig."""
        min_step = float(current_step) - float(window_hours)
        with self._lock, self._connect() as conn:
            stat = conn.execute(
                "SELECT tx_count, tx_total FROM account_stats WHERE account_id = ?",
                (name_orig,),
            ).fetchone()
            hist_count = int(stat["tx_count"]) if stat else 0
            hist_total = float(stat["tx_total"]) if stat else 0.0

            out_rows = conn.execute(
                """
                SELECT step, amount, name_dest
                FROM tx_events
                WHERE name_orig = ? AND step >= ? AND step < ?
                ORDER BY step ASC, id ASC
                """,
                (name_orig, min_step, float(current_step)),
            ).fetchall()

            in_rows = conn.execute(
                """
                SELECT step, amount, name_orig
                FROM tx_events
                WHERE name_dest = ? AND step >= ? AND step < ?
                ORDER BY step ASC, id ASC
                """,
                (name_orig, min_step, float(current_step)),
            ).fetchall()

        outgoing = [(float(r["step"]), float(r["amount"]), str(r["name_dest"])) for r in out_rows]
        incoming = [(float(r["step"]), float(r["amount"]), str(r["name_orig"])) for r in in_rows]
        return outgoing, incoming, hist_count, hist_total

    def get_vn_customer_prior(
        self,
        customer_id: str | None,
        timestamp: str | None,
        window_hours: int = 24,
    ) -> list[dict[str, Any]]:
        """Fetch prior customer transactions within 24h / same VN calendar day."""
        if not customer_id or not timestamp:
            return []
        ts = pd.to_datetime(timestamp, utc=True, errors="coerce")
        if pd.isna(ts):
            return []

        ts_vn = ts.tz_convert("Asia/Ho_Chi_Minh")
        start_of_day_utc = pd.Timestamp(ts_vn.date(), tz="Asia/Ho_Chi_Minh").tz_convert("UTC")
        lookback_utc = min(start_of_day_utc, ts - pd.Timedelta(hours=window_hours))

        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT customer_id, timestamp_utc, amount_vnd, cash_eligible
                FROM tx_events
                WHERE customer_id = ? AND timestamp_utc IS NOT NULL
                  AND timestamp_utc >= ? AND timestamp_utc <= ?
                ORDER BY timestamp_utc ASC, id ASC
                """,
                (customer_id, lookback_utc.isoformat(), ts.isoformat()),
            ).fetchall()

        out: list[dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "customer_id": r["customer_id"],
                    "timestamp": r["timestamp_utc"],
                    "amount_vnd": r["amount_vnd"],
                    "amount_usd": None,
                    "cash_eligible": None if r["cash_eligible"] is None else bool(r["cash_eligible"]),
                    "wire_scope": None,
                    "fi_role": None,
                    "wire_exempt": None,
                    "verified_list_match": None,
                    "kyc_inconsistent": None,
                    "geography_risk_verified": None,
                }
            )
        return out

    def record_tx_event(self, tx: Mapping[str, Any]) -> None:
        """Persist a transaction into causal history and lifetime account aggregates."""
        ts_utc: str | None = None
        if tx.get("timestamp"):
            parsed = pd.to_datetime(tx["timestamp"], utc=True, errors="coerce")
            if pd.notna(parsed):
                ts_utc = parsed.isoformat()

        cash_flag: int | None = None
        if tx.get("cash_eligible") is not None:
            cash_flag = 1 if bool(tx["cash_eligible"]) else 0

        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tx_events (
                    step, tx_type, amount, name_orig, name_dest,
                    oldbalance_orig, oldbalance_dest, customer_id,
                    timestamp_utc, amount_vnd, cash_eligible, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    float(tx["step"]),
                    str(tx["type"]),
                    float(tx["amount"]),
                    str(tx["nameOrig"]),
                    str(tx["nameDest"]),
                    float(tx["oldbalanceOrig"]),
                    float(tx["oldbalanceDest"]),
                    tx.get("customer_id"),
                    ts_utc,
                    tx.get("amount_vnd"),
                    cash_flag,
                    now_iso,
                ),
            )
            conn.execute(
                """
                INSERT INTO account_stats (account_id, tx_count, tx_total)
                VALUES (?, 1, ?)
                ON CONFLICT(account_id) DO UPDATE SET
                    tx_count = account_stats.tx_count + 1,
                    tx_total = account_stats.tx_total + excluded.tx_total
                """,
                (str(tx["nameOrig"]), float(tx["amount"])),
            )
            conn.commit()

    def enqueue_review(self, item: Mapping[str, Any], source: str = "single") -> int:
        """Insert a flagged transaction into the AML analyst review queue."""
        tx = item["transaction"]
        ms = item["model_scoring"]
        aml = item["aml_flags"]
        now_iso = datetime.now(timezone.utc).isoformat()

        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO review_queue (
                    created_at, source, step, tx_type, amount, name_orig, name_dest,
                    customer_id, fraud_score, anomaly_score, model_review,
                    anomaly_review, passthrough_review, review_reasons,
                    status, analyst_note, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', '', ?)
                """,
                (
                    now_iso,
                    source,
                    float(tx.get("step", 0.0)),
                    str(tx.get("type", "")),
                    float(tx.get("amount", 0.0)),
                    str(tx.get("nameOrig", "")),
                    str(tx.get("nameDest", "")),
                    tx.get("customer_id"),
                    float(ms["fraud_score"]),
                    float(ms["anomaly_score"]),
                    int(bool(ms["model_review"])),
                    int(bool(ms["anomaly_review"])),
                    int(bool(aml["passthrough_review"])),
                    "; ".join(item["review_reasons"]),
                    json.dumps(item, ensure_ascii=False),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def enqueue_batch_rows(self, flagged_df: pd.DataFrame, max_items: int = 200) -> int:
        """Insert top flagged batch rows into the review queue."""
        if len(flagged_df) == 0:
            return 0
        subset = flagged_df.sort_values("fraud_score", ascending=False).head(max_items)
        now_iso = datetime.now(timezone.utc).isoformat()
        records = []
        for row in subset.to_dict("records"):
            clean_row = {
                k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
                for k, v in row.items()
            }
            records.append(
                (
                    now_iso,
                    "batch",
                    clean_row.get("step"),
                    clean_row.get("type"),
                    clean_row.get("amount"),
                    clean_row.get("nameOrig"),
                    clean_row.get("nameDest"),
                    clean_row.get("customer_id"),
                    clean_row.get("fraud_score"),
                    clean_row.get("anomaly_score"),
                    int(bool(clean_row.get("model_review"))),
                    int(bool(clean_row.get("anomaly_review"))),
                    int(bool(clean_row.get("passthrough_review"))),
                    str(clean_row.get("review_reasons") or ""),
                    json.dumps(clean_row, ensure_ascii=False),
                )
            )
        with self._lock, self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO review_queue (
                    created_at, source, step, tx_type, amount, name_orig, name_dest,
                    customer_id, fraud_score, anomaly_score, model_review,
                    anomaly_review, passthrough_review, review_reasons,
                    status, analyst_note, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', '', ?)
                """,
                records,
            )
            conn.commit()
        return len(records)

    def list_queue(
        self,
        status: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            where = "WHERE status = ?" if status and status != "all" else ""
            params: list[Any] = [status] if where else []

            total_row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM review_queue {where}", params
            ).fetchone()
            counts_rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM review_queue GROUP BY status"
            ).fetchall()
            rows = conn.execute(
                f"""
                SELECT id, created_at, source, step, tx_type, amount, name_orig, name_dest,
                       customer_id, fraud_score, anomaly_score, model_review, anomaly_review,
                       passthrough_review, review_reasons, status, analyst_note, payload_json
                FROM review_queue
                {where}
                ORDER BY id DESC
                LIMIT ? OFFSET ?
                """,
                [*params, limit, offset],
            ).fetchall()

        items = []
        for r in rows:
            item = dict(r)
            item["model_review"] = bool(item["model_review"])
            item["anomaly_review"] = bool(item["anomaly_review"])
            item["passthrough_review"] = bool(item["passthrough_review"])
            try:
                item["payload"] = json.loads(item.pop("payload_json"))
            except json.JSONDecodeError:
                item["payload"] = {}
            items.append(item)

        status_counts = {r["status"]: int(r["cnt"]) for r in counts_rows}
        return {
            "total": int(total_row["cnt"]) if total_row else 0,
            "status_counts": status_counts,
            "items": items,
        }

    def update_queue_item(self, item_id: int, status: str, analyst_note: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE review_queue SET status = ?, analyst_note = ? WHERE id = ?",
                (status, analyst_note, item_id),
            )
            conn.commit()
            if cur.rowcount == 0:
                return None
            row = conn.execute(
                """
                SELECT id, created_at, source, step, tx_type, amount, name_orig, name_dest,
                       customer_id, fraud_score, anomaly_score, model_review, anomaly_review,
                       passthrough_review, review_reasons, status, analyst_note
                FROM review_queue WHERE id = ?
                """,
                (item_id,),
            ).fetchone()
        return dict(row) if row else None

    def get_stats(self) -> dict[str, int]:
        with self._lock, self._connect() as conn:
            tx_cnt = conn.execute("SELECT COUNT(*) FROM tx_events").fetchone()[0]
            acc_cnt = conn.execute("SELECT COUNT(*) FROM account_stats").fetchone()[0]
            q_cnt = conn.execute("SELECT COUNT(*) FROM review_queue").fetchone()[0]
            pending_cnt = conn.execute(
                "SELECT COUNT(*) FROM review_queue WHERE status = 'pending'"
            ).fetchone()[0]
        return {
            "tx_events": int(tx_cnt),
            "tracked_accounts": int(acc_cnt),
            "queue_total": int(q_cnt),
            "queue_pending": int(pending_cnt),
        }

    def reset_state(self, clear_queue: bool = False) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM tx_events")
            conn.execute("DELETE FROM account_stats")
            if clear_queue:
                conn.execute("DELETE FROM review_queue")
            conn.commit()
