"""
history_db.py
=============
Persistent SQLite storage for FraudLens Transaction Analysis History.

Stores only essential analysis metadata and top feature-attribution summaries
without persisting unnecessary raw feature vectors or sensitive cardholder data.
"""

import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "data" / "analysis_history.db"


def _resolve_db_path(db_path: Optional[Union[str, Path]] = None) -> Path:
    if db_path is not None:
        return Path(db_path)
    env_path = os.environ.get("FRAUDLENS_DB_PATH", "").strip()
    return Path(env_path) if env_path else DEFAULT_DB_PATH


def _connect(db_path: Optional[Union[str, Path]] = None) -> sqlite3.Connection:
    path = _resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


def init_db(db_path: Optional[Union[str, Path]] = None) -> None:
    """Initializes the SQLite analysis_history table if it does not exist."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analysis_history (
                analysis_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                source_label TEXT NOT NULL,
                transaction_amount REAL NOT NULL,
                model_used TEXT NOT NULL,
                model_key TEXT NOT NULL,
                predicted_class INTEGER NOT NULL,
                prediction_label TEXT NOT NULL,
                fraud_probability REAL NOT NULL,
                threshold REAL NOT NULL,
                alt_model_label TEXT,
                alt_prediction_label TEXT,
                alt_fraud_probability REAL,
                top_factors_json TEXT
            )
            """
        )
        conn.commit()


def save_analysis_record(
    transaction_amount: float,
    model_used: str,
    model_key: str,
    predicted_class: int,
    prediction_label: str,
    fraud_probability: float,
    threshold: float,
    source_label: str = "Custom Input",
    alt_model_label: Optional[str] = None,
    alt_prediction_label: Optional[str] = None,
    alt_fraud_probability: Optional[float] = None,
    top_factors: Optional[List[Dict[str, Any]]] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> str:
    """
    Persists a single transaction analysis result and returns its unique analysis_id.
    """
    init_db(db_path)
    now_utc = datetime.now(timezone.utc)
    analysis_id = f"ANL-{now_utc.strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
    timestamp_iso = now_utc.strftime("%Y-%m-%d %H:%M:%S UTC")

    safe_factors = []
    if top_factors:
        for item in top_factors[:5]:
            safe_factors.append(
                {
                    "feature": str(item.get("feature", "")),
                    "contribution": round(float(item.get("contribution", 0.0)), 4),
                    "direction": str(item.get("direction", "")),
                }
            )

    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO analysis_history (
                analysis_id, timestamp, source_label, transaction_amount,
                model_used, model_key, predicted_class, prediction_label,
                fraud_probability, threshold, alt_model_label,
                alt_prediction_label, alt_fraud_probability, top_factors_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                analysis_id,
                timestamp_iso,
                str(source_label),
                float(transaction_amount),
                str(model_used),
                str(model_key),
                int(predicted_class),
                str(prediction_label),
                float(fraud_probability),
                float(threshold),
                str(alt_model_label) if alt_model_label is not None else None,
                str(alt_prediction_label) if alt_prediction_label is not None else None,
                float(alt_fraud_probability) if alt_fraud_probability is not None else None,
                json.dumps(safe_factors),
            ),
        )
        conn.commit()
    return analysis_id


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    try:
        d["top_factors"] = json.loads(d.get("top_factors_json") or "[]")
    except json.JSONDecodeError:
        d["top_factors"] = []
    return d


def list_analysis_records(
    search_query: str = "",
    prediction_filter: str = "All",
    limit: int = 200,
    db_path: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """
    Retrieves analysis history sorted newest-first, supporting text search
    (ID, source, model, amount) and prediction filtering ('All', 'Fraud', 'Legitimate').
    """
    init_db(db_path)
    clauses = []
    params: List[Any] = []

    if prediction_filter in ("Fraud", "Legitimate"):
        clauses.append("prediction_label = ?")
        params.append(prediction_filter)

    q = (search_query or "").strip()
    if q:
        like_q = f"%{q}%"
        clauses.append(
            "(analysis_id LIKE ? OR source_label LIKE ? OR model_used LIKE ? "
            "OR prediction_label LIKE ? OR CAST(transaction_amount AS TEXT) LIKE ?)"
        )
        params.extend([like_q, like_q, like_q, like_q, like_q])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"""
        SELECT * FROM analysis_history
        {where_sql}
        ORDER BY timestamp DESC, rowid DESC
        LIMIT ?
    """
    params.append(int(limit))

    with _connect(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_analysis_record(
    analysis_id: str,
    db_path: Optional[Union[str, Path]] = None,
) -> Optional[Dict[str, Any]]:
    """Fetches a single analysis record by its unique analysis_id."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM analysis_history WHERE analysis_id = ?",
            (str(analysis_id),),
        ).fetchone()
    return _row_to_dict(row) if row is not None else None


def get_history_summary(
    recent_limit: int = 5,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Computes live application statistics from persisted analysis history
    for the Overview dashboard.
    """
    init_db(db_path)
    with _connect(db_path) as conn:
        agg = conn.execute(
            """
            SELECT
                COUNT(*) AS total_analyzed,
                COALESCE(SUM(CASE WHEN predicted_class = 1 THEN 1 ELSE 0 END), 0) AS fraud_count,
                COALESCE(SUM(CASE WHEN predicted_class = 0 THEN 1 ELSE 0 END), 0) AS legit_count,
                COALESCE(AVG(fraud_probability), 0.0) AS avg_fraud_prob
            FROM analysis_history
            """
        ).fetchone()

        recent_rows = conn.execute(
            """
            SELECT * FROM analysis_history
            ORDER BY timestamp DESC, rowid DESC
            LIMIT ?
            """,
            (int(recent_limit),),
        ).fetchall()

        trend_rows = conn.execute(
            """
            SELECT analysis_id, timestamp, predicted_class, fraud_probability, transaction_amount, model_used
            FROM analysis_history
            ORDER BY timestamp ASC, rowid ASC
            LIMIT 100
            """
        ).fetchall()

    total = int(agg["total_analyzed"])
    fraud = int(agg["fraud_count"])
    legit = int(agg["legit_count"])
    fraud_rate = (fraud / total) * 100.0 if total > 0 else 0.0

    return {
        "total_analyzed": total,
        "fraud_count": fraud,
        "legit_count": legit,
        "fraud_rate_pct": fraud_rate,
        "avg_fraud_prob": float(agg["avg_fraud_prob"]),
        "recent_records": [_row_to_dict(r) for r in recent_rows],
        "trend_records": [dict(r) for r in trend_rows],
    }


def clear_analysis_history(db_path: Optional[Union[str, Path]] = None) -> int:
    """Deletes all records from analysis_history and returns the count deleted."""
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM analysis_history")
        conn.commit()
        return int(cur.rowcount or 0)
