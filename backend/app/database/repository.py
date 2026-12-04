"""
backend/app/database/repository.py
==================================
Delegates SQLite analysis history operations to the shared history_db.py module.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from history_db import (  # noqa: E402
    DEFAULT_DB_PATH,
    init_db,
    save_analysis_record,
    list_analysis_records,
    get_analysis_record,
    get_history_summary,
    clear_analysis_history,
)

__all__ = [
    "DEFAULT_DB_PATH",
    "init_db",
    "save_analysis_record",
    "list_analysis_records",
    "get_analysis_record",
    "get_history_summary",
    "clear_analysis_history",
]
