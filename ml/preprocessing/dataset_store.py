"""
ml/preprocessing/dataset_store.py
=================================
Memory-conscious streaming dataset indexer and explorer store for creditcard.csv.

Builds and caches:
- Compact JSON metadata (summary stats, exact duplicate count, amount histogram,
  preview rows, and 50-row sample batch export).
- Binary uint64 byte-offset index for O(1) single-row lookups without retaining
  the full 284,807-row DataFrame in RAM.
"""

import array
import csv
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import struct
from typing import Any, Dict, List
import numpy as np
import pandas as pd

from data_utils import REQUIRED_COLUMNS
from ml.preprocessing.pipeline import compute_amount_payload_from_arrays
from model import TRANSACTION_FEATURE_ORDER

CACHE_SCHEMA_VERSION = 1
DEFAULT_CHUNK_SIZE = 5000
PREVIEW_LIMIT = 100


def _resolve_cache_dir() -> Path:
    custom = os.environ.get("FRAUDLENS_CACHE_DIR", "").strip()
    if custom:
        return Path(custom)
    return Path("/tmp/fraudlens_cache")


def _format_preview_row(row_index: int, col_to_idx: Dict[str, int], values: Any) -> Dict[str, Any]:
    """Formats a single row into the Dataset Explorer JSON shape."""
    item = {"row_index": int(row_index)}
    for col in TRANSACTION_FEATURE_ORDER:
        item[col] = round(float(values[col_to_idx[col]]), 6)
    item["Class"] = int(float(values[col_to_idx["Class"]]))
    return item


class DatasetStore:
    """Provides low-memory access to dataset stats, previews, and single-row lookups."""

    def __init__(
        self,
        csv_path: Path,
        offsets_path: Path,
        header: List[str],
        summary: Dict[str, Any],
        amount_distribution: Dict[str, Any],
        preview: Dict[str, List[Dict[str, Any]]],
        sample_batch_rows: List[Dict[str, float]],
    ) -> None:
        self.csv_path = Path(csv_path)
        self.offsets_path = Path(offsets_path)
        self.header = list(header)
        self._col_to_idx = {col: idx for idx, col in enumerate(self.header)}
        self.summary = summary
        self.amount_distribution = amount_distribution
        self.preview = preview
        self.sample_batch_rows = sample_batch_rows
        self.total_rows = int(summary["total_rows"])

    @classmethod
    def load_or_build(
        cls,
        csv_path: Path,
        chunksize: int = DEFAULT_CHUNK_SIZE,
    ) -> "DatasetStore":
        """Loads cached metadata/index when valid, or builds them via streaming scan."""
        resolved_csv = Path(csv_path).resolve()
        stat = resolved_csv.stat()
        cache_dir = _resolve_cache_dir()
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_key = hashlib.sha1(str(resolved_csv).encode("utf-8")).hexdigest()[:16]
        meta_path = cache_dir / f"{cache_key}.meta.json"
        offsets_path = cache_dir / f"{cache_key}.offsets.u64"

        if meta_path.is_file() and offsets_path.is_file():
            try:
                with open(meta_path, "r", encoding="utf-8") as mf:
                    meta = json.load(mf)
                total_rows = int(meta.get("summary", {}).get("total_rows", -1))
                if (
                    meta.get("version") == CACHE_SCHEMA_VERSION
                    and meta.get("file_size") == int(stat.st_size)
                    and meta.get("mtime_ns") == int(stat.st_mtime_ns)
                    and total_rows > 0
                    and offsets_path.stat().st_size == total_rows * 8
                ):
                    return cls(
                        csv_path=resolved_csv,
                        offsets_path=offsets_path,
                        header=meta["header"],
                        summary=meta["summary"],
                        amount_distribution=meta["amount_distribution"],
                        preview=meta["preview"],
                        sample_batch_rows=meta["sample_batch_rows"],
                    )
            except Exception:
                pass

        return cls._build_streaming_artifacts(
            csv_path=resolved_csv,
            stat=stat,
            meta_path=meta_path,
            offsets_path=offsets_path,
            chunksize=chunksize,
        )

    @classmethod
    def _build_streaming_artifacts(
        cls,
        csv_path: Path,
        stat: os.stat_result,
        meta_path: Path,
        offsets_path: Path,
        chunksize: int,
    ) -> "DatasetStore":
        tmp_offsets = offsets_path.with_suffix(f".u64.{os.getpid()}.tmp")
        tmp_meta = meta_path.with_suffix(f".json.{os.getpid()}.tmp")

        try:
            # Pass 1: Build binary uint64 byte-offset index for O(1) row seeks (< 1 MB RAM)
            header: List[str] = []
            offset_count = 0
            with open(csv_path, "rb") as raw_f, open(tmp_offsets, "wb") as off_f:
                header_bytes = raw_f.readline()
                if not header_bytes:
                    raise ValueError(f"[ERROR] The CSV file at '{csv_path}' is completely empty.")
                header = next(csv.reader([header_bytes.decode("utf-8").strip()]))
                missing_columns = [col for col in REQUIRED_COLUMNS if col not in header]
                if missing_columns:
                    raise ValueError(
                        f"[ERROR] Invalid dataset format! Missing {len(missing_columns)} required column(s):\n"
                        f"  {missing_columns}\n"
                        f"Expected 31 columns: Time, V1 through V28, Amount, and Class."
                    )

                buf = array.array("Q")
                pos = raw_f.tell()
                while True:
                    line = raw_f.readline()
                    if not line:
                        break
                    if line.strip():
                        buf.append(pos)
                        offset_count += 1
                        if len(buf) >= 10_000:
                            buf.tofile(off_f)
                            del buf[:]
                    pos = raw_f.tell()
                if buf:
                    buf.tofile(off_f)
                    del buf[:]

            if offset_count == 0:
                raise ValueError(f"[ERROR] The dataset at '{csv_path}' contains 0 rows.")

            col_to_idx = {col: idx for idx, col in enumerate(header)}
            seen_digests = set()
            duplicate_rows = 0
            total_rows = 0
            missing_values = 0
            legit_count = 0
            fraud_count = 0

            legit_amount_chunks: List[np.ndarray] = []
            fraud_amount_chunks: List[np.ndarray] = []

            preview_all: List[Dict[str, Any]] = []
            preview_legit: List[Dict[str, Any]] = []
            preview_fraud: List[Dict[str, Any]] = []
            sample_fraud_rows: List[Dict[str, float]] = []
            sample_legit_rows: List[Dict[str, float]] = []

            # Pass 2: Stream CSV in small chunks to compute exact stats, duplicates, & previews
            for chunk in pd.read_csv(csv_path, chunksize=chunksize, low_memory=True):
                if chunk.empty:
                    continue

                unique_labels = set(chunk["Class"].dropna().unique())
                if not unique_labels.issubset({0, 1}):
                    invalid_labels = unique_labels - {0, 1}
                    raise ValueError(
                        f"[ERROR] Target column 'Class' contains unexpected non-binary labels: {invalid_labels}.\n"
                        f"Expected binary labels: 0 (Legitimate) and 1 (Fraudulent)."
                    )

                chunk_len = len(chunk)
                missing_values += int(chunk.isnull().sum().sum())

                cls_arr = chunk["Class"].to_numpy()
                legit_mask = cls_arr == 0
                fraud_mask = cls_arr == 1
                legit_count += int(legit_mask.sum())
                fraud_count += int(fraud_mask.sum())

                amt_arr = chunk["Amount"].to_numpy(dtype=np.float64)
                if legit_mask.any():
                    legit_amount_chunks.append(amt_arr[legit_mask])
                if fraud_mask.any():
                    fraud_amount_chunks.append(amt_arr[fraud_mask])

                # Capture previews & sample batch rows without retaining full chunks
                need_all = len(preview_all) < PREVIEW_LIMIT
                need_legit = len(preview_legit) < PREVIEW_LIMIT
                need_fraud = len(preview_fraud) < PREVIEW_LIMIT
                if need_all or need_legit or need_fraud:
                    for local_idx, row_vals in enumerate(chunk.itertuples(index=False, name=None)):
                        global_idx = total_rows + local_idx
                        row_cls = int(row_vals[col_to_idx["Class"]])
                        if len(preview_all) < PREVIEW_LIMIT:
                            preview_all.append(_format_preview_row(global_idx, col_to_idx, row_vals))
                        if row_cls == 0 and len(preview_legit) < PREVIEW_LIMIT:
                            preview_legit.append(_format_preview_row(global_idx, col_to_idx, row_vals))
                            if len(sample_legit_rows) < 40:
                                sample_legit_rows.append(
                                    {col: float(row_vals[col_to_idx[col]]) for col in TRANSACTION_FEATURE_ORDER}
                                )
                        elif row_cls == 1 and len(preview_fraud) < PREVIEW_LIMIT:
                            preview_fraud.append(_format_preview_row(global_idx, col_to_idx, row_vals))
                            if len(sample_fraud_rows) < 10:
                                sample_fraud_rows.append(
                                    {col: float(row_vals[col_to_idx[col]]) for col in TRANSACTION_FEATURE_ORDER}
                                )

                # Exact duplicate count using 16-byte blake2b over canonical float64 rows
                arr = chunk.to_numpy(dtype=np.float64, copy=False)
                if not arr.flags["C_CONTIGUOUS"]:
                    arr = np.ascontiguousarray(arr)
                if np.any(arr == -0.0) or np.isnan(arr).any():
                    arr = arr.copy()
                    arr[arr == 0.0] = 0.0
                    arr[np.isnan(arr)] = -9.99999999999e123
                raw_bytes = memoryview(arr.data).cast("B")
                stride = arr.shape[1] * 8
                for i in range(chunk_len):
                    digest = hashlib.blake2b(
                        raw_bytes[i * stride : (i + 1) * stride],
                        digest_size=16,
                    ).digest()
                    if digest in seen_digests:
                        duplicate_rows += 1
                    else:
                        seen_digests.add(digest)

                total_rows += chunk_len
                del chunk, arr, raw_bytes

            del seen_digests
            gc.collect()

            if total_rows != offset_count:
                raise RuntimeError(
                    f"Dataset offset index mismatch: indexed {offset_count} lines vs parsed {total_rows} rows."
                )

            all_legit_amounts = np.concatenate(legit_amount_chunks) if legit_amount_chunks else np.array([], dtype=np.float64)
            all_fraud_amounts = np.concatenate(fraud_amount_chunks) if fraud_amount_chunks else np.array([], dtype=np.float64)
            del legit_amount_chunks, fraud_amount_chunks

            legit_percentage = (legit_count / total_rows) * 100.0 if total_rows > 0 else 0.0
            fraud_percentage = (fraud_count / total_rows) * 100.0 if total_rows > 0 else 0.0
            ratio_num = round(legit_count / max(1, fraud_count), 2)

            summary = {
                "total_rows": int(total_rows),
                "total_transactions": int(total_rows),
                "total_columns": int(len(header)),
                "missing_values": int(missing_values),
                "duplicate_rows": int(duplicate_rows),
                "legit_count": int(legit_count),
                "fraud_count": int(fraud_count),
                "legit_percentage": float(legit_percentage),
                "fraud_percentage": float(fraud_percentage),
                "imbalance_ratio": f"1 : {ratio_num}",
            }

            amount_distribution = compute_amount_payload_from_arrays(all_legit_amounts, all_fraud_amounts)
            del all_legit_amounts, all_fraud_amounts
            gc.collect()

            preview = {
                "all": preview_all,
                "legitimate": preview_legit,
                "fraud": preview_fraud,
            }
            sample_batch_rows = sample_fraud_rows + sample_legit_rows

            meta_payload = {
                "version": CACHE_SCHEMA_VERSION,
                "file_size": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
                "header": header,
                "summary": summary,
                "amount_distribution": amount_distribution,
                "preview": preview,
                "sample_batch_rows": sample_batch_rows,
            }

            with open(tmp_meta, "w", encoding="utf-8") as mf:
                json.dump(meta_payload, mf)

            tmp_offsets.replace(offsets_path)
            tmp_meta.replace(meta_path)

            return cls(
                csv_path=csv_path,
                offsets_path=offsets_path,
                header=header,
                summary=summary,
                amount_distribution=amount_distribution,
                preview=preview,
                sample_batch_rows=sample_batch_rows,
            )
        finally:
            for p in (tmp_offsets, tmp_meta):
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass

    def read_row_and_class(self, row_index: int) -> tuple:
        """Reads a single transaction row by byte-offset in O(1) without loading the full CSV."""
        idx = int(row_index)
        if idx < 0 or idx >= self.total_rows:
            raise ValueError(f"row_index {row_index} is out of bounds (0..{self.total_rows - 1}).")

        with open(self.offsets_path, "rb") as off_f:
            off_f.seek(idx * 8)
            raw_off = off_f.read(8)
        if len(raw_off) != 8:
            raise ValueError(f"Offset index missing entry for row_index {idx}.")

        byte_offset = struct.unpack("<Q", raw_off)[0]
        with open(self.csv_path, "rb") as csv_f:
            csv_f.seek(byte_offset)
            line_bytes = csv_f.readline()

        tokens = next(csv.reader([line_bytes.decode("utf-8").strip()]))
        features = {col: float(tokens[self._col_to_idx[col]]) for col in TRANSACTION_FEATURE_ORDER}
        cls_val = int(float(tokens[self._col_to_idx["Class"]]))
        return features, cls_val

    def get_sample_transaction(self, row_index: int) -> Dict[str, Any]:
        features, cls_val = self.read_row_and_class(row_index)
        return {
            "row_index": int(row_index),
            "features": features,
            "isolated_ground_truth": cls_val,
            "isolated_ground_truth_label": "Fraud" if cls_val == 1 else "Legitimate",
        }

    def get_preview_rows(self, class_filter: str = "all", limit: int = 25) -> List[Dict[str, Any]]:
        safe_limit = max(1, min(int(limit), PREVIEW_LIMIT))
        bucket = self.preview.get(class_filter, self.preview["all"])
        return list(bucket[:safe_limit])

    def generate_sample_batch_csv(self) -> str:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(TRANSACTION_FEATURE_ORDER)
        for row in self.sample_batch_rows:
            writer.writerow([row[col] for col in TRANSACTION_FEATURE_ORDER])
        return buf.getvalue()
