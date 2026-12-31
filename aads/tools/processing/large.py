"""Bounded AutoML input. Scan the complete source and retain a reproducible working set."""

from contextlib import contextmanager
import csv
import tempfile
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def large_source(path, threshold):
    if path.stat().st_size >= threshold:
        return True
    if path.suffix.lower() == ".parquet":
        with pq.ParquetFile(path) as file:
            meta = file.metadata
            return (
                sum(meta.row_group(i).total_byte_size for i in range(meta.num_row_groups))
                >= threshold
            )
    if path.suffix.lower() == ".xlsx":
        from zipfile import ZipFile

        with ZipFile(path) as workbook:
            return sum(f.file_size for f in workbook.infolist()) >= threshold
    return False


@contextmanager
def source(path):
    with (
        tempfile.TemporaryDirectory() as tmp,
        duckdb.connect(
            config={
                "threads": 1,
                "memory_limit": "192MB",
                "temp_directory": tmp,
                "preserve_insertion_order": True,
            }
        ) as db,
    ):
        db.execute("SET enable_progress_bar=false")
        if path.suffix.lower() == ".xlsx":
            from openpyxl import load_workbook

            book = load_workbook(path, read_only=True, data_only=True)
            try:
                path = Path(tmp) / "sheet.csv"
                with path.open("w", newline="", encoding="utf8") as stream:
                    csv.writer(stream).writerows(book.worksheets[0].values)
            finally:
                book.close()
        if path.suffix.lower() == ".parquet":
            relation = db.read_parquet(str(path), hive_partitioning=False)
        else:
            relation = db.read_csv(str(path), parallel=False, sample_size=65536)
        yield relation


def scan(path, seed, limit, temporal=False, time_column=None):
    """Uniform priority reservoir or most recent consecutive observations by timestamp."""
    with source(path) as relation:
        cols = relation.columns
        limit = min(limit, max(1, 500000 // len(cols)))
        if temporal and not time_column:
            dates = [
                c
                for c, t in zip(cols, relation.types)
                if any(k in c.lower() for k in ("date", "time"))
                or str(t).startswith(("DATE", "TIMESTAMP"))
            ]
            if len(dates) != 1:
                raise ValueError("Specify one timestamp column for forecasting")
            time_column = dates[0]
        if temporal and time_column not in cols:
            raise ValueError("Unknown time column")
        stats = {c: {"missing": 0} for c in cols}
        rng = np.random.default_rng(seed)
        kept = None
        priorities = None
        count = 0
        reader = relation.to_arrow_reader(max(1, min(32768, 1000000 // len(cols))))
        for block in reader:
            count += len(block)
            for field, values in zip(block.schema, block.columns):
                info = stats[field.name]
                if pa.types.is_floating(field.type):
                    values = pc.if_else(pc.is_finite(values), values, None)
                info["missing"] += values.null_count
                if (
                    pa.types.is_integer(field.type) or pa.types.is_floating(field.type)
                ) and values.null_count < len(values):
                    bounds = pc.min_max(values).as_py()
                    info["min"] = min(info.get("min", bounds["min"]), bounds["min"])
                    info["max"] = max(info.get("max", bounds["max"]), bounds["max"])
                    info["sum"] = (
                        info.get("sum", 0.0) + pc.sum(values.cast(pa.float64(), safe=False)).as_py()
                    )
            if temporal:
                timestamps = pd.to_datetime(
                    block.column(time_column).to_pandas(), utc=True, format="mixed"
                )
                if timestamps.isna().any():
                    raise ValueError("Missing forecast timestamp")
                keys = timestamps.to_numpy(dtype="datetime64[ns]").view("i8")
            else:
                keys = rng.random(len(block))
            if kept is not None:
                keys = np.concatenate((priorities, keys))
                block = pa.Table.from_batches([kept, block]).combine_chunks().to_batches()[0]
            # Also cap retained variable-width data.
            limit = min(limit, max(1, int(16 * 1024**2 * len(block) / max(block.nbytes, 1))))
            idx = (
                np.argpartition(keys, -limit)[-limit:]
                if len(keys) > limit
                else np.arange(len(keys))
            )
            priorities, kept = keys[idx], block.take(idx)
        if kept is None:
            raise ValueError("Empty dataset")
        for info in stats.values():
            if "sum" in info:
                mean = info.pop("sum") / (count - info["missing"])
                info["mean"] = mean if np.isfinite(mean) else None
        frame = kept.take(np.argsort(priorities)).to_pandas()
        frame.replace([np.inf, -np.inf], np.nan, inplace=True)
        return frame, {
            "source_rows": count,
            "working_rows": len(frame),
            "time_column": time_column if temporal else None,
            "selection": "latest timestamps" if temporal else "uniform reservoir",
            "seed": seed,
            "columns": stats,
        }
