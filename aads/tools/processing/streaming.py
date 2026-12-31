"""Bounded scans for large numeric data and timestamped events."""

import csv

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as arrow_csv
import pyarrow.parquet as pq


def batches(path, columns, numeric=False):
    if path.suffix.lower() == ".parquet":
        with pq.ParquetFile(path) as reader:
            if set(columns) - set(reader.schema.names):
                raise ValueError("Unknown Parquet column")
            yield from reader.iter_batches(columns=columns, batch_size=32768, use_threads=False)
    elif path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig") as file:
            line = file.readline(65536)
        try:
            sep = csv.Sniffer().sniff(line, delimiters=",;|\t").delimiter
        except csv.Error:
            sep = ","
        types = {name: pa.float64() if numeric else pa.string() for name in columns}
        with arrow_csv.open_csv(
            path,
            read_options=arrow_csv.ReadOptions(use_threads=False),
            parse_options=arrow_csv.ParseOptions(delimiter=sep),
            convert_options=arrow_csv.ConvertOptions(include_columns=columns, column_types=types),
        ) as reader:
            yield from reader
    else:
        raise ValueError("Streaming requires CSV or Parquet")


def event_counts(path, column, interval):
    if not column or interval not in ("h", "D") or column == "event_count":
        raise ValueError("Provide a timestamp column and select hourly or daily event counts")
    counts = pd.Series(dtype="int64")
    for batch in batches(path, [column]):
        times = pd.to_datetime(
            batch.column(column).to_pandas(), utc=True, errors="raise", format="mixed"
        )
        if times.isna().any():
            raise ValueError("Missing timestamp in event data")
        current = times.dt.floor(interval).value_counts()
        counts = current if counts.empty else counts.add(current, fill_value=0)
        if len(counts) > 50000:
            raise ValueError("Use a shorter date range or daily intervals")
    if (
        counts.empty
        or (counts.index.max() - counts.index.min()) / pd.Timedelta(1, unit=interval) >= 50000
    ):
        raise ValueError("Expected 1 to 50000 time intervals")
    index = pd.date_range(counts.index.min(), counts.index.max(), freq=interval)
    return pd.DataFrame(
        {column: index, "event_count": counts.reindex(index, fill_value=0).astype(int).values}
    )


def numeric_batches(path, features, target):
    for batch in batches(path, features + [target], numeric=True):
        values = batch.to_pandas()[features + [target]].to_numpy(dtype=float, copy=True)
        values[~np.isfinite(values)] = np.nan
        yield values
