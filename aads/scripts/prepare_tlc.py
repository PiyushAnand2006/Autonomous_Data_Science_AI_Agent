"""Convert the four NYC TLC 2023 yellow taxi Parquet files to one ordered CSV."""
import datetime as dt
import hashlib
import sys
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.csv as csv
import pyarrow.parquet as pq


def convert(root):
    rows = 0
    output_path = root / "trips.csv"
    with output_path.open("xb") as output:
        for month in range(1, 5):
            src = root / f"yellow_tripdata_2023-{month:02}.parquet"
            with src.open("rb") as source:
                print(src.name, hashlib.file_digest(source, "sha256").hexdigest())
            with pq.ParquetFile(src) as parquet:
                for batch in parquet.iter_batches(batch_size=32768, use_threads=False):
                    t = batch.column("tpep_pickup_datetime")
                    selected = pc.and_(pc.greater_equal(t, dt.datetime(2023, month, 1)),
                                       pc.less(t, dt.datetime(2023, month+1, 1)))
                    batch = batch.filter(selected)
                    csv.write_csv(batch, output, write_options=csv.WriteOptions(include_header=not rows))
                    rows += batch.num_rows
    print(rows, "rows,", output_path.stat().st_size, "bytes")


if __name__ == "__main__":
    convert(Path(sys.argv[1]))
