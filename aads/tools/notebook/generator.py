"""
AADS Notebook Generator Tool — creates structured, human-readable, executable Jupyter Notebooks.
"""

from __future__ import annotations

from typing import Any, Optional

from aads.core.state import RunState


def _make_code_cell(source_code: str) -> dict[str, Any]:
    """Create a Jupyter v4 format code cell dictionary."""
    lines = [line + "\n" for line in source_code.strip().split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def _make_markdown_cell(markdown_text: str) -> dict[str, Any]:
    """Create a Jupyter v4 format markdown cell dictionary."""
    lines = [line + "\n" for line in markdown_text.strip().split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


def build_project_notebook(
    state: RunState,
    raw_data_filename: str = "original_dataset.csv",
    best_model_name: str = "RandomForestClassifier",
    top_models: Optional[list[dict[str, Any]]] = None,
    run_options: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Inspect the exact run without rewriting any training artifacts."""
    cells = [_make_markdown_cell(f"# AUDAS analysis\n\nSelected model: {best_model_name}")]
    def section(title, source):
        cells.extend([_make_markdown_cell("## " + title), _make_code_cell(source)])

    section("Run directory", """from pathlib import Path
import json
import pandas as pd
root = Path.cwd().parent
def read_json(path):
    return json.loads((root / path).read_text(encoding="utf8")) if (root / path).exists() else {}
""")
    section("Source data (first 1,000 rows)", f"""source = root / "01_Raw_Data" / {raw_data_filename!r}
if source.exists():
    if source.suffix.lower() == '.parquet':
        from pyarrow.parquet import ParquetFile
        data = next(ParquetFile(source).iter_batches(batch_size=1000)).to_pandas()
    elif source.suffix.lower() in ('.xlsx', '.xls'):
        data = pd.read_excel(source, nrows=1000)
    else:
        try:
            data = pd.read_csv(source, nrows=1000, sep=None, engine='python')
        except UnicodeDecodeError:
            data = pd.read_csv(source, nrows=1000, sep=None, engine='python', encoding='latin-1')
else:
    data = pd.DataFrame()
print(data.shape)
data.head()""")
    section("Missing values in preview", "data.isna().sum().sort_values(ascending=False)")
    section("Quality issues", "read_json('10_Metadata/data_quality_report.json')")
    section("Cleaning decisions", f"""cleaned = root / '02_Cleaned_Data/cleaned_dataset.parquet'
df_cleaned = pd.read_parquet(cleaned) if cleaned.exists() else data.drop(columns={state.columns_to_drop!r}, errors='ignore')
df_cleaned.describe(include='all') if len(df_cleaned.columns) else None""")
    section("Split and calibration", "read_json('10_Metadata/split.json'), read_json('02_Cleaned_Data/calibration.json')")
    section("Full-source statistics", "read_json('10_Metadata/source_scan.json')")
    section("Event aggregation", "read_json('10_Metadata/events.json')")
    section("Leakage review", "read_json('10_Metadata/leakage_audit.json')")
    section("Model inputs", """for path in sorted((root / '04_ML_Ready_Data').glob('X_*encoded.parquet')):
    print(path.name, pd.read_parquet(path).shape)""")
    section("Validation leaderboard", "pd.DataFrame(read_json('06_Models/model_comparison.json'))")
    section("Independent test results", "read_json('08_Reports/model_report.json')")
    section("Exported models", "read_json('06_Models/model_metadata.json')")
    cells.append(_make_markdown_cell("## Reproduce training\nRun the following from the AUDAS environment with a new output directory. AI suggestions may vary.\n\n" +
        "    from aads.agents.orchestrator import AADSOrchestrator\n    from aads.core.config import AADSConfig\n    config = AADSConfig(**" + repr(run_options or {}) + ")\n    result = AADSOrchestrator(config=config, storage_root=root.parent).run_pipeline(source, " +
        repr(state.user_objective) + ", " + repr(state.target_column) + ")"))
    return {"nbformat": 4, "nbformat_minor": 4, "metadata": {}, "cells": cells}
