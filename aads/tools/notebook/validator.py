"""
AADS Notebook Validator Tool — programmatically executes Jupyter Notebooks top-to-bottom
in an isolated namespace to verify syntax, execution correctness, and reproducibility.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from aads.core.logging import get_logger
from aads.core.schemas import NotebookValidationResult

logger = get_logger(__name__)


def validate_and_execute_notebook(
    notebook_path: str | Path,
    working_dir: str | Path | None = None,
    expected_sha256: str | None = None,
) -> NotebookValidationResult:
    """Execute all code cells of a Jupyter Notebook in sequence to validate execution.

    Args:
        notebook_path: Absolute or relative path to the .ipynb file.
        working_dir: Directory to set as cwd during execution (e.g. 05_Notebook/).
        expected_sha256: When provided, the notebook file is executed only if its
            SHA-256 digest matches — proving the content is still exactly what the
            pipeline generated (no external modification since write time).

    Returns:
        NotebookValidationResult indicating success, executed cell count, duration, and errors.
    """
    nb_path = Path(notebook_path).resolve()
    if not nb_path.exists():
        return NotebookValidationResult(
            success=False,
            executed_cells=0,
            total_cells=0,
            duration_seconds=0.0,
            errors=[f"Notebook file not found: {nb_path}"],
        )

    if expected_sha256 is not None:
        actual_sha256 = hashlib.sha256(nb_path.read_bytes()).hexdigest()
        if actual_sha256 != expected_sha256:
            return NotebookValidationResult(
                success=False,
                executed_cells=0,
                total_cells=0,
                duration_seconds=0.0,
                errors=[
                    "Notebook hash mismatch — file changed since generation "
                    f"(expected {expected_sha256[:12]}, got {actual_sha256[:12]}); execution skipped."
                ],
            )

    try:
        data = json.loads(nb_path.read_text(encoding="utf-8"))
    except Exception as e:
        return NotebookValidationResult(
            success=False,
            executed_cells=0,
            total_cells=0,
            duration_seconds=0.0,
            errors=[f"Invalid notebook JSON format: {e}"],
        )

    cells = data.get("cells", [])
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    total_code_cells = len(code_cells)

    # Set working directory to notebook's parent folder so relative paths resolve
    target_cwd = Path(working_dir).resolve() if working_dir else nb_path.parent

    import subprocess
    import sys

    start_time = time.perf_counter()
    errors = []
    executed_count = 0
    # A private cwd and interpreter prevent interference with other requests.
    try:
        source = "\n".join("".join(cell["source"]) for cell in code_cells)
        source = f"import os, sys\nos.chdir(sys.argv[1])\n{source}"
        subprocess.run([sys.executable, "-I", "-X", "utf8", "-", str(target_cwd)], input=source,
                       capture_output=True, encoding="utf8", timeout=120, check=True)
        executed_count = total_code_cells
    except subprocess.CalledProcessError as exc:
        errors.append(exc.stderr[-1500:])
    except (OSError, subprocess.TimeoutExpired) as exc:
        errors.append(str(exc))

    duration = round(time.perf_counter() - start_time, 4)
    success = (len(errors) == 0) and (executed_count == total_code_cells or total_code_cells == 0)

    result = NotebookValidationResult(
        success=success,
        executed_cells=executed_count,
        total_cells=total_code_cells,
        duration_seconds=duration,
        errors=errors,
        validated_at=datetime.utcnow(),
    )

    logger.info(
        "notebook_validation_finished",
        success=success,
        executed_cells=executed_count,
        total_cells=total_code_cells,
        duration=duration,
    )
    return result
