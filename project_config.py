"""Portable directory configuration for the 34-journal veterinary workflow.

Set VET_RAW_DIR or VET_OUTPUT_DIR before starting Jupyter to use other locations.
Relative overrides are resolved against this project directory.
"""

import os
from pathlib import Path


def _resolve_path(value, root):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def load_project_paths(project_root=None):
    """Return paths without creating directories or reading research data."""
    default_root = Path(__file__).resolve().parent
    root = _resolve_path(
        project_root or os.environ.get("VET_PROJECT_ROOT", str(default_root)),
        default_root,
    )
    raw = _resolve_path(os.environ.get("VET_RAW_DIR", "data/raw"), root)
    output_root = _resolve_path(os.environ.get("VET_OUTPUT_DIR", "outputs"), root)
    if raw == output_root or raw in output_root.parents:
        raise ValueError("VET_OUTPUT_DIR must be outside the raw input directory.")
    processed = output_root / "processed"
    models = output_root / "models"
    return {
        "PROJECT_ROOT": root,
        "RAW_DIR": raw,
        "BASE_DIR": output_root,
        "OUTPUT_DIR": processed,
        "DATA_DIR": processed / "Dataset",
        "TABLE_DIR": output_root / "tables",
        "MODEL_DIR": models,
        "FIGURE_DIR": output_root / "figures",
        "EMBEDDING_DIR": models / "Embeddings",
    }
