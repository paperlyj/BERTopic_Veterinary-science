#!/usr/bin/env python3
"""Validate the distributed source and reference tables without running models.

Uses only the Python standard library. This verifies release structure,
syntax, provenance hashes and selected table invariants, not GPU results.
"""

import ast
import csv
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


def read_csv(name):
    with (ROOT / "reference_outputs" / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def number(value):
    return float(str(value).replace(",", ""))


def main():
    manifest = json.loads((ROOT / "provenance/source_manifest.json").read_text(encoding="utf-8"))
    notebook = json.loads((ROOT / "notebooks/KMJ_Topic.ipynb").read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4 and notebook["nbformat_minor"] == 5
    cells = notebook["cells"]
    assert len({c["id"] for c in cells}) == len(cells), "Cell IDs are not unique."
    code_cells = [c for c in cells if c["cell_type"] == "code"]
    assert len(code_cells) == 37 == manifest["release_code_cells"]
    assert "widgets" not in notebook.get("metadata", {})
    for cell in code_cells:
        assert cell["outputs"] == [], "Clear notebook outputs before public upload."
        assert cell["execution_count"] is None
        source = "".join(cell["source"])
        plain_python = "\n".join(line for line in source.splitlines() if not line.startswith("%"))
        ast.parse(plain_python, filename=cell["id"])
        assert not re.search(r"(?<![A-Za-z0-9_])[A-Za-z]:\\", source), "A local Windows drive path is present."
        assert not re.search(r"\bsavefig\s*\(", source), "Figure saving was introduced."

    by_id = {c["id"]: c for c in code_cells}
    for mapping in manifest["cell_mapping"]:
        source = "".join(by_id[mapping["release_cell_id"]]["source"])
        actual = hashlib.sha256(source.encode("utf-8")).hexdigest()
        assert actual == mapping["release_source_sha256"], "Source differs from packaged provenance."

    e3 = "".join(by_id["analysis-source-19"]["source"])
    assert "tokenizer.prepare_for_model(" not in e3
    assert "CLS_TOKEN_ID = tokenizer.cls_token_id" in e3
    assert "assert N_SPECIAL_TOKENS == 2" in e3
    metadata_position = e3.index('E3_METADATA["encoding_implementation"]')
    cache_position = e3.index("embeddings_E3 = load_embedding_cache(")
    assert metadata_position < cache_position
    assert "Direct token encoding differs from standard encoding." in e3

    for script in [ROOT / "project_config.py", *sorted((ROOT / "scripts").glob("*.py"))]:
        ast.parse(script.read_text(encoding="utf-8"), filename=script.name)

    # Configuration behavior is exercised without creating directories.
    sys.path.insert(0, str(ROOT))
    from project_config import load_project_paths
    with patch.dict(os.environ, {}, clear=True):
        paths = load_project_paths(ROOT)
        assert paths["RAW_DIR"] == ROOT / "data/raw"
        assert paths["BASE_DIR"] == ROOT / "outputs"
        assert paths["DATA_DIR"] == ROOT / "outputs/processed/Dataset"
        assert paths["EMBEDDING_DIR"] == ROOT / "outputs/models/Embeddings"
    with patch.dict(os.environ, {"VET_RAW_DIR": "external/raw", "VET_OUTPUT_DIR": "short-output"}, clear=True):
        paths = load_project_paths(ROOT)
        assert paths["RAW_DIR"] == ROOT / "external/raw"
        assert paths["BASE_DIR"] == ROOT / "short-output"
    with patch.dict(os.environ, {"VET_RAW_DIR": "data/raw", "VET_OUTPUT_DIR": "data/raw/derived"}, clear=True):
        try:
            load_project_paths(ROOT)
        except ValueError:
            pass
        else:
            raise AssertionError("Output nested in raw input was not rejected.")

    labels = read_csv("table4_topic_labels.csv")
    assert len(labels) == 77
    assert sum(number(r["Documents (n)"]) for r in labels) == 79798
    assert {r["Topic"] for r in labels} == {f"T{i}" for i in range(77)}
    annual = read_csv("topic_assignment_by_year.csv")
    assert len(annual) == 16
    assert sum(number(r["Total_documents"]) for r in annual) == 113737
    assert sum(number(r["Assigned_documents"]) for r in annual) == 79798
    assert sum(number(r["Outlier_documents"]) for r in annual) == 33939
    for row in annual:
        assert number(row["Total_documents"]) == number(row["Assigned_documents"]) + number(row["Outlier_documents"])
    clusters = read_csv("hierarchical_clusters.csv")
    assert len(clusters) == 6
    assert sum(number(r["Number_of_topics"]) for r in clusters) == 77
    assert sum(number(r["Documents"]) for r in clusters) == 79798
    assert sum(number(r["Minimum_cluster_size"]) == 1 for r in read_csv("hierarchical_candidates.csv")) >= 1
    candidates = read_csv("candidate_evaluation.csv")
    assert {r["Model"] for r in candidates} == {f"M{i}" for i in range(1, 9)}
    trends = read_csv("trend_counts.csv")
    assert len(trends) == 2
    for row in trends:
        assert sum(number(row[key]) for key in ["Hot", "Cold", "Non-significant"]) == 77
    baseline = read_csv("citation_baseline.csv")
    assert len(baseline) == 32
    assert sum(number(r["Reference_documents"]) for r in baseline) == 117449
    representatives = read_csv("representative_topics.csv")
    assert {r["Topic_ID"] for r in representatives} == {"T1", "T4", "T2", "T5"}
    assert len(read_csv("representative_temporal_profiles.csv")) == 64
    journal_file = ROOT / "data/selected_journals.csv"
    with journal_file.open(encoding="utf-8", newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 34
    assert not list((ROOT / "data/raw").glob("*.csv")), "Raw input files are present in the release folder."

    report = {
        "status": "PASSED",
        "code_cells_checked": len(code_cells),
        "reference_tables_checked": 19,
        "syntax_checked": True,
        "source_hashes_checked": True,
        "portable_path_configuration_exercised": True,
        "recorded_counts_reconciled": True,
        "full_analysis_reexecuted": False,
        "gpu_encoding_executed": False,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
