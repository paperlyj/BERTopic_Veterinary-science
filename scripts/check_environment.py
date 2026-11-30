#!/usr/bin/env python3
"""Check local dependencies and optional Scopus CSV headers without running analysis.

Run from any directory. Nothing is installed or downloaded. The default checks
the complete CUDA workflow; --bibliometric-only checks its bibliometric subset.
This preflight is not evidence that the scientific results were reproduced.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import importlib.metadata
import json
import platform
import sys
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Distribution names differ from import names for several packages.
BIBLIOMETRIC_DEPENDENCIES = {
    "ipython": "IPython",
    "ipykernel": "ipykernel",
    "jupyterlab": "jupyterlab",
    "nbformat": "nbformat",
    "jinja2": "jinja2",
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "matplotlib": "matplotlib",
    "matplotlib-inline": "matplotlib_inline",
    "tqdm": "tqdm",
    "pycountry": "pycountry",
    "geopandas": "geopandas",
    "networkx": "networkx",
}
MODELING_DEPENDENCIES = {
    "torch": "torch",
    "sentence-transformers": "sentence_transformers",
    "transformers": "transformers",
    "bertopic": "bertopic",
    "umap-learn": "umap",
    "hdbscan": "hdbscan",
    "scikit-learn": "sklearn",
    "gensim": "gensim",
    "joblib": "joblib",
    "statsmodels": "statsmodels",
}
OPTIONAL_DEPENDENCIES = {
    "pyarrow": "pyarrow",
    "adjustText": "adjustText",
    "ipywidgets": "ipywidgets",
}
CRITICAL_IMPORTS = {
    "numpy", "pandas", "scipy", "matplotlib", "geopandas", "networkx", "torch"
}

# Only these package versions were visible in the supplied notebook outputs.
# This is deliberately not presented as a complete original environment lock.
RECORDED_VERSIONS = {
    "torch": "2.7.1",
    "bertopic": "0.17.4",
    "umap-learn": "0.6.0",
    "hdbscan": "0.8.44",
}
REQUIRED_CSV_COLUMNS = (
    "Source title", "Year", "Document Type", "Language of Original Document",
    "EID", "DOI", "Title", "Cited by", "Abstract", "Affiliations",
    "Author Keywords", "Index Keywords",
)


def add_check(report: dict, name: str, status: str, message: str, **details) -> None:
    """Append structured diagnostics without local paths or traceback strings."""
    report["checks"].append({
        "check": name, "status": status, "message": message, **details
    })


def check_dependencies(report: dict, bibliometric_only: bool, import_all: bool) -> None:
    dependencies = dict(BIBLIOMETRIC_DEPENDENCIES)
    if not bibliometric_only:
        dependencies.update(MODELING_DEPENDENCIES)
    all_packages = {**dependencies, **OPTIONAL_DEPENDENCIES}
    installed = {}
    imported = {}

    for distribution, module_name in all_packages.items():
        required = distribution in dependencies
        entry = {"required": required, "module": module_name, "version": None}
        report["packages"][distribution] = entry
        try:
            installed_version = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            status = "ERROR" if required else (
                "WARN" if distribution == "ipywidgets" else "NOTE"
            )
            messages = {
                "pyarrow": "Optional: Parquet export will be unavailable; use CSV.",
                "adjustText": "Optional: automatic plot-label adjustment will be unavailable.",
                "ipywidgets": "Optional: notebook progress bars may emit an IProgress warning.",
            }
            add_check(report, f"package:{distribution}", status,
                      messages.get(distribution, "Required distribution is not installed."))
            continue
        except Exception as error:
            add_check(report, f"package:{distribution}",
                      "ERROR" if required else "WARN",
                      f"Cannot read installed metadata ({type(error).__name__}).")
            continue

        installed[distribution] = installed_version
        entry["version"] = installed_version
        add_check(report, f"package:{distribution}", "OK", "Distribution is installed.")

        recorded = RECORDED_VERSIONS.get(distribution)
        if recorded and installed_version.split("+", 1)[0] != recorded:
            add_check(report, f"recorded-version:{distribution}", "WARN",
                      "Version differs from the value recorded in the study notebook; "
                      "this alone does not establish incompatibility.",
                      recorded_version=recorded, installed_version=installed_version)

        if not import_all and distribution not in CRITICAL_IMPORTS:
            entry["import_status"] = "NOT_CHECKED"
            continue
        try:
            imported[distribution] = importlib.import_module(module_name)
        except Exception as error:
            entry["import_status"] = "FAILED"
            # Exception text can contain private filesystem paths. Record only its type.
            add_check(report, f"import:{distribution}", "ERROR" if required else "WARN",
                      f"Import failed ({type(error).__name__}); inspect this package locally.")
        else:
            entry["import_status"] = "PASSED"
            add_check(report, f"import:{distribution}", "OK", "Import succeeded.")

    report["required_distribution_count"] = len(dependencies)
    report["installed_required_distribution_count"] = sum(
        name in installed for name in dependencies
    )
    report["import_policy"] = "all_installed_packages" if import_all else "critical_packages"

    if bibliometric_only:
        report["cuda"] = {"status": "NOT_REQUIRED"}
        return
    torch = imported.get("torch")
    if torch is None:
        report["cuda"] = {"status": "NOT_CHECKED"}
        return  # The missing/failed torch dependency has already produced an error.
    try:
        available = bool(torch.cuda.is_available())
        runtime = getattr(torch.version, "cuda", None)
        device_count = int(torch.cuda.device_count()) if available else 0
        report["cuda"] = {
            "status": "AVAILABLE" if available else "UNAVAILABLE",
            "torch_cuda_runtime": runtime,
            "device_count": device_count,
        }
        if available:
            add_check(report, "cuda", "OK", "CUDA is available to this Python interpreter.")
        else:
            add_check(report, "cuda", "ERROR",
                      "The full notebook requires CUDA. This interpreter cannot access it; "
                      "check the CUDA-enabled PyTorch installation, driver, and kernel.")
    except Exception as error:
        report["cuda"] = {"status": "PROBE_FAILED"}
        add_check(report, "cuda", "ERROR", f"CUDA probe failed ({type(error).__name__}).")


def check_data(report: dict, requested: bool) -> None:
    if not requested:
        report["data"] = {"status": "NOT_CHECKED"}
        add_check(report, "data", "NOTE",
                  "Raw data were not checked. Use --check-data to inspect local CSV headers.")
        return

    report["data"] = {
        "status": "CHECKING", "csv_file_count": 0, "files": [],
        "required_columns": list(REQUIRED_CSV_COLUMNS),
        "scope": "UTF-8 CSV headers only; document content and counts are not validated.",
    }
    try:
        sys.path.insert(0, str(PROJECT_ROOT))
        from project_config import load_project_paths
        paths = load_project_paths()
        raw_dir = Path(paths["RAW_DIR"])
    except Exception as error:
        report["data"]["status"] = "FAILED"
        add_check(report, "data:configuration", "ERROR",
                  f"Cannot load RAW_DIR from project_config ({type(error).__name__}).")
        return
    try:
        if not raw_dir.is_dir():
            report["data"]["status"] = "FAILED"
            add_check(report, "data:directory", "ERROR", "The raw-data directory does not exist.")
            return
        files = sorted(path for path in raw_dir.glob("*.csv") if path.is_file())
    except OSError as error:
        report["data"]["status"] = "FAILED"
        add_check(report, "data:directory", "ERROR",
                  f"Cannot inspect the raw-data directory ({type(error).__name__}).")
        return

    report["data"]["csv_file_count"] = len(files)
    if not files:
        report["data"]["status"] = "FAILED"
        add_check(report, "data:files", "ERROR", "No .csv files were found in the raw-data directory.")
        return

    failed = False
    for index, path in enumerate(files, start=1):
        entry = {"file_index": index, "status": "PASSED"}
        report["data"]["files"].append(entry)
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                columns = [name.strip() for name in next(csv.reader(handle), [])]
        except (OSError, UnicodeError, csv.Error) as error:
            failed = True
            entry["status"] = "FAILED"
            add_check(report, f"data:csv-{index}", "ERROR",
                      f"Cannot read UTF-8 CSV header ({type(error).__name__}).")
            continue
        missing = sorted(set(REQUIRED_CSV_COLUMNS) - set(columns))
        duplicates = sorted(name for name, count in Counter(columns).items() if count > 1)
        entry.update(missing_columns=missing, duplicate_columns=duplicates)
        if missing or duplicates:
            failed = True
            entry["status"] = "FAILED"
            add_check(report, f"data:csv-{index}", "ERROR",
                      "CSV header does not satisfy the study input schema.",
                      missing_columns=missing, duplicate_columns=duplicates)
        else:
            add_check(report, f"data:csv-{index}", "OK", "Required CSV columns are present.")
    report["data"]["status"] = "FAILED" if failed else "PASSED"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bibliometric-only", action="store_true",
                        help="Skip topic-modeling dependencies and CUDA checks.")
    parser.add_argument("--check-data", action="store_true",
                        help="Validate every raw CSV header using project_config.RAW_DIR.")
    parser.add_argument("--import-all", action="store_true",
                        help="Import every installed dependency, not only critical packages (slower).")
    parser.add_argument("--output", type=Path, help="Optionally write a JSON report to this file.")
    args = parser.parse_args(argv)
    report = {
        "check_type": "environment_preflight",
        "analysis_reproduced": False,
        "mode": "bibliometric_only" if args.bibliometric_only else "full_workflow",
        "python_version": platform.python_version(),
        "operating_system": platform.system(),
        "architecture": platform.machine(),
        "recorded_package_versions": RECORDED_VERSIONS,
        "environment_note": "Recorded versions are partial observations, not a complete lockfile.",
        "packages": {}, "checks": [],
    }
    check_dependencies(report, args.bibliometric_only, args.import_all)
    check_data(report, args.check_data)
    counts = Counter(item["status"] for item in report["checks"])
    report["summary"] = {status: counts[status] for status in ("OK", "WARN", "NOTE", "ERROR")}
    report["passed"] = counts["ERROR"] == 0

    print(f"Veterinary workflow preflight: {report['mode']}")
    print(f"Python {report['python_version']} | {report['operating_system']} | "
          f"{report['installed_required_distribution_count']}/"
          f"{report['required_distribution_count']} required distributions installed")
    print(f"Imports: {report['import_policy']} | CUDA: {report['cuda']['status']}")
    if args.check_data:
        print(f"CSV headers: {report['data']['status']} | "
              f"{report['data']['csv_file_count']} files")
    for item in report["checks"]:
        if item["status"] != "OK":
            print(f"[{item['status']}] {item['check']}: {item['message']}")
            if item.get("missing_columns"):
                print("  Missing: " + ", ".join(item["missing_columns"]))
            if item.get("duplicate_columns"):
                print("  Duplicate: " + ", ".join(item["duplicate_columns"]))
    print("PASS" if report["passed"] else "FAIL")
    print("This checks prerequisites only; it does not reproduce or validate study results.")

    if args.output:
        try:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                   encoding="utf-8")
        except OSError as error:
            # An optional report-write failure does not change prerequisite status.
            print(f"[WARN] JSON report was not saved ({type(error).__name__}).", file=sys.stderr)
        else:
            print("JSON report saved.")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
