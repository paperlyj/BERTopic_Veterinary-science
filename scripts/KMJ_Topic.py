# -*- coding: utf-8 -*-
"""Companion script for notebooks/KMJ_Topic.ipynb.

The notebook is the preferred interactive entry point. This script contains
the same analysis code in percent-cell format; execution performs the full
analysis and requires the data and CUDA environment described in README.md.
"""

def _run_notebook_magic(name, argument):
    from IPython import get_ipython
    shell = get_ipython()
    if shell is not None:
        shell.run_line_magic(name, argument)

# %% [markdown]
# # Veterinary science: 34-journal bibliometric and BERTopic analysis
# 
# This public-source notebook was prepared from KMJ_Topic.ipynb supplied by the researcher.
# It retains the analysis order and study parameters while removing stored outputs and
# personal paths, and integrating the successful E3 encoding repair.
# 
# Read ../README.md before execution. The raw Scopus exports and model weights are not
# bundled. Run code cells from top to bottom in the configured Python environment.
# The study-specific topic labels are tied to the original fitted model.
# 
# Recorded reference: 117,449 bibliometric documents; 113,737 topic-eligible documents;
# E2 / MiniLM-512; M3; 77 topics; 79,798 assigned and 33,939 unassigned documents.
# These are prior recorded results, not a new execution of this release.
# 
# Figures are displayed only. Numeric tables, datasets and model caches are written to
# the local outputs directory. See ../reference_outputs/ for selected aggregate tables
# extracted from the supplied notebook's saved outputs.

# %% [markdown]
# ## 1. Configuration and data preparation
# 
# Place the original Scopus CSV exports in data/raw/ or set VET_RAW_DIR. Project output paths are configured centrally; the original personal drive path has been removed.

# %%
import os
import gc
import pandas as pd
import numpy as np

from pathlib import Path
from tqdm.auto import tqdm
from IPython.display import display

# ==================================================
# Directory configuration
# ==================================================

# Portable project paths; see project_config.py and README.md.
import os
import sys
from pathlib import Path

if os.environ.get("VET_PROJECT_ROOT"):
    _project_candidates = [Path(os.environ["VET_PROJECT_ROOT"]).expanduser().resolve()]
else:
    _project_candidates = []
    if "__file__" in globals():
        _script_directory = Path(__file__).resolve().parent
        _project_candidates.extend([_script_directory, *_script_directory.parents])
    _project_candidates.extend([Path.cwd(), *Path.cwd().parents])

PROJECT_ROOT = next(
    (p for p in _project_candidates if (p / "project_config.py").is_file()),
    None,
)
if PROJECT_ROOT is None:
    raise FileNotFoundError(
        "Cannot find project_config.py. Start Jupyter from the 34_journals "
        "directory or set VET_PROJECT_ROOT to that directory."
    )
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from project_config import load_project_paths
globals().update(load_project_paths(PROJECT_ROOT))

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==================================================
# Identify CSV files
# ==================================================

csv_files = sorted(RAW_DIR.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError("No Scopus CSV files found. Put the input files in data/raw/ or set VET_RAW_DIR before starting Jupyter.")

print(f"Raw data directory : {RAW_DIR}")
print(f"Output directory   : {OUTPUT_DIR}")
print(f"Number of CSV files: {len(csv_files):,}")

total_size = sum(f.stat().st_size for f in csv_files)

print(f"Total file size    : {total_size / 1024**3:.2f} GB")

# %%
# ==================================================
# Load and merge Scopus CSV files
# ==================================================

dataframes = []
file_summary = []

for file in tqdm(csv_files, desc="Loading Scopus datasets"):

    df_temp = pd.read_csv(
        file,
        encoding="utf-8-sig",
        dtype=str,
        low_memory=False
    )

    # Standardize column names
    df_temp.columns = df_temp.columns.str.strip()

    # Record original file name
    df_temp["Source_file"] = file.name

    dataframes.append(df_temp)

    file_summary.append({
        "File": file.name,
        "Documents": len(df_temp),
        "Columns": len(df_temp.columns),
        "Size_MB": round(file.stat().st_size / 1024**2, 2)
    })

# Merge all datasets
df_raw = pd.concat(
    dataframes,
    ignore_index=True,
    sort=False
)

# Release temporary memory
del dataframes
del df_temp
gc.collect()

# ==================================================
# File-level summary
# ==================================================

df_file_summary = pd.DataFrame(file_summary)

display(df_file_summary)

print("=" * 60)
print("SCOPUS DATA MERGING SUMMARY")
print("=" * 60)
print(f"Number of files       : {len(csv_files):,}")
print(f"Total documents       : {len(df_raw):,}")
print(f"Total columns         : {df_raw.shape[1]:,}")
print(f"Memory usage          : "
      f"{df_raw.memory_usage(deep=True).sum() / 1024**3:.2f} GB")
print("=" * 60)

# ==================================================
# Dataset inspection
# ==================================================

print("\nAvailable columns:")
print(df_raw.columns.tolist())

display(df_raw.head(3))

# ==================================================
# Journal-level distribution before filtering
# ==================================================

if "Source title" in df_raw.columns:

    journal_counts = (
        df_raw["Source title"]
        .value_counts()
        .rename_axis("Journal")
        .reset_index(name="Documents")
    )

    print(f"\nNumber of unique journal titles: "
          f"{len(journal_counts):,}")

    display(journal_counts)

# ==================================================
# Annual publication distribution
# ==================================================

if "Year" in df_raw.columns:

    year_counts = (
        df_raw["Year"]
        .value_counts()
        .sort_index()
        .rename_axis("Year")
        .reset_index(name="Documents")
    )

    display(year_counts)

# %%
# ==================================================
# Cell 3. Journal filtering and title standardization
# ==================================================

import re
import unicodedata

# ==================================================
# 1. Target journals (n = 34)
# ==================================================

TARGET_JOURNALS = [
    "Annual Review of Animal Biosciences",
    "Animal Nutrition",
    "Animal Health Research Reviews",
    "Lab Animal",
    "Pakistan Veterinary Journal",
    "Fish & Shellfish Immunology",
    "Animal",
    "Veterinary Quarterly",
    "Veterinary Research",
    "Medical Mycology",
    "Journal of Animal Science and Technology",
    "Porcine Health Management",
    "Animals",
    "BMC Veterinary Research",
    "Frontiers in Veterinary Science",
    "Animal Welfare",
    "Theriogenology",
    "Preventive Veterinary Medicine",
    "Veterinary Microbiology",
    "Journal of Animal Physiology and Animal Nutrition",
    "Veterinary Record",
    "Avian Pathology",
    "Veterinary Journal",
    "Irish Veterinary Journal",
    "Veterinary Sciences",
    "Veterinary Parasitology",
    "Transboundary and Emerging Diseases",
    "Animal Reproduction Science",
    "Journal of Feline Medicine and Surgery",
    "Applied Animal Behaviour Science",
    "Italian Journal of Animal Science",
    "Zoonoses and Public Health",
    "Veterinary Anaesthesia and Analgesia",
    "Comparative Immunology, Microbiology and Infectious Diseases"
]

assert len(TARGET_JOURNALS) == 34

# ==================================================
# 2. Journal title normalization
# ==================================================

def normalize_journal(title):

    if pd.isna(title):
        return ""

    title = unicodedata.normalize("NFKC", str(title))
    title = title.casefold().strip()

    # Standardize ampersands
    title = title.replace("&", " and ")

    # Remove punctuation
    title = re.sub(r"[^\w\s]", " ", title)

    # Remove leading article
    title = re.sub(r"^the\s+", "", title)

    # Standardize whitespace
    title = re.sub(r"\s+", " ", title).strip()

    return title


# ==================================================
# 3. Construct journal mapping dictionary
# ==================================================

journal_mapping = {
    normalize_journal(journal): journal
    for journal in TARGET_JOURNALS
}

# Known or potential journal title variants
journal_aliases = {
    "The Veterinary Journal":
        "Veterinary Journal",

    "Lab Animal (NY)":
        "Lab Animal",

    "Lab Animal (New York)":
        "Lab Animal",

    "Veterinary Anesthesia and Analgesia":
        "Veterinary Anaesthesia and Analgesia",

    "Fish and Shellfish Immunology":
        "Fish & Shellfish Immunology",

    "Comparative Immunology Microbiology and Infectious Diseases":
        "Comparative Immunology, Microbiology and Infectious Diseases"
}

for alias, canonical in journal_aliases.items():

    journal_mapping[normalize_journal(alias)] = canonical


# ==================================================
# 4. Check source title column
# ==================================================

if "Source title" not in df_raw.columns:
    raise KeyError("'Source title' column not found.")


# ==================================================
# 5. Normalize and map journal titles
# ==================================================

n_raw = len(df_raw)

df_raw["Journal_normalized"] = (
    df_raw["Source title"]
    .map(normalize_journal)
)

df_raw["Journal"] = (
    df_raw["Journal_normalized"]
    .map(journal_mapping)
)

# Exact matching after normalization
matched_mask = df_raw["Journal"].notna()

df_filtered = df_raw.loc[matched_mask].copy()

n_filtered = len(df_filtered)
n_excluded = n_raw - n_filtered


# ==================================================
# 6. Excluded journal summary
# ==================================================

df_excluded_journals = (
    df_raw.loc[~matched_mask, "Source title"]
    .fillna("[Missing source title]")
    .value_counts()
    .rename_axis("Excluded journal")
    .reset_index(name="Documents")
)


# ==================================================
# 7. Included journal summary
# ==================================================

df_journal_summary = (
    df_filtered["Journal"]
    .value_counts()
    .reindex(TARGET_JOURNALS, fill_value=0)
    .rename_axis("Journal")
    .reset_index(name="Documents")
    .sort_values("Documents", ascending=False)
    .reset_index(drop=True)
)

df_journal_summary.insert(
    0,
    "Rank",
    np.arange(1, len(df_journal_summary) + 1)
)

df_journal_summary["Proportion (%)"] = (
    df_journal_summary["Documents"]
    / max(n_filtered, 1) * 100
).round(2)


# ==================================================
# 8. Identify missing target journals
# ==================================================

missing_journals = (
    df_journal_summary.loc[
        df_journal_summary["Documents"] == 0,
        "Journal"
    ]
    .tolist()
)


# ==================================================
# 9. Filtering summary
# ==================================================

print("=" * 70)
print("JOURNAL FILTERING SUMMARY")
print("=" * 70)

print(f"Target journals          : {len(TARGET_JOURNALS):,}")
print(f"Original journal titles  : {df_raw['Source title'].nunique():,}")
print(f"Matched journals         : {df_filtered['Journal'].nunique():,}")
print(f"Missing target journals  : {len(missing_journals):,}")

print("-" * 70)

print(f"Original documents       : {n_raw:,}")
print(f"Retained documents       : {n_filtered:,}")
print(f"Excluded documents       : {n_excluded:,}")
print(f"Retention rate           : {n_filtered / max(n_raw, 1) * 100:.2f}%")

print("=" * 70)


# ==================================================
# 10. Display included journals
# ==================================================

print("\n[Included journals]")

display(df_journal_summary)


# ==================================================
# 11. Display excluded journals
# ==================================================

print("\n[Excluded journals]")

if not df_excluded_journals.empty:
    display(df_excluded_journals.head(50))
else:
    print("No excluded journals.")


# ==================================================
# 12. Display missing target journals
# ==================================================

print("\n[Missing target journals]")

if missing_journals:

    for journal in missing_journals:
        print(f"- {journal}")

else:
    print("All 34 target journals were identified.")


# ==================================================
# 13. Annual publication distribution
# ==================================================

df_annual_summary = (
    pd.to_numeric(df_filtered["Year"], errors="coerce")
    .dropna()
    .astype(int)
    .value_counts()
    .sort_index()
    .rename_axis("Year")
    .reset_index(name="Documents")
)

print("\n[Annual publication distribution]")

display(df_annual_summary)


# ==================================================
# 14. Export quality-control summaries
# ==================================================

df_journal_summary.to_csv(
    OUTPUT_DIR / "01_Included_Journal_Summary.csv",
    index=False,
    encoding="utf-8-sig"
)

df_excluded_journals.to_csv(
    OUTPUT_DIR / "02_Excluded_Journal_Summary.csv",
    index=False,
    encoding="utf-8-sig"
)

df_annual_summary.to_csv(
    OUTPUT_DIR / "03_Annual_Publication_Summary.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nJournal filtering completed.")
print(f"Filtered dataset shape: {df_filtered.shape}")

# %%
# ==================================================
# Cell 4. Publication year, document type,
#         and language filtering
# ==================================================

START_YEAR = 2010
END_YEAR = 2025

TARGET_DOCUMENT_TYPES = ["article", "review"]
TARGET_LANGUAGE = "english"

# ==================================================
# 1. Check required columns
# ==================================================

required_columns = [
    "Year",
    "Document Type",
    "Language of Original Document"
]

missing_columns = [
    col for col in required_columns
    if col not in df_filtered.columns
]

if missing_columns:
    raise KeyError(
        f"Required columns not found: {missing_columns}"
    )

# ==================================================
# 2. Initialize filtering dataset
# ==================================================

df_eligible = df_filtered.copy()

filtering_summary = []

n_initial = len(df_eligible)

filtering_summary.append({
    "Step": "Journal filtering (34 journals)",
    "Input": len(df_raw),
    "Retained": n_initial,
    "Excluded": len(df_raw) - n_initial
})

# ==================================================
# 3. Publication year filtering
# ==================================================

n_before = len(df_eligible)

df_eligible["Year"] = pd.to_numeric(
    df_eligible["Year"],
    errors="coerce"
)

year_mask = df_eligible["Year"].between(
    START_YEAR,
    END_YEAR,
    inclusive="both"
)

df_eligible = df_eligible.loc[year_mask].copy()

df_eligible["Year"] = df_eligible["Year"].astype(int)

n_after = len(df_eligible)

filtering_summary.append({
    "Step": "Publication year (2010–2025)",
    "Input": n_before,
    "Retained": n_after,
    "Excluded": n_before - n_after
})

# ==================================================
# 4. Document type filtering
# ==================================================

n_before = len(df_eligible)

df_eligible["Document Type"] = (
    df_eligible["Document Type"]
    .astype("string")
    .str.strip()
    .str.lower()
)

document_type_mask = (
    df_eligible["Document Type"]
    .isin(TARGET_DOCUMENT_TYPES)
)

df_eligible = df_eligible.loc[
    document_type_mask
].copy()

df_eligible["Document Type"] = (
    df_eligible["Document Type"]
    .str.capitalize()
)

n_after = len(df_eligible)

filtering_summary.append({
    "Step": "Document type (Article and Review)",
    "Input": n_before,
    "Retained": n_after,
    "Excluded": n_before - n_after
})

# ==================================================
# 5. Language filtering
# ==================================================

n_before = len(df_eligible)

df_eligible["Language of Original Document"] = (
    df_eligible["Language of Original Document"]
    .astype("string")
    .str.strip()
    .str.lower()
)

language_mask = (
    df_eligible["Language of Original Document"]
    .eq(TARGET_LANGUAGE)
    .fillna(False)
)

df_eligible = df_eligible.loc[
    language_mask
].copy()

df_eligible["Language of Original Document"] = "English"

n_after = len(df_eligible)

filtering_summary.append({
    "Step": "Language (English)",
    "Input": n_before,
    "Retained": n_after,
    "Excluded": n_before - n_after
})

df_eligible = df_eligible.reset_index(drop=True)

# ==================================================
# 6. Filtering summary
# ==================================================

df_filtering_summary = pd.DataFrame(
    filtering_summary
)

df_filtering_summary["Retention (%)"] = (
    df_filtering_summary["Retained"]
    / df_filtering_summary["Input"]
    .replace(0, np.nan)
    * 100
).round(2)

print("=" * 70)
print("DOCUMENT ELIGIBILITY FILTERING SUMMARY")
print("=" * 70)

print(f"Initial merged documents : {len(df_raw):,}")
print(f"After journal filtering  : {n_initial:,}")
print(f"Eligible documents       : {len(df_eligible):,}")
print(f"Excluded in Cell 4       : {n_initial - len(df_eligible):,}")
print(f"Total excluded documents : {len(df_raw) - len(df_eligible):,}")
print(f"Number of journals       : {df_eligible['Journal'].nunique():,}")

if not df_eligible.empty:
    print(
        f"Publication period       : "
        f"{df_eligible['Year'].min()}–"
        f"{df_eligible['Year'].max()}"
    )

print("=" * 70)

display(df_filtering_summary)

# ==================================================
# 7. Document type distribution
# ==================================================

df_document_type_summary = (
    df_eligible["Document Type"]
    .value_counts()
    .rename_axis("Document Type")
    .reset_index(name="Documents")
)

df_document_type_summary["Proportion (%)"] = (
    df_document_type_summary["Documents"]
    / max(len(df_eligible), 1)
    * 100
).round(2)

print("\n[Document type distribution]")

display(df_document_type_summary)

# ==================================================
# 8. Annual publication distribution
# ==================================================

df_annual_eligible = pd.crosstab(
    df_eligible["Year"],
    df_eligible["Document Type"]
)

df_annual_eligible = df_annual_eligible.reindex(
    index=range(START_YEAR, END_YEAR + 1),
    columns=["Article", "Review"],
    fill_value=0
)

df_annual_eligible["Total"] = (
    df_annual_eligible.sum(axis=1)
)

df_annual_eligible = (
    df_annual_eligible
    .reset_index()
)

print("\n[Annual publication distribution]")

display(df_annual_eligible)

# ==================================================
# 9. Journal-level publication distribution
# ==================================================

df_journal_eligible = pd.crosstab(
    df_eligible["Journal"],
    df_eligible["Document Type"]
)

df_journal_eligible = df_journal_eligible.reindex(
    index=TARGET_JOURNALS,
    columns=["Article", "Review"],
    fill_value=0
)

df_journal_eligible["Total"] = (
    df_journal_eligible.sum(axis=1)
)

df_journal_eligible = (
    df_journal_eligible
    .sort_values("Total", ascending=False)
    .reset_index()
)

print("\n[Journal-level publication distribution]")

display(df_journal_eligible)

# ==================================================
# 10. Export quality-control summaries
# ==================================================

df_filtering_summary.to_csv(
    OUTPUT_DIR / "04_Filtering_Summary.csv",
    index=False,
    encoding="utf-8-sig"
)

df_document_type_summary.to_csv(
    OUTPUT_DIR / "05_Document_Type_Summary.csv",
    index=False,
    encoding="utf-8-sig"
)

df_annual_eligible.to_csv(
    OUTPUT_DIR / "06_Annual_Eligible_Documents.csv",
    index=False,
    encoding="utf-8-sig"
)

df_journal_eligible.to_csv(
    OUTPUT_DIR / "07_Journal_Eligible_Documents.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# 11. Final validation
# ==================================================

assert df_eligible["Year"].between(
    START_YEAR, END_YEAR
).all()

assert df_eligible["Document Type"].isin(
    ["Article", "Review"]
).all()

assert df_eligible[
    "Language of Original Document"
].eq("English").all()

assert df_eligible["Journal"].isin(
    TARGET_JOURNALS
).all()

gc.collect()

print("\nAll eligibility checks passed.")
print(f"Eligible dataset shape: {df_eligible.shape}")
print("Cell 4 completed successfully.")

# %%
# ==================================================
# Cell 5. Duplicate detection and removal
# ==================================================

import re
import unicodedata

# ==================================================
# 1. Initialize dataset
# ==================================================

df_dedup = df_eligible.copy()

n_initial = len(df_dedup)

duplicate_summary = []
duplicate_records = []

# ==================================================
# 2. Check required columns
# ==================================================

required_columns = [
    "EID",
    "DOI",
    "Title",
    "Year",
    "Journal",
    "Cited by"
]

missing_columns = [
    col for col in required_columns
    if col not in df_dedup.columns
]

if missing_columns:
    raise KeyError(
        f"Required columns not found: {missing_columns}"
    )

# ==================================================
# 3. Identifier and title normalization
# ==================================================

def normalize_identifier(value):

    if pd.isna(value):
        return pd.NA

    value = str(value).strip().casefold()

    if value in ["", "nan", "none", "null", "n/a"]:
        return pd.NA

    return value


def normalize_doi(value):

    value = normalize_identifier(value)

    if pd.isna(value):
        return pd.NA

    value = re.sub(
        r"^(https?://(dx\.)?doi\.org/|doi:\s*)",
        "",
        value
    ).strip()

    if not re.match(r"^10\.\d{4,9}/\S+$", value):
        return pd.NA

    return value


def normalize_title(value):

    if pd.isna(value):
        return pd.NA

    value = unicodedata.normalize(
        "NFKC", str(value)
    )

    value = value.casefold().strip()

    value = re.sub(r"[^\w\s]", " ", value)
    value = re.sub(r"\s+", " ", value).strip()

    if not value:
        return pd.NA

    return value


df_dedup["_EID_key"] = (
    df_dedup["EID"]
    .map(normalize_identifier)
)

df_dedup["_DOI_key"] = (
    df_dedup["DOI"]
    .map(normalize_doi)
)

df_dedup["_Title_key"] = (
    df_dedup["Title"]
    .map(normalize_title)
)

# ==================================================
# 4. Metadata completeness assessment
# ==================================================

metadata_columns = [
    "Authors",
    "Author full names",
    "Author(s) ID",
    "Title",
    "Abstract",
    "Author Keywords",
    "Index Keywords",
    "Affiliations",
    "Authors with affiliations",
    "DOI",
    "EID",
    "Cited by"
]

metadata_columns = [
    col for col in metadata_columns
    if col in df_dedup.columns
]

df_dedup["_Metadata_score"] = 0

for col in metadata_columns:

    valid_mask = (
        df_dedup[col]
        .astype("string")
        .str.strip()
        .ne("")
        .fillna(False)
    )

    df_dedup["_Metadata_score"] += (
        valid_mask.astype(int)
    )

# Preserve citation information
df_dedup["Cited by"] = pd.to_numeric(
    df_dedup["Cited by"],
    errors="coerce"
)

# Prioritize complete metadata
df_dedup = (
    df_dedup
    .sort_values(
        by=["_Metadata_score", "Cited by"],
        ascending=[False, False],
        na_position="last",
        kind="stable"
    )
    .reset_index(drop=True)
)

# ==================================================
# 5. Duplicate removal function
# ==================================================

def remove_duplicates(
    df,
    subset,
    valid_mask,
    criterion
):

    n_before = len(df)

    duplicate_mask = pd.Series(
        False,
        index=df.index
    )

    duplicate_mask.loc[valid_mask] = (
        df.loc[valid_mask]
        .duplicated(
            subset=subset,
            keep="first"
        )
    )

    removed = df.loc[duplicate_mask].copy()

    removed["Duplicate criterion"] = criterion

    retained = df.loc[~duplicate_mask].copy()

    duplicate_summary.append({
        "Criterion": criterion,
        "Input": n_before,
        "Duplicates removed": len(removed),
        "Retained": len(retained)
    })

    if not removed.empty:
        duplicate_records.append(removed)

    print(
        f"{criterion:<30}: "
        f"{len(removed):>8,} duplicates removed"
    )

    return retained.reset_index(drop=True)


# ==================================================
# 6. Duplicate removal by EID
# ==================================================

print("=" * 70)
print("DUPLICATE DETECTION AND REMOVAL")
print("=" * 70)

df_dedup = remove_duplicates(
    df=df_dedup,
    subset=["_EID_key"],
    valid_mask=df_dedup["_EID_key"].notna(),
    criterion="Scopus EID"
)

# ==================================================
# 7. Duplicate removal by DOI
# ==================================================

df_dedup = remove_duplicates(
    df=df_dedup,
    subset=["_DOI_key"],
    valid_mask=df_dedup["_DOI_key"].notna(),
    criterion="DOI"
)

# ==================================================
# 8. Conservative title-based duplicate detection
# ==================================================

title_subset = [
    "_Title_key",
    "Year",
    "Journal"
]

title_valid_mask = (
    df_dedup["_Title_key"].notna()
    & df_dedup["Year"].notna()
    & df_dedup["Journal"].notna()
)

title_candidates = df_dedup.loc[
    title_valid_mask
    & df_dedup.duplicated(
        subset=title_subset,
        keep=False
    )
].copy()

# Automatically remove title-based duplicates only
# when the group contains no conflicting identifiers.

safe_duplicate_indices = []

for _, group in title_candidates.groupby(
    title_subset,
    sort=False
):

    n_eid = group["_EID_key"].nunique(
        dropna=True
    )

    n_doi = group["_DOI_key"].nunique(
        dropna=True
    )

    if n_eid <= 1 and n_doi <= 1:

        safe_duplicate_indices.extend(
            group.index[1:].tolist()
        )

title_duplicate_mask = (
    df_dedup.index.isin(safe_duplicate_indices)
)

removed_title = df_dedup.loc[
    title_duplicate_mask
].copy()

removed_title["Duplicate criterion"] = (
    "Title + Year + Journal"
)

n_before = len(df_dedup)

df_dedup = df_dedup.loc[
    ~title_duplicate_mask
].copy()

duplicate_summary.append({
    "Criterion": "Title + Year + Journal",
    "Input": n_before,
    "Duplicates removed": len(removed_title),
    "Retained": len(df_dedup)
})

if not removed_title.empty:
    duplicate_records.append(removed_title)

print(
    f"{'Title + Year + Journal':<30}: "
    f"{len(removed_title):>8,} duplicates removed"
)

# ==================================================
# 9. Remaining title conflicts for manual review
# ==================================================

remaining_title_mask = (
    df_dedup["_Title_key"].notna()
    & df_dedup.duplicated(
        subset=title_subset,
        keep=False
    )
)

df_title_conflicts = (
    df_dedup.loc[remaining_title_mask]
    .sort_values(title_subset)
    .copy()
)

# ==================================================
# 10. Duplicate removal summary
# ==================================================

df_duplicate_summary = pd.DataFrame(
    duplicate_summary
)

n_final = len(df_dedup)
n_removed = n_initial - n_final

print("-" * 70)

print(f"Eligible documents       : {n_initial:,}")
print(f"Total duplicates removed : {n_removed:,}")
print(f"Unique documents         : {n_final:,}")
print(f"Remaining title conflicts: {len(df_title_conflicts):,}")

print(
    f"Duplicate ratio          : "
    f"{n_removed / max(n_initial, 1) * 100:.4f}%"
)

print("=" * 70)

display(df_duplicate_summary)

# ==================================================
# 11. Citation data quality check
# ==================================================

citation_missing = df_dedup["Cited by"].isna().sum()
citation_negative = df_dedup["Cited by"].lt(0).sum()

print("\n[Citation data quality]")

print(f"Missing citation values : {citation_missing:,}")
print(f"Negative citation values: {citation_negative:,}")
print(f"Zero-cited documents    : "
      f"{df_dedup['Cited by'].eq(0).sum():,}")

display(
    df_dedup["Cited by"]
    .describe(
        percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    )
    .to_frame()
)

# ==================================================
# 12. Export duplicate records and QC summaries
# ==================================================

df_duplicate_summary.to_csv(
    OUTPUT_DIR / "08_Duplicate_Removal_Summary.csv",
    index=False,
    encoding="utf-8-sig"
)

if duplicate_records:

    df_removed_duplicates = pd.concat(
        duplicate_records,
        ignore_index=True
    )

    df_removed_duplicates.to_csv(
        OUTPUT_DIR / "09_Removed_Duplicate_Records.csv",
        index=False,
        encoding="utf-8-sig"
    )

else:

    df_removed_duplicates = pd.DataFrame()

df_title_conflicts.to_csv(
    OUTPUT_DIR / "10_Title_Conflicts_for_Review.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# 13. Construct unique bibliographic dataset
# ==================================================

temporary_columns = [
    "_EID_key",
    "_DOI_key",
    "_Title_key",
    "_Metadata_score"
]

df_unique = (
    df_dedup
    .drop(columns=temporary_columns)
    .sort_values(["Year", "Journal", "Title"])
    .reset_index(drop=True)
)

# Assign internal document ID
df_unique["Document_ID"] = [
    f"VET_{i:07d}"
    for i in range(1, len(df_unique) + 1)
]

# ==================================================
# 14. Final validation
# ==================================================

assert len(df_unique) == n_initial - n_removed

assert df_unique["Document_ID"].is_unique

assert df_unique["Journal"].isin(
    TARGET_JOURNALS
).all()

assert df_unique["Year"].between(
    START_YEAR,
    END_YEAR
).all()

# ==================================================
# 15. Release temporary memory
# ==================================================

del df_dedup
del duplicate_records
del title_candidates

gc.collect()

print("\nDuplicate removal completed.")
print(f"Unique dataset shape: {df_unique.shape}")
print("Cell 5 completed successfully.")

# %%
# ==================================================
# Cell 6. Text preprocessing and
#         BERTopic corpus construction
# ==================================================

import re
import html
import unicodedata

# ==================================================
# 1. Text eligibility criteria
# ==================================================

MIN_TITLE_WORDS = 3
MIN_ABSTRACT_WORDS = 20

required_columns = [
    "Document_ID",
    "Title",
    "Abstract",
    "Year",
    "Journal",
    "Document Type",
    "Cited by"
]

missing_columns = [
    col for col in required_columns
    if col not in df_unique.columns
]

if missing_columns:
    raise KeyError(
        f"Required columns not found: {missing_columns}"
    )

# ==================================================
# 2. Construct bibliometric dataset
# ==================================================

df_biblio = df_unique.copy()

n_biblio = len(df_biblio)

# ==================================================
# 3. Text normalization function
# ==================================================

MISSING_TEXT_VALUES = {
    "",
    "nan",
    "none",
    "null",
    "n/a",
    "[no abstract available]",
    "no abstract available",
    "abstract not available",
    "no abstract"
}


def clean_text(value):

    if pd.isna(value):
        return ""

    text = str(value)

    # Decode HTML entities
    text = html.unescape(text)

    # Normalize Unicode characters
    text = unicodedata.normalize("NFKC", text)

    # Remove common HTML/XML formatting tags
    text = re.sub(
        r"</?(?:p|div|span|b|i|em|strong|"
        r"sup|sub|br|italic|bold|jats:[\w-]+)"
        r"\b[^>]*>",
        " ",
        text,
        flags=re.IGNORECASE
    )

    # Remove invisible formatting characters
    text = re.sub(
        r"[\u200b\u200c\u200d\ufeff]",
        "",
        text
    )

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Handle missing-text placeholders
    if text.casefold() in MISSING_TEXT_VALUES:
        return ""

    return text


# ==================================================
# 4. Clean titles and abstracts
# ==================================================

tqdm.pandas(desc="Cleaning titles")

df_biblio["Title_clean"] = (
    df_biblio["Title"]
    .progress_apply(clean_text)
)

tqdm.pandas(desc="Cleaning abstracts")

df_biblio["Abstract_clean"] = (
    df_biblio["Abstract"]
    .progress_apply(clean_text)
)

# ==================================================
# 5. Calculate word counts
# ==================================================

df_biblio["Title_word_count"] = (
    df_biblio["Title_clean"]
    .str.split()
    .str.len()
    .astype("int32")
)

df_biblio["Abstract_word_count"] = (
    df_biblio["Abstract_clean"]
    .str.split()
    .str.len()
    .astype("int32")
)

# ==================================================
# 6. Evaluate text eligibility
# ==================================================

title_valid = (
    df_biblio["Title_word_count"]
    >= MIN_TITLE_WORDS
)

abstract_valid = (
    df_biblio["Abstract_word_count"]
    >= MIN_ABSTRACT_WORDS
)

topic_eligible = (
    title_valid & abstract_valid
)

df_biblio["BERTopic_eligible"] = topic_eligible

# Record exclusion reasons
df_biblio["Text_exclusion_reason"] = np.select(
    [
        ~title_valid & ~abstract_valid,
        ~title_valid,
        ~abstract_valid
    ],
    [
        "Insufficient title and abstract",
        "Insufficient title",
        "Insufficient abstract"
    ],
    default="Eligible"
)

# ==================================================
# 7. Construct BERTopic corpus
# ==================================================

df_topic = (
    df_biblio.loc[topic_eligible]
    .copy()
    .reset_index(drop=True)
)

# Combine title and abstract
# Preserve original linguistic context

df_topic["Text"] = (
    df_topic["Title_clean"]
    + "\n\n"
    + df_topic["Abstract_clean"]
)

df_topic["Text_word_count"] = (
    df_topic["Title_word_count"]
    + df_topic["Abstract_word_count"]
)

n_topic = len(df_topic)
n_excluded = n_biblio - n_topic

# ==================================================
# 8. Extract excluded documents
# ==================================================

df_text_excluded = (
    df_biblio.loc[
        ~topic_eligible,
        [
            "Document_ID",
            "EID",
            "DOI",
            "Journal",
            "Year",
            "Document Type",
            "Title",
            "Title_word_count",
            "Abstract_word_count",
            "Text_exclusion_reason"
        ]
    ]
    .copy()
    .reset_index(drop=True)
)

# ==================================================
# 9. Text preprocessing summary
# ==================================================

df_text_summary = pd.DataFrame({
    "Criterion": [
        "Unique bibliographic documents",
        "Missing title",
        "Missing abstract",
        "Insufficient title (<3 words)",
        "Insufficient abstract (<20 words)",
        "Total excluded from BERTopic",
        "Final BERTopic corpus"
    ],
    "Documents": [
        n_biblio,
        df_biblio["Title_clean"].eq("").sum(),
        df_biblio["Abstract_clean"].eq("").sum(),
        (~title_valid).sum(),
        (~abstract_valid).sum(),
        n_excluded,
        n_topic
    ]
})

df_text_summary["Proportion (%)"] = (
    df_text_summary["Documents"]
    / max(n_biblio, 1)
    * 100
).round(3)

print("=" * 70)
print("TEXT PREPROCESSING AND CORPUS CONSTRUCTION")
print("=" * 70)

print(f"Bibliometric documents  : {n_biblio:,}")
print(f"BERTopic documents      : {n_topic:,}")
print(f"Excluded from BERTopic  : {n_excluded:,}")
print(
    f"Corpus retention rate   : "
    f"{n_topic / max(n_biblio, 1) * 100:.2f}%"
)

print("=" * 70)

display(df_text_summary)

# ==================================================
# 10. Text exclusion summary
# ==================================================

df_exclusion_summary = (
    df_text_excluded["Text_exclusion_reason"]
    .value_counts()
    .rename_axis("Exclusion reason")
    .reset_index(name="Documents")
)

print("\n[Text exclusion summary]")

display(df_exclusion_summary)

# ==================================================
# 11. Word count statistics
# ==================================================

df_word_statistics = (
    df_topic[
        [
            "Title_word_count",
            "Abstract_word_count",
            "Text_word_count"
        ]
    ]
    .describe(
        percentiles=[
            0.25, 0.50, 0.75,
            0.90, 0.95, 0.99
        ]
    )
    .T
    .round(2)
)

print("\n[Word count statistics]")

display(df_word_statistics)

# ==================================================
# 12. Journal-level corpus coverage
# ==================================================

df_journal_coverage = pd.DataFrame({
    "Bibliometric documents": (
        df_biblio["Journal"].value_counts()
    ),
    "BERTopic documents": (
        df_topic["Journal"].value_counts()
    )
})

df_journal_coverage = (
    df_journal_coverage
    .reindex(TARGET_JOURNALS)
    .fillna(0)
    .astype(int)
)

df_journal_coverage["Excluded"] = (
    df_journal_coverage["Bibliometric documents"]
    - df_journal_coverage["BERTopic documents"]
)

df_journal_coverage["Retention (%)"] = (
    df_journal_coverage["BERTopic documents"]
    / df_journal_coverage[
        "Bibliometric documents"
    ].replace(0, np.nan)
    * 100
).round(2)

df_journal_coverage = (
    df_journal_coverage
    .sort_values(
        "Bibliometric documents",
        ascending=False
    )
    .rename_axis("Journal")
    .reset_index()
)

print("\n[Journal-level corpus coverage]")

display(df_journal_coverage)

# ==================================================
# 13. Annual corpus coverage
# ==================================================

df_annual_coverage = pd.DataFrame({
    "Bibliometric documents": (
        df_biblio["Year"].value_counts()
    ),
    "BERTopic documents": (
        df_topic["Year"].value_counts()
    )
})

df_annual_coverage = (
    df_annual_coverage
    .reindex(range(START_YEAR, END_YEAR + 1))
    .fillna(0)
    .astype(int)
)

df_annual_coverage["Excluded"] = (
    df_annual_coverage["Bibliometric documents"]
    - df_annual_coverage["BERTopic documents"]
)

df_annual_coverage["Retention (%)"] = (
    df_annual_coverage["BERTopic documents"]
    / df_annual_coverage[
        "Bibliometric documents"
    ].replace(0, np.nan)
    * 100
).round(2)

df_annual_coverage = (
    df_annual_coverage
    .rename_axis("Year")
    .reset_index()
)

print("\n[Annual corpus coverage]")

display(df_annual_coverage)

# ==================================================
# 14. Citation data quality check
# ==================================================

print("\n[Citation data quality]")

for name, dataset in [
    ("Bibliometric dataset", df_biblio),
    ("BERTopic corpus", df_topic)
]:

    citations = pd.to_numeric(
        dataset["Cited by"],
        errors="coerce"
    )

    print(f"\n{name}")
    print(f"Total documents   : {len(dataset):,}")
    print(f"Valid citations   : {citations.ge(0).sum():,}")
    print(f"Missing citations : {citations.isna().sum():,}")
    print(f"Negative citations: {citations.lt(0).sum():,}")
    print(f"Zero citations    : {citations.eq(0).sum():,}")

# ==================================================
# 15. Export quality-control summaries
# ==================================================

qc_tables = {
    "11_Text_Preprocessing_Summary.csv":
        df_text_summary,

    "12_Text_Excluded_Documents.csv":
        df_text_excluded,

    "13_Text_Exclusion_Summary.csv":
        df_exclusion_summary,

    "14_Word_Count_Statistics.csv":
        df_word_statistics.reset_index(),

    "15_Journal_Corpus_Coverage.csv":
        df_journal_coverage,

    "16_Annual_Corpus_Coverage.csv":
        df_annual_coverage
}

for filename, table in qc_tables.items():

    table.to_csv(
        OUTPUT_DIR / filename,
        index=False,
        encoding="utf-8-sig"
    )

# ==================================================
# 16. Final validation
# ==================================================

assert len(df_biblio) == len(df_unique)

assert len(df_topic) + len(df_text_excluded) == len(df_biblio)

assert df_topic["Document_ID"].is_unique

assert df_topic["Document_ID"].isin(
    df_biblio["Document_ID"]
).all()

assert df_topic["Title_word_count"].ge(
    MIN_TITLE_WORDS
).all()

assert df_topic["Abstract_word_count"].ge(
    MIN_ABSTRACT_WORDS
).all()

assert df_topic["Text"].str.strip().ne("").all()

if df_topic.empty:
    raise ValueError("The BERTopic corpus is empty.")

# ==================================================
# 17. Prepare BERTopic input
# ==================================================

docs = df_topic["Text"].tolist()

doc_ids = df_topic["Document_ID"].tolist()

years = df_topic["Year"].astype(int).tolist()

assert len(docs) == len(doc_ids) == len(years)

gc.collect()

print("\nAll text eligibility checks passed.")
print(f"Bibliometric dataset shape: {df_biblio.shape}")
print(f"BERTopic corpus shape     : {df_topic.shape}")
print(f"BERTopic input documents  : {len(docs):,}")
print("Cell 6 completed successfully.")

# %%
# ==================================================
# Cell 7. Final dataset summary and export
# ==================================================

import json
from datetime import datetime

# ==================================================
# 1. Output directory configuration
# ==================================================

DATA_DIR = OUTPUT_DIR / "Dataset"
TABLE_DIR = BASE_DIR / "tables"
FIGURE_DIR = BASE_DIR / "figures"
MODEL_DIR = BASE_DIR / "models"

for directory in [
    DATA_DIR,
    TABLE_DIR,
    FIGURE_DIR,
    MODEL_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

# ==================================================
# 2. Final dataset validation
# ==================================================

assert df_biblio["Document_ID"].is_unique
assert df_topic["Document_ID"].is_unique

assert df_biblio["Journal"].isin(
    TARGET_JOURNALS
).all()

assert df_biblio["Year"].between(
    START_YEAR, END_YEAR
).all()

assert df_biblio["Document Type"].isin(
    ["Article", "Review"]
).all()

assert df_topic["Document_ID"].isin(
    df_biblio["Document_ID"]
).all()

assert len(df_topic) == len(docs)

assert df_topic["Document_ID"].tolist() == doc_ids

assert len(df_biblio) > 0
assert len(df_topic) > 0

# ==================================================
# 3. Integrated preprocessing summary
# ==================================================

preprocessing_steps = [
    (
        "Initial merged Scopus records",
        len(df_raw)
    ),
    (
        "Journal filtering",
        len(df_filtered)
    ),
    (
        "Document eligibility filtering",
        len(df_eligible)
    ),
    (
        "Duplicate removal",
        len(df_unique)
    ),
    (
        "Final bibliometric dataset",
        len(df_biblio)
    ),
    (
        "Final BERTopic corpus",
        len(df_topic)
    )
]

df_preprocessing_summary = pd.DataFrame(
    preprocessing_steps,
    columns=["Preprocessing step", "Documents"]
)

df_preprocessing_summary["Excluded"] = (
    df_preprocessing_summary["Documents"]
    .shift(1)
    .sub(df_preprocessing_summary["Documents"])
    .fillna(0)
    .astype(int)
)

df_preprocessing_summary["Retention (%)"] = (
    df_preprocessing_summary["Documents"]
    / len(df_raw)
    * 100
).round(3)

print("=" * 75)
print("INTEGRATED DATA PREPROCESSING SUMMARY")
print("=" * 75)

display(df_preprocessing_summary)

# ==================================================
# 4. Final dataset characteristics
# ==================================================

df_dataset_summary = pd.DataFrame({
    "Characteristic": [
        "Number of documents",
        "Number of journals",
        "Start year",
        "End year",
        "Articles",
        "Reviews",
        "Documents with valid DOI",
        "Documents with valid EID",
        "Documents with valid citation counts",
        "Documents with zero citations",
        "Documents with missing citation counts",
        "Documents with negative citation counts"
    ],

    "Bibliometric dataset": [
        len(df_biblio),
        df_biblio["Journal"].nunique(),
        df_biblio["Year"].min(),
        df_biblio["Year"].max(),
        df_biblio["Document Type"].eq("Article").sum(),
        df_biblio["Document Type"].eq("Review").sum(),
        df_biblio["DOI"].map(normalize_doi).notna().sum(),
        df_biblio["EID"].map(normalize_identifier).notna().sum(),
        df_biblio["Cited by"].ge(0).sum(),
        df_biblio["Cited by"].eq(0).sum(),
        df_biblio["Cited by"].isna().sum(),
        df_biblio["Cited by"].lt(0).sum()
    ],

    "BERTopic corpus": [
        len(df_topic),
        df_topic["Journal"].nunique(),
        df_topic["Year"].min(),
        df_topic["Year"].max(),
        df_topic["Document Type"].eq("Article").sum(),
        df_topic["Document Type"].eq("Review").sum(),
        df_topic["DOI"].map(normalize_doi).notna().sum(),
        df_topic["EID"].map(normalize_identifier).notna().sum(),
        df_topic["Cited by"].ge(0).sum(),
        df_topic["Cited by"].eq(0).sum(),
        df_topic["Cited by"].isna().sum(),
        df_topic["Cited by"].lt(0).sum()
    ]
})

print("\n[Final dataset characteristics]")

display(df_dataset_summary)

# ==================================================
# 5. Final journal coverage
# ==================================================

df_final_journal_summary = pd.DataFrame({
    "Bibliometric documents":
        df_biblio["Journal"].value_counts(),

    "BERTopic documents":
        df_topic["Journal"].value_counts()
})

df_final_journal_summary = (
    df_final_journal_summary
    .reindex(TARGET_JOURNALS)
    .fillna(0)
    .astype(int)
)

df_final_journal_summary["Excluded from BERTopic"] = (
    df_final_journal_summary["Bibliometric documents"]
    - df_final_journal_summary["BERTopic documents"]
)

df_final_journal_summary["Retention (%)"] = (
    df_final_journal_summary["BERTopic documents"]
    / df_final_journal_summary[
        "Bibliometric documents"
    ].replace(0, np.nan)
    * 100
).round(3)

df_final_journal_summary = (
    df_final_journal_summary
    .sort_values(
        "Bibliometric documents",
        ascending=False
    )
    .rename_axis("Journal")
    .reset_index()
)

print("\n[Final journal coverage]")

display(df_final_journal_summary)

# ==================================================
# 6. Export final datasets
# ==================================================

exported_files = []

datasets = {
    "Veterinary_Bibliometric_Dataset": df_biblio,
    "Veterinary_BERTopic_Corpus": df_topic
}

# Check Parquet availability
try:
    import pyarrow
    parquet_available = True

except ImportError:
    parquet_available = False

    print(
        "\nPyArrow is not installed. "
        "Parquet export will be skipped."
    )

# Export CSV and Parquet
for dataset_name, dataset in datasets.items():

    print(f"\nExporting {dataset_name}...")

    # CSV export
    csv_path = DATA_DIR / f"{dataset_name}.csv"

    dataset.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig"
    )

    exported_files.append(csv_path)

    print(f"CSV saved: {csv_path.name}")

    # Parquet export
    if parquet_available:

        parquet_path = (
            DATA_DIR / f"{dataset_name}.parquet"
        )

        dataset.to_parquet(
            parquet_path,
            engine="pyarrow",
            compression="snappy",
            index=False
        )

        exported_files.append(parquet_path)

        print(f"Parquet saved: {parquet_path.name}")

# ==================================================
# 7. Export preprocessing summaries
# ==================================================

summary_tables = {
    "17_Integrated_Preprocessing_Summary.csv":
        df_preprocessing_summary,

    "18_Final_Dataset_Characteristics.csv":
        df_dataset_summary,

    "19_Final_Journal_Coverage.csv":
        df_final_journal_summary
}

for filename, table in summary_tables.items():

    output_path = OUTPUT_DIR / filename

    table.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    exported_files.append(output_path)

# ==================================================
# 8. Save analysis configuration
# ==================================================

analysis_config = {

    "database": "Scopus",

    "analysis_year_start": START_YEAR,
    "analysis_year_end": END_YEAR,

    "recent_trend_year_start": 2016,
    "recent_trend_year_end": 2025,

    "target_journal_count": len(TARGET_JOURNALS),

    "actual_journal_count":
        int(df_biblio["Journal"].nunique()),

    "target_journals": TARGET_JOURNALS,

    "document_types": [
        "Article",
        "Review"
    ],

    "language": "English",

    "minimum_title_words": MIN_TITLE_WORDS,

    "minimum_abstract_words": MIN_ABSTRACT_WORDS,

    "raw_file_count": len(csv_files),

    "raw_document_count": len(df_raw),

    "journal_filtered_count": len(df_filtered),

    "eligible_document_count": len(df_eligible),

    "bibliometric_document_count": len(df_biblio),

    "bertopic_document_count": len(df_topic),

    "embedding_model":
        "sentence-transformers/all-MiniLM-L6-v2",

    "random_state": 42,

    "citation_normalization": {
        "reference_corpus": "Bibliometric dataset",
        "grouping_variables": [
            "Year",
            "Document Type"
        ],
        "baseline": 1.0
    },

    "trend_analysis": {
        "long_term": [2010, 2025],
        "recent": [2016, 2025],
        "method": "Linear regression",
        "slope_unit": "percentage points/year",
        "multiple_testing_correction":
            "Benjamini-Hochberg FDR",
        "significance_level": 0.05
    },

    "processing_timestamp":
        datetime.now().isoformat(timespec="seconds")
}

config_path = DATA_DIR / "Analysis_Configuration.json"

with open(
    config_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        analysis_config,
        f,
        ensure_ascii=False,
        indent=4
    )

exported_files.append(config_path)

# ==================================================
# 9. Exported file summary
# ==================================================

df_export_summary = pd.DataFrame([
    {
        "File": file.name,
        "Format": file.suffix,
        "Size (MB)": round(
            file.stat().st_size / 1024**2,
            2
        )
    }
    for file in exported_files
])

print("\n[Exported files]")

display(df_export_summary)

print(
    f"Total exported size: "
    f"{df_export_summary['Size (MB)'].sum():,.2f} MB"
)

# ==================================================
# 10. Final preprocessing report
# ==================================================

print("\n" + "=" * 75)
print("FINAL DATASET REPORT")
print("=" * 75)

print(f"Database                : Scopus")
print(f"Target journals         : {len(TARGET_JOURNALS)}")
print(
    f"Included journals       : "
    f"{df_biblio['Journal'].nunique()}"
)

print(
    f"Publication period      : "
    f"{START_YEAR}–{END_YEAR}"
)

print(f"Initial records         : {len(df_raw):,}")
print(f"Journal-filtered records: {len(df_filtered):,}")
print(f"Eligible records        : {len(df_eligible):,}")
print(f"Bibliometric dataset    : {len(df_biblio):,}")
print(f"BERTopic corpus         : {len(df_topic):,}")

print(
    f"BERTopic retention      : "
    f"{len(df_topic) / len(df_biblio) * 100:.2f}%"
)

print("-" * 75)

print(f"Dataset directory       : {DATA_DIR}")
print(f"Table directory         : {TABLE_DIR}")
print(f"Figure directory        : {FIGURE_DIR}")
print(f"Model directory         : {MODEL_DIR}")

print("=" * 75)

gc.collect()

print("\nCell 7 completed successfully.")

# %% [markdown]
# ## 2. Journal and annual statistics
# 
# Table 1 and Fig. 2. Citation counts refer to the database retrieval snapshot.

# %%
# ==================================================
# Cell 8. Journal-level publication statistics
#         (Table 1)
# ==================================================

# ==================================================
# 1. Check required columns
# ==================================================

required_columns = [
    "Journal",
    "Year",
    "Document Type",
    "Document_ID"
]

missing_columns = [
    col for col in required_columns
    if col not in df_biblio.columns
]

if missing_columns:
    raise KeyError(
        f"Required columns not found: {missing_columns}"
    )

# ==================================================
# 2. Journal-level publication counts
# ==================================================

journal_counts = pd.crosstab(
    df_biblio["Journal"],
    df_biblio["Document Type"]
)

journal_counts = journal_counts.reindex(
    index=TARGET_JOURNALS,
    columns=["Article", "Review"],
    fill_value=0
)

journal_counts["Total documents"] = (
    journal_counts["Article"]
    + journal_counts["Review"]
)

# ==================================================
# 3. Journal-level analysis period
# ==================================================

journal_period = (
    df_biblio
    .groupby("Journal")["Year"]
    .agg(
        Start_year="min",
        End_year="max"
    )
    .reindex(TARGET_JOURNALS)
)


def format_analysis_period(row):

    if pd.isna(row["Start_year"]):
        return "–"

    start = int(row["Start_year"])
    end = int(row["End_year"])

    if start == end:
        return str(start)

    return f"{start}–{end}"


journal_period["Analysis period"] = (
    journal_period.apply(
        format_analysis_period,
        axis=1
    )
)

# ==================================================
# 4. Construct Table 1
# ==================================================

df_table1 = (
    journal_counts
    .join(
        journal_period[["Analysis period"]]
    )
    .rename_axis("Journal title")
    .reset_index()
)

df_table1 = df_table1[
    [
        "Journal title",
        "Analysis period",
        "Article",
        "Review",
        "Total documents"
    ]
]

# Sort by total publication count
df_table1 = (
    df_table1
    .sort_values(
        ["Total documents", "Journal title"],
        ascending=[False, True]
    )
    .reset_index(drop=True)
)

# ==================================================
# 5. Add total row
# ==================================================

total_row = pd.DataFrame({
    "Journal title": ["Total"],

    "Analysis period": [
        f"{df_biblio['Year'].min()}–"
        f"{df_biblio['Year'].max()}"
    ],

    "Article": [
        df_table1["Article"].sum()
    ],

    "Review": [
        df_table1["Review"].sum()
    ],

    "Total documents": [
        df_table1["Total documents"].sum()
    ]
})

df_table1_final = pd.concat(
    [df_table1, total_row],
    ignore_index=True
)

# ==================================================
# 6. Validate Table 1
# ==================================================

assert len(df_table1) == len(TARGET_JOURNALS)

assert df_table1["Total documents"].sum() == len(df_biblio)

assert (
    df_table1["Article"]
    + df_table1["Review"]
).equals(
    df_table1["Total documents"]
)

assert df_table1["Article"].sum() == (
    df_biblio["Document Type"]
    .eq("Article")
    .sum()
)

assert df_table1["Review"].sum() == (
    df_biblio["Document Type"]
    .eq("Review")
    .sum()
)

# ==================================================
# 7. Display publication-ready Table 1
# ==================================================

print("=" * 75)
print("TABLE 1. JOURNAL-LEVEL PUBLICATION STATISTICS")
print("=" * 75)

display(
    df_table1_final.style
    .format({
        "Article": "{:,}",
        "Review": "{:,}",
        "Total documents": "{:,}"
    })
    .set_properties(**{
        "font-family": "Arial",
        "font-size": "11pt"
    })
    .set_properties(
        subset=[
            "Article",
            "Review",
            "Total documents"
        ],
        **{"text-align": "right"}
    )
    .set_properties(
        subset=["Journal title"],
        **{"text-align": "left"}
    )
    .set_properties(
        subset=["Analysis period"],
        **{"text-align": "center"}
    )
    .set_table_styles([
        {
            "selector": "th",
            "props": [
                ("font-family", "Arial"),
                ("font-size", "11pt"),
                ("font-weight", "bold"),
                ("text-align", "center")
            ]
        }
    ])
    .hide(axis="index")
)

# ==================================================
# 8. Additional journal-level statistics
# ==================================================

df_journal_statistics = df_table1.copy()

df_journal_statistics["Publication share (%)"] = (
    df_journal_statistics["Total documents"]
    / len(df_biblio)
    * 100
).round(3)

df_journal_statistics["Review proportion (%)"] = (
    df_journal_statistics["Review"]
    / df_journal_statistics[
        "Total documents"
    ].replace(0, np.nan)
    * 100
).round(3)

df_journal_statistics["Cumulative share (%)"] = (
    df_journal_statistics["Total documents"]
    .cumsum()
    / len(df_biblio)
    * 100
).round(3)

df_journal_statistics.insert(
    0,
    "Rank",
    np.arange(
        1,
        len(df_journal_statistics) + 1
    )
)

print("\n[Additional journal-level statistics]")

display(df_journal_statistics)

# ==================================================
# 9. Check journal concentration
# ==================================================

print("\n[JOURNAL CONCENTRATION]")

for n in [1, 3, 5, 10]:

    top_n_documents = (
        df_table1["Total documents"]
        .head(n)
        .sum()
    )

    top_n_share = (
        top_n_documents
        / len(df_biblio)
        * 100
    )

    print(
        f"Top {n:>2} journals: "
        f"{top_n_documents:>9,} documents "
        f"({top_n_share:.2f}%)"
    )

# Herfindahl–Hirschman Index (HHI)
journal_shares = (
    df_table1["Total documents"]
    / len(df_biblio)
)

HHI = np.sum(journal_shares**2)

effective_journal_count = 1 / HHI

print(f"\nJournal concentration (HHI): {HHI:.4f}")

print(
    f"Effective number of journals: "
    f"{effective_journal_count:.2f}"
)

# ==================================================
# 10. Check missing target journals
# ==================================================

missing_final_journals = (
    df_table1.loc[
        df_table1["Total documents"].eq(0),
        "Journal title"
    ]
    .tolist()
)

if missing_final_journals:

    print("\n[WARNING: Missing target journals]")

    for journal in missing_final_journals:
        print(f"- {journal}")

else:

    print("\nAll 34 target journals are represented.")

# ==================================================
# 11. Export Table 1 and additional statistics
# ==================================================

df_table1_final.to_csv(
    TABLE_DIR / "Table_1_Journal_Overview.csv",
    index=False,
    encoding="utf-8-sig"
)

df_journal_statistics.to_csv(
    TABLE_DIR / "Journal_Level_Statistics.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# 12. Final summary
# ==================================================

n_articles = df_table1["Article"].sum()
n_reviews = df_table1["Review"].sum()
n_documents = df_table1["Total documents"].sum()

print("\n" + "=" * 75)
print("TABLE 1 SUMMARY")
print("=" * 75)

print(
    f"Target journals        : "
    f"{len(TARGET_JOURNALS):,}"
)

print(
    f"Included journals      : "
    f"{df_biblio['Journal'].nunique():,}"
)

print(
    f"Analysis period        : "
    f"{df_biblio['Year'].min()}–"
    f"{df_biblio['Year'].max()}"
)

print("-" * 75)

print(
    f"Articles               : "
    f"{n_articles:,} "
    f"({n_articles / n_documents * 100:.2f}%)"
)

print(
    f"Reviews                : "
    f"{n_reviews:,} "
    f"({n_reviews / n_documents * 100:.2f}%)"
)

print(f"Total documents        : {n_documents:,}")

print("-" * 75)

print(
    f"Table 1 saved to       : "
    f"{TABLE_DIR / 'Table_1_Journal_Overview.csv'}"
)

print("=" * 75)

print("\nCell 8 completed successfully.")

# %%
# ==================================================
# Cell 9. Annual publication and citation trends
#         (Fig. 2)
# ==================================================

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ==================================================
# 1. Figure configuration
# ==================================================

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 12,
    "axes.labelsize": 14,
    "axes.titlesize": 14,
    "axes.linewidth": 1.0,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.fontsize": 11,
    "figure.dpi": 150,
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False
})

# ==================================================
# 2. Check required columns
# ==================================================

required_columns = [
    "Year",
    "Document_ID",
    "Document Type",
    "Cited by"
]

missing_columns = [
    col for col in required_columns
    if col not in df_biblio.columns
]

if missing_columns:
    raise KeyError(
        f"Required columns not found: {missing_columns}"
    )

# ==================================================
# 3. Prepare annual publication dataset
# ==================================================

df_annual = df_biblio[
    [
        "Year",
        "Document_ID",
        "Document Type",
        "Cited by"
    ]
].copy()

df_annual["Cited by"] = pd.to_numeric(
    df_annual["Cited by"],
    errors="coerce"
)

# Treat negative or infinite citation counts as missing
df_annual["Cited by"] = (
    df_annual["Cited by"]
    .replace([np.inf, -np.inf], np.nan)
    .where(df_annual["Cited by"].ge(0))
)

# ==================================================
# 4. Annual publication and citation statistics
# ==================================================

df_annual_trends = (
    df_annual
    .groupby("Year")
    .agg(
        Publications=("Document_ID", "count"),

        Total_citations=(
            "Cited by",
            lambda x: x.sum(min_count=1)
        ),

        Mean_citations=("Cited by", "mean"),

        Median_citations=("Cited by", "median"),

        Valid_citation_records=("Cited by", "count"),

        Zero_cited_documents=(
            "Cited by",
            lambda x: x.eq(0).sum()
        )
    )
    .reindex(range(START_YEAR, END_YEAR + 1))
    .rename_axis("Year")
    .reset_index()
)

count_columns = [
    "Publications",
    "Valid_citation_records",
    "Zero_cited_documents"
]

df_annual_trends[count_columns] = (
    df_annual_trends[count_columns]
    .fillna(0)
    .astype(int)
)

# ==================================================
# 5. Article and Review distribution
# ==================================================

df_annual_types = pd.crosstab(
    df_annual["Year"],
    df_annual["Document Type"]
)

df_annual_types = (
    df_annual_types
    .reindex(
        index=range(START_YEAR, END_YEAR + 1),
        columns=["Article", "Review"],
        fill_value=0
    )
    .rename_axis("Year")
    .reset_index()
)

df_annual_trends = df_annual_trends.merge(
    df_annual_types,
    on="Year",
    how="left",
    validate="one_to_one"
)

# ==================================================
# 6. Additional annual indicators
# ==================================================

# Annual publication growth rate
df_annual_trends["Publication_growth (%)"] = (
    df_annual_trends["Publications"]
    .pct_change(fill_method=None)
    .replace([np.inf, -np.inf], np.nan)
    * 100
)

# Publication share
df_annual_trends["Publication_share (%)"] = (
    df_annual_trends["Publications"]
    / len(df_biblio)
    * 100
)

# Review proportion
df_annual_trends["Review_proportion (%)"] = (
    df_annual_trends["Review"]
    / df_annual_trends["Publications"]
    .replace(0, np.nan)
    * 100
)

# Citation data coverage
df_annual_trends["Citation_coverage (%)"] = (
    df_annual_trends["Valid_citation_records"]
    / df_annual_trends["Publications"]
    .replace(0, np.nan)
    * 100
)

# Missing citation records
df_annual_trends["Missing_citation_records"] = (
    df_annual_trends["Publications"]
    - df_annual_trends["Valid_citation_records"]
)

# Zero-cited document ratio
df_annual_trends["Zero_cited_ratio (%)"] = (
    df_annual_trends["Zero_cited_documents"]
    / df_annual_trends["Valid_citation_records"]
    .replace(0, np.nan)
    * 100
)

# Cumulative publications
df_annual_trends["Cumulative_publications"] = (
    df_annual_trends["Publications"].cumsum()
)

# ==================================================
# 7. Validate annual statistics
# ==================================================

assert (
    df_annual_trends["Publications"].sum()
    == len(df_biblio)
)

assert (
    df_annual_trends["Article"]
    + df_annual_trends["Review"]
).equals(
    df_annual_trends["Publications"]
)

assert (
    df_annual_trends["Valid_citation_records"]
    <= df_annual_trends["Publications"]
).all()

assert (
    df_annual_trends["Zero_cited_documents"]
    <= df_annual_trends["Valid_citation_records"]
).all()

# ==================================================
# 8. Display annual statistics
# ==================================================

print("=" * 75)
print("ANNUAL PUBLICATION AND CITATION STATISTICS")
print("=" * 75)

display(
    df_annual_trends.style
    .format({
        "Publications": "{:,}",
        "Article": "{:,}",
        "Review": "{:,}",
        "Total_citations": "{:,.0f}",
        "Mean_citations": "{:.2f}",
        "Median_citations": "{:.2f}",
        "Valid_citation_records": "{:,}",
        "Missing_citation_records": "{:,}",
        "Zero_cited_documents": "{:,}",
        "Publication_growth (%)": "{:.2f}",
        "Publication_share (%)": "{:.2f}",
        "Review_proportion (%)": "{:.2f}",
        "Citation_coverage (%)": "{:.2f}",
        "Zero_cited_ratio (%)": "{:.2f}",
        "Cumulative_publications": "{:,}"
    }, na_rep="–")
    .hide(axis="index")
)

# ==================================================
# 9. Fig. 2
# Annual publication and citation trends
# ==================================================

import math

fig, ax1 = plt.subplots(
    figsize=(5.5, 4)
)

bar_color = "#B1B1B1"
line_color = "#C45A54"

# --------------------------------------------------
# 9.1. Annual publications
# --------------------------------------------------

bars = ax1.bar(
    df_annual_trends["Year"],
    df_annual_trends["Publications"],
    width=0.70,
    color=bar_color,
    edgecolor="black",
    linewidth=0.5,
    alpha=0.90,
    label="Number of publications",
    zorder=2
)

# --------------------------------------------------
# 9.2. Axis labels
# --------------------------------------------------

ax1.set_xlabel(
    "Publication year",
    fontsize=14,
    fontweight="bold",
    labelpad=10
)

ax1.set_ylabel(
    "Number of publications",
    fontsize=14,
    fontweight="bold",
    labelpad=10
)

# --------------------------------------------------
# 9.3. X-axis
# --------------------------------------------------

ax1.set_xticks(
    range(START_YEAR, END_YEAR + 1)
)

ax1.set_xlim(
    START_YEAR - 0.7,
    END_YEAR + 0.7
)

ax1.tick_params(
    axis="x",
    rotation=45
)

# --------------------------------------------------
# 9.4. Right Y-axis: Total citations
# --------------------------------------------------

ax2 = ax1.twinx()

citation_line, = ax2.plot(
    df_annual_trends["Year"],
    df_annual_trends["Total_citations"],
    color=line_color,
    marker="o",
    markersize=7.0,
    markerfacecolor="none",
    markeredgecolor=line_color,
    markeredgewidth=1.5,
    linewidth=1.5,
    label="Total citations",
    zorder=3
)

ax2.set_ylabel(
    "Total citations",
    fontsize=14,
    fontweight="bold",
    color=line_color,
    labelpad=10
)

# ==================================================
# 10. Figure styling
# ==================================================

# --------------------------------------------------
# 10.1. Full box frame
# --------------------------------------------------

for spine in ["top", "bottom", "left", "right"]:

    ax1.spines[spine].set_visible(True)
    ax1.spines[spine].set_linewidth(1.0)
    ax1.spines[spine].set_color("black")

# Avoid overlapping spines
for spine in ["top", "bottom", "left"]:

    ax2.spines[spine].set_visible(False)

ax1.spines["right"].set_visible(False)

ax2.spines["right"].set_visible(True)
ax2.spines["right"].set_linewidth(1.0)
ax2.spines["right"].set_color(line_color)

# --------------------------------------------------
# 10.2. Synchronize left and right Y-axis ticks
# --------------------------------------------------

ax1.set_ylim(0, 15000)
ax2.set_ylim(0, 250000)

ax1.set_yticks(np.arange(0, 15001, 3000))
ax2.set_yticks(np.arange(0, 250001, 50000))

ax1.yaxis.set_major_formatter(
    ticker.StrMethodFormatter("{x:,.0f}")
)

ax2.yaxis.set_major_formatter(
    ticker.StrMethodFormatter("{x:,.0f}")
)
# --------------------------------------------------
# 10.3. Tick styling
# --------------------------------------------------

ax1.tick_params(
    axis="both",
    which="major",
    direction="out",
    length=5,
    width=1.0,
    labelsize=11,
    top=False,
    right=False
)

ax2.tick_params(
    axis="y",
    which="major",
    direction="out",
    length=5,
    width=1.0,
    labelsize=11,
    colors=line_color,
    right=True,
    left=False
)

# Normal-weight tick labels
for ax in [ax1, ax2]:

    for label in (
        ax.get_xticklabels()
        + ax.get_yticklabels()
    ):

        label.set_fontweight("normal")

ax1.minorticks_off()
ax2.minorticks_off()

ax1.grid(False)
ax2.grid(False)

# --------------------------------------------------
# 10.4. Legend
# --------------------------------------------------

ax1.legend(
    handles=[bars, citation_line],
    labels=[
        "Number of publications",
        "Total citations"
    ],
    loc="upper left",
    frameon=False,
    fontsize=10,
    handlelength=2.0
)

# --------------------------------------------------
# 10.5. Display figure
# --------------------------------------------------

fig.tight_layout()

plt.show()

# %% [markdown]
# ## 3. Country contributions and international collaboration
# 
# Country parsing, full/fractional counting and the geographic displays. The map may require a Natural Earth download.

# %%
# ==================================================
# Cell 10. Country-level publication contribution
#          analysis (Fig. 3a)
# ==================================================

import re
import unicodedata
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from collections import defaultdict

# ==================================================
# 1. Import country information
# ==================================================

try:
    import pycountry

except ImportError:
    raise ImportError(
        "Install pycountry first: %pip install pycountry"
    )

TOP_N_COUNTRIES = 20

# ==================================================
# 2. Figure configuration
# ==================================================

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 12,
    "axes.labelsize": 14,
    "axes.labelweight": "bold",
    "axes.linewidth": 1.0,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.fontsize": 11,
    "figure.dpi": 150,
    "axes.unicode_minus": False
})

# ==================================================
# 3. Check required columns
# ==================================================

required_columns = [
    "Document_ID",
    "Affiliations",
    "Year",
    "Cited by"
]

missing_columns = [
    col for col in required_columns
    if col not in df_biblio.columns
]

if missing_columns:
    raise KeyError(
        f"Required columns not found: {missing_columns}"
    )

# ==================================================
# 4. Country name normalization
# ==================================================

def normalize_country_text(value):

    value = unicodedata.normalize(
        "NFKC", str(value)
    )

    value = value.casefold().strip()

    value = re.sub(
        r"[^\w\s]",
        " ",
        value
    )

    value = re.sub(
        r"\s+",
        " ",
        value
    ).strip()

    return value


country_mapping = {}

for country in pycountry.countries:

    canonical = country.name

    for attribute in [
        "name",
        "official_name",
        "common_name"
    ]:

        name = getattr(
            country,
            attribute,
            None
        )

        if name:

            country_mapping[
                normalize_country_text(name)
            ] = canonical

# ==================================================
# 5. Country name aliases
# ==================================================

country_aliases = {
    "United States": "United States",
    "United States of America": "United States",
    "USA": "United States",
    "U.S.A.": "United States",

    "United Kingdom": "United Kingdom",
    "UK": "United Kingdom",
    "England": "United Kingdom",
    "Scotland": "United Kingdom",
    "Wales": "United Kingdom",
    "Northern Ireland": "United Kingdom",

    "China": "China",
    "People's Republic of China": "China",
    "PR China": "China",
    "P.R. China": "China",
    "Mainland China": "China",

    "South Korea": "South Korea",
    "Republic of Korea": "South Korea",
    "Korea, Republic of": "South Korea",

    "North Korea": "North Korea",
    "Democratic People's Republic of Korea":
        "North Korea",
    "Korea, Democratic People's Republic of":
        "North Korea",

    "Russian Federation": "Russia",
    "Russia": "Russia",

    "Iran, Islamic Republic of": "Iran",
    "Islamic Republic of Iran": "Iran",
    "Iran": "Iran",

    "Türkiye": "Türkiye",
    "Turkey": "Türkiye",

    "Viet Nam": "Vietnam",
    "Vietnam": "Vietnam",

    "Czechia": "Czech Republic",
    "Czech Republic": "Czech Republic",

    "Taiwan, Province of China": "Taiwan",
    "Taiwan": "Taiwan",

    "Hong Kong": "Hong Kong",
    "Hong Kong SAR": "Hong Kong",
    "Macao": "Macao",
    "Macau": "Macao",

    "United Arab Emirates":
        "United Arab Emirates",
    "UAE": "United Arab Emirates",

    "Tanzania, United Republic of":
        "Tanzania",
    "United Republic of Tanzania":
        "Tanzania",
    "Tanzania": "Tanzania",

    "Bolivia, Plurinational State of":
        "Bolivia",
    "Bolivia": "Bolivia",

    "Venezuela, Bolivarian Republic of":
        "Venezuela",
    "Venezuela": "Venezuela",

    "Moldova, Republic of": "Moldova",
    "Republic of Moldova": "Moldova",
    "Moldova": "Moldova",

    "Syrian Arab Republic": "Syria",
    "Syria": "Syria",

    "Lao People's Democratic Republic":
        "Laos",
    "Laos": "Laos",

    "Brunei Darussalam": "Brunei",
    "Brunei": "Brunei",

    "Palestine, State of": "Palestine",
    "State of Palestine": "Palestine",
    "Palestine": "Palestine"
}

for alias, canonical in country_aliases.items():

    country_mapping[
        normalize_country_text(alias)
    ] = canonical

# Sort longer names first
# Prevent partial country-name matching

country_keys = sorted(
    country_mapping.keys(),
    key=len,
    reverse=True
)

# ==================================================
# 6. Extract countries from affiliations
# ==================================================

def extract_countries(affiliations):

    if pd.isna(affiliations):
        return [], [], 0

    affiliations = str(
        affiliations
    ).strip()

    if not affiliations:
        return [], [], 0

    countries = set()
    unmatched = []
    n_affiliations = 0

    # Scopus affiliations are generally
    # separated by semicolons

    affiliation_list = affiliations.split(";")

    for affiliation in affiliation_list:

        affiliation = affiliation.strip()

        if not affiliation:
            continue

        n_affiliations += 1

        # Country is generally located
        # at the end of an affiliation

        normalized = normalize_country_text(
            affiliation
        )

        matched_country = None

        for key in country_keys:

            if (
                normalized == key
                or normalized.endswith(" " + key)
            ):

                matched_country = (
                    country_mapping[key]
                )

                break

        if matched_country is not None:

            countries.add(
                matched_country
            )

        else:

            unmatched.append(
                affiliation
            )

    return (
        sorted(countries),
        unmatched,
        n_affiliations
    )

# ==================================================
# 7. Extract document-level country information
# ==================================================

df_country_docs = df_biblio[
    [
        "Document_ID",
        "Year",
        "Affiliations",
        "Cited by"
    ]
].copy()

tqdm.pandas(
    desc="Extracting affiliation countries"
)

country_results = (
    df_country_docs["Affiliations"]
    .progress_apply(extract_countries)
)

df_country_docs["Countries"] = (
    country_results.map(
        lambda x: x[0]
    )
)

df_country_docs["Unmatched_affiliations"] = (
    country_results.map(
        lambda x: x[1]
    )
)

df_country_docs["Affiliation_count"] = (
    country_results.map(
        lambda x: x[2]
    )
)

df_country_docs["Country_count"] = (
    df_country_docs["Countries"]
    .str.len()
)

df_country_docs["Unmatched_count"] = (
    df_country_docs["Unmatched_affiliations"]
    .str.len()
)

df_country_docs["International_collaboration"] = (
    df_country_docs["Country_count"].gt(1)
)

# ==================================================
# 8. Citation data cleaning
# ==================================================

df_country_docs["Cited by"] = pd.to_numeric(
    df_country_docs["Cited by"],
    errors="coerce"
)

df_country_docs["Cited by"] = (
    df_country_docs["Cited by"]
    .replace(
        [np.inf, -np.inf],
        np.nan
    )
    .where(
        df_country_docs["Cited by"].ge(0)
    )
)

# ==================================================
# 9. Country extraction quality control
# ==================================================

n_total = len(df_country_docs)

n_identified = (
    df_country_docs["Country_count"]
    .gt(0)
    .sum()
)

n_unidentified = (
    n_total - n_identified
)

n_partial = (
    df_country_docs["Country_count"].gt(0)
    & df_country_docs["Unmatched_count"].gt(0)
).sum()

n_single_country = (
    df_country_docs["Country_count"]
    .eq(1)
    .sum()
)

n_international = (
    df_country_docs["Country_count"]
    .gt(1)
    .sum()
)

n_affiliations = (
    df_country_docs["Affiliation_count"]
    .sum()
)

n_unmatched_affiliations = (
    df_country_docs["Unmatched_count"]
    .sum()
)

country_coverage = (
    n_identified / max(n_total, 1)
    * 100
)

international_ratio = (
    n_international
    / max(n_identified, 1)
    * 100
)

affiliation_coverage = (
    (
        n_affiliations
        - n_unmatched_affiliations
    )
    / max(n_affiliations, 1)
    * 100
)

print("=" * 75)
print("COUNTRY EXTRACTION QUALITY CONTROL")
print("=" * 75)

print(f"Total documents          : {n_total:,}")
print(f"Country identified       : {n_identified:,}")
print(f"Country unidentified     : {n_unidentified:,}")
print(f"Partially matched records: {n_partial:,}")
print(f"Country coverage         : {country_coverage:.2f}%")
print(f"Affiliation coverage     : {affiliation_coverage:.2f}%")
print(f"Single-country documents : {n_single_country:,}")
print(f"International documents  : {n_international:,}")
print(f"International ratio      : {international_ratio:.2f}%")

print("=" * 75)

if n_identified == 0:

    raise ValueError(
        "No countries were identified."
    )

# ==================================================
# 10. Inspect unmatched affiliations
# ==================================================

df_unmatched_affiliations = (
    df_country_docs[
        [
            "Document_ID",
            "Unmatched_affiliations"
        ]
    ]
    .explode("Unmatched_affiliations")
    .dropna(
        subset=["Unmatched_affiliations"]
    )
    .rename(
        columns={
            "Unmatched_affiliations":
                "Unmatched affiliation"
        }
    )
)

df_unmatched_affiliations["Affiliation ending"] = (
    df_unmatched_affiliations[
        "Unmatched affiliation"
    ]
    .str.split(",")
    .str[-1]
    .str.strip()
)

df_unmatched_summary = (
    df_unmatched_affiliations[
        "Affiliation ending"
    ]
    .value_counts()
    .rename_axis("Affiliation ending")
    .reset_index(name="Frequency")
)

print("\n[Most frequent unmatched affiliation endings]")

display(
    df_unmatched_summary.head(30)
)

# ==================================================
# 11. Construct country-level long-format dataset
# ==================================================

df_country_long = (
    df_country_docs.loc[
        df_country_docs["Country_count"].gt(0),
        [
            "Document_ID",
            "Year",
            "Countries",
            "Country_count",
            "Cited by",
            "International_collaboration"
        ]
    ]
    .explode("Countries")
    .rename(
        columns={"Countries": "Country"}
    )
    .reset_index(drop=True)
)

# Full counting
df_country_long["Full_count"] = 1

# Fractional counting
df_country_long["Fractional_count"] = (
    1.0
    / df_country_long["Country_count"]
)

# Fractional citation counts
df_country_long["Fractional_citations"] = (
    df_country_long["Cited by"]
    * df_country_long["Fractional_count"]
)

# Fractional publication count
# for records with valid citation data

df_country_long["Valid_citation_weight"] = (
    df_country_long["Fractional_count"]
    .where(
        df_country_long["Cited by"].notna()
    )
)

# ==================================================
# 12. Country-level statistics
# ==================================================

df_country_summary = (
    df_country_long
    .groupby("Country")
    .agg(
        Full_count=(
            "Full_count",
            "sum"
        ),

        Fractional_count=(
            "Fractional_count",
            "sum"
        ),

        Total_citations=(
            "Cited by",
            lambda x: x.sum(min_count=1)
        ),

        Fractional_citations=(
            "Fractional_citations",
            lambda x: x.sum(min_count=1)
        ),

        Valid_citation_weight=(
            "Valid_citation_weight",
            lambda x: x.sum(min_count=1)
        ),

        International_documents=(
            "International_collaboration",
            "sum"
        )
    )
    .reset_index()
)

df_country_summary["Publication_share (%)"] = (
    df_country_summary["Fractional_count"]
    / n_identified
    * 100
)

df_country_summary["International_ratio (%)"] = (
    df_country_summary["International_documents"]
    / df_country_summary["Full_count"]
    * 100
)

df_country_summary["Fractional_mean_citations"] = (
    df_country_summary["Fractional_citations"]
    / df_country_summary[
        "Valid_citation_weight"
    ].replace(0, np.nan)
)

df_country_summary["Citation_coverage (%)"] = (
    df_country_summary["Valid_citation_weight"]
    .fillna(0)
    / df_country_summary["Fractional_count"]
    * 100
)

df_country_summary = (
    df_country_summary
    .sort_values(
        ["Fractional_count", "Country"],
        ascending=[False, True]
    )
    .reset_index(drop=True)
)

df_country_summary.insert(
    0,
    "Rank",
    np.arange(
        1,
        len(df_country_summary) + 1
    )
)

# ==================================================
# 13. Validate fractional counting
# ==================================================

fractional_total = (
    df_country_summary["Fractional_count"]
    .sum()
)

assert np.isclose(
    fractional_total,
    n_identified
)

assert np.isclose(
    df_country_summary[
        "Publication_share (%)"
    ].sum(),
    100
)

assert not df_country_long.duplicated(
    subset=["Document_ID", "Country"]
).any()

print("\n[FRACTIONAL COUNTING VALIDATION]")

print(
    f"Country-identified documents : "
    f"{n_identified:,}"
)

print(
    f"Sum of fractional counts     : "
    f"{fractional_total:,.2f}"
)

print(
    f"Number of countries/regions  : "
    f"{len(df_country_summary):,}"
)

# ==================================================
# 14. Display country-level statistics
# ==================================================

print("\n[Top 20 countries/regions]")

display(
    df_country_summary
    .head(TOP_N_COUNTRIES)
    .style
    .format({
        "Full_count": "{:,}",
        "Fractional_count": "{:,.2f}",
        "Total_citations": "{:,.0f}",
        "Fractional_citations": "{:,.2f}",
        "Valid_citation_weight": "{:,.2f}",
        "International_documents": "{:,}",
        "Publication_share (%)": "{:.2f}",
        "International_ratio (%)": "{:.2f}",
        "Fractional_mean_citations": "{:.2f}",
        "Citation_coverage (%)": "{:.2f}"
    }, na_rep="–")
    .hide(axis="index")
)

# ==================================================
# 15. Fig. 3(a)
# Country-level publication contribution
# ==================================================

df_country_plot = (
    df_country_summary
    .head(TOP_N_COUNTRIES)
    .sort_values(
        "Fractional_count",
        ascending=True
    )
    .reset_index(drop=True)
)

fig, ax = plt.subplots(
    figsize=(5.5, 6.0)
)

bar_color = "#B1B1B1"

bars = ax.barh(
    df_country_plot["Country"],
    df_country_plot["Fractional_count"],
    height=0.65,
    color=bar_color,
    edgecolor="black",
    linewidth=0.5,
    zorder=2
)

# Axis labels
ax.set_xlabel(
    "Fractional publication count",
    fontsize=14,
    fontweight="bold",
    labelpad=10
)

ax.set_ylabel(
    "Country",
    fontsize=14,
    fontweight="bold",
    labelpad=10
)

# ==================================================
# 16. X-axis range and tick intervals
# ==================================================

max_count = (
    df_country_plot["Fractional_count"]
    .max()
)

# Select a suitable rounded axis interval

raw_step = max_count * 1.08 / 5

magnitude = 10 ** np.floor(
    np.log10(raw_step)
)

candidates = (
    np.array(
        [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]
    )
    * magnitude
)

step = candidates[
    candidates >= raw_step
][0]

xmax = step * 5

ax.set_xlim(
    0,
    xmax
)

ax.set_xticks(
    np.arange(6) * step
)

ax.xaxis.set_major_formatter(
    ticker.StrMethodFormatter("{x:,.0f}")
)

# ==================================================
# 17. Full box frame
# ==================================================

for spine in [
    "top",
    "bottom",
    "left",
    "right"
]:

    ax.spines[spine].set_visible(True)

    ax.spines[spine].set_linewidth(1.0)

    ax.spines[spine].set_color("black")

ax.tick_params(
    axis="both",
    which="major",
    direction="out",
    length=5,
    width=1.0,
    labelsize=11,
    top=False,
    right=False
)

for label in (
    ax.get_xticklabels()
    + ax.get_yticklabels()
):

    label.set_fontweight("normal")

ax.minorticks_off()
ax.grid(False)

ax.margins(y=0.025)

fig.tight_layout()

# Display only — no figure export
plt.show()

# ==================================================
# 18. Annual country-level contribution
# ==================================================

df_country_annual = (
    df_country_long
    .groupby(
        ["Year", "Country"]
    )
    .agg(
        Full_count=(
            "Full_count",
            "sum"
        ),

        Fractional_count=(
            "Fractional_count",
            "sum"
        ),

        Fractional_citations=(
            "Fractional_citations",
            lambda x: x.sum(min_count=1)
        ),

        International_documents=(
            "International_collaboration",
            "sum"
        )
    )
    .reset_index()
)

df_country_annual["Annual_share (%)"] = (
    df_country_annual["Fractional_count"]
    / df_country_annual
    .groupby("Year")["Fractional_count"]
    .transform("sum")
    * 100
)

# ==================================================
# 19. Country concentration analysis
# ==================================================

concentration_results = []

for n in [1, 3, 5, 10, 20]:

    top_n = df_country_summary.head(n)

    concentration_results.append({
        "Top countries": n,

        "Fractional publications":
            top_n["Fractional_count"].sum(),

        "Publication share (%)":
            top_n["Publication_share (%)"].sum()
    })

df_country_concentration = pd.DataFrame(
    concentration_results
)

print("\n[Country concentration]")

display(
    df_country_concentration.round(2)
)

# ==================================================
# 20. Annual international collaboration statistics
# ==================================================

df_country_coverage_annual = (
    df_country_docs
    .assign(
        Country_identified=(
            df_country_docs["Country_count"].gt(0)
        )
    )
    .groupby("Year")
    .agg(
        Total_documents=(
            "Document_ID",
            "count"
        ),

        Country_identified=(
            "Country_identified",
            "sum"
        ),

        International_documents=(
            "International_collaboration",
            "sum"
        )
    )
    .reset_index()
)

df_country_coverage_annual["Country_coverage (%)"] = (
    df_country_coverage_annual["Country_identified"]
    / df_country_coverage_annual["Total_documents"]
    * 100
)

df_country_coverage_annual["International_ratio (%)"] = (
    df_country_coverage_annual["International_documents"]
    / df_country_coverage_annual[
        "Country_identified"
    ].replace(0, np.nan)
    * 100
)

print("\n[Annual country coverage and collaboration]")

display(
    df_country_coverage_annual.round(2)
)

# ==================================================
# 21. Summary statistics for manuscript writing
# ==================================================

df_country_qc = pd.DataFrame({
    "Metric": [
        "Total documents",
        "Country-identified documents",
        "Country-unidentified documents",
        "Partially matched documents",
        "Country coverage (%)",
        "Affiliation coverage (%)",
        "Number of countries/regions",
        "Single-country documents",
        "International documents",
        "International collaboration ratio (%)",
        "Total fractional publications"
    ],

    "Value": [
        n_total,
        n_identified,
        n_unidentified,
        n_partial,
        country_coverage,
        affiliation_coverage,
        len(df_country_summary),
        n_single_country,
        n_international,
        international_ratio,
        fractional_total
    ]
})

print("\n[Summary statistics for manuscript]")

display(
    df_country_qc.round(3)
)

# ==================================================
# 22. Export numerical results only
# ==================================================

country_output_tables = {

    "Country_Level_Statistics.csv":
        df_country_summary,

    "Fig_3a_Country_Contribution_Data.csv":
        df_country_plot,

    "Country_Annual_Statistics.csv":
        df_country_annual,

    "Country_Concentration.csv":
        df_country_concentration,

    "Country_Extraction_QC.csv":
        df_country_qc,

    "Country_Annual_Coverage.csv":
        df_country_coverage_annual,

    "Country_Unmatched_Affiliations.csv":
        df_unmatched_affiliations,

    "Country_Unmatched_Summary.csv":
        df_unmatched_summary
}

for filename, table in country_output_tables.items():

    table.to_csv(
        TABLE_DIR / filename,
        index=False,
        encoding="utf-8-sig"
    )

# Save document-level country information
# for the subsequent collaboration analysis

df_country_docs.to_parquet(
    DATA_DIR / "Country_Document_Level.parquet",
    index=False
) if parquet_available else df_country_docs.to_csv(
    DATA_DIR / "Country_Document_Level.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# 23. Final report
# ==================================================

print("\n" + "=" * 75)
print("COUNTRY CONTRIBUTION ANALYSIS COMPLETED")
print("=" * 75)

print(
    f"Total countries/regions : "
    f"{len(df_country_summary):,}"
)

print(
    f"Country coverage        : "
    f"{country_coverage:.2f}%"
)

print(
    f"International ratio     : "
    f"{international_ratio:.2f}%"
)

print(
    f"Leading country         : "
    f"{df_country_summary.iloc[0]['Country']}"
)

print(
    f"Leading country share   : "
    f"{df_country_summary.iloc[0]['Publication_share (%)']:.2f}%"
)

print("=" * 75)

del country_results

gc.collect()

print("\nNumerical results exported successfully.")
print("Figure displayed without saving.")
print("Cell 10 completed successfully.")

# %%
# ==================================================
# Cell 11. Country contribution and
#          international collaboration (Fig. 3)
# ==================================================

import math
import geopandas as gpd
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.ticker import StrMethodFormatter
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable

# ==================================================
# 1. Figure configuration
# ==================================================

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 12,
    "axes.labelsize": 14,
    "axes.labelweight": "bold",
    "axes.linewidth": 1.0,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "axes.unicode_minus": False
})

TOP_N = 20

# ==================================================
# 2. Prepare country statistics
# ==================================================

country_summary = (
    df_country_summary[
        [
            "Country",
            "Full_count",
            "Fractional_count",
            "International_documents"
        ]
    ]
    .rename(columns={
        "Full_count": "publications",
        "Fractional_count": "contribution_score",
        "International_documents": "international_documents"
    })
    .copy()
)

country_summary["single_country_documents"] = (
    country_summary["publications"]
    - country_summary["international_documents"]
)

country_summary["international_collaboration_ratio"] = (
    country_summary["international_documents"]
    / country_summary["publications"]
)

country_summary["normalized_contribution_score"] = (
    country_summary["contribution_score"]
    / country_summary["contribution_score"].max()
)

country_summary = (
    country_summary
    .sort_values(
        ["publications", "contribution_score", "Country"],
        ascending=[False, False, True]
    )
    .reset_index(drop=True)
)

# ==================================================
# 3. Select identical top 20 countries
# ==================================================

plot_country = (
    country_summary
    .head(TOP_N)
    .copy()
    .reset_index(drop=True)
)

assert (
    plot_country["single_country_documents"]
    + plot_country["international_documents"]
).equals(
    plot_country["publications"]
)

print("[Country contribution and collaboration]")

display(
    plot_country.style
    .format({
        "publications": "{:,}",
        "contribution_score": "{:,.2f}",
        "international_documents": "{:,}",
        "single_country_documents": "{:,}",
        "international_collaboration_ratio": "{:.3f}",
        "normalized_contribution_score": "{:.3f}"
    })
    .hide(axis="index")
)

# ==================================================
# 4. Load world map
# ==================================================

world_url = (
    "https://naturalearth.s3.amazonaws.com/"
    "110m_cultural/ne_110m_admin_0_countries.zip"
)

try:

    world = gpd.read_file(
        gpd.datasets.get_path("naturalearth_lowres")
    )

except Exception:

    world = gpd.read_file(world_url)

# Standardize map country column
for column in ["ADMIN", "name", "NAME"]:

    if column in world.columns:

        world = world.rename(
            columns={column: "map_country"}
        )

        break

if "map_country" not in world.columns:

    raise ValueError(
        "Country-name column was not found."
    )

world = world.loc[
    world["map_country"].ne("Antarctica")
].copy()

# ==================================================
# 5. Country name matching
# ==================================================

map_name_corrections = {
    "United States": "United States of America",
    "South Korea": "South Korea",
    "North Korea": "North Korea",
    "United Kingdom": "United Kingdom",
    "Russia": "Russia",
    "Türkiye": "Turkey",
    "Turkey": "Turkey",
    "Czech Republic": "Czechia",
    "Vietnam": "Vietnam",
    "Iran": "Iran",
    "United Arab Emirates": "United Arab Emirates",
    "Bosnia and Herzegovina": "Bosnia and Herzegovina",
    "Brunei": "Brunei",
    "Ivory Coast": "Côte d'Ivoire",
    "Côte d'Ivoire": "Côte d'Ivoire",
    "Congo, The Democratic Republic of the":
        "Democratic Republic of the Congo",
    "Democratic Republic of Congo":
        "Democratic Republic of the Congo",
    "Congo": "Republic of the Congo",
    "Republic of Congo": "Republic of the Congo",
    "Tanzania": "United Republic of Tanzania",
    "Laos": "Laos",
    "Syria": "Syria",
    "Moldova": "Moldova",
    "Bolivia": "Bolivia",
    "Venezuela": "Venezuela",
    "Eswatini": "Eswatini",
    "North Macedonia": "North Macedonia",
    "Somalia": "Somalia",
    "South Sudan": "South Sudan"
}

map_df = country_summary.copy()

map_df["map_country"] = (
    map_df["Country"]
    .replace(map_name_corrections)
)

# Alternative names across map versions
alternative_names = {
    "Turkey": ["Türkiye"],
    "Czechia": ["Czech Republic"],
    "United Republic of Tanzania": ["Tanzania"],
    "Democratic Republic of the Congo": ["Dem. Rep. Congo"],
    "Republic of the Congo": ["Congo"],
    "Bosnia and Herzegovina": ["Bosnia and Herz."],
    "South Sudan": ["S. Sudan"],
    "North Macedonia": ["Macedonia"],
    "Eswatini": ["eSwatini", "Swaziland"]
}

world_country_set = set(
    world["map_country"].dropna()
)

for name, alternatives in alternative_names.items():

    if name not in world_country_set:

        for alternative in alternatives:

            if alternative in world_country_set:

                map_df["map_country"] = (
                    map_df["map_country"]
                    .replace(name, alternative)
                )

                break

# Prevent ambiguous map joins
if map_df["map_country"].duplicated().any():

    display(
        map_df.loc[
            map_df["map_country"].duplicated(keep=False)
        ]
    )

    raise ValueError(
        "Duplicated map country names require review."
    )

world_map = world.merge(
    map_df,
    on="map_country",
    how="left",
    validate="many_to_one"
)

# ==================================================
# 6. Map matching quality control
# ==================================================

unmatched_countries = sorted(
    set(map_df["map_country"])
    - world_country_set
)

df_map_unmatched = map_df.loc[
    map_df["map_country"].isin(unmatched_countries)
].copy()

print("\n[World map matching]")

print(
    f"Countries and regions in dataset: "
    f"{len(country_summary):,}"
)

print(
    f"Unmatched countries and regions : "
    f"{len(unmatched_countries):,}"
)

display(
    df_map_unmatched[
        ["Country", "map_country", "publications"]
    ].sort_values(
        "publications",
        ascending=False
    )
)

# ==================================================
# 7. Common Y-axis settings
# ==================================================

max_publications = (
    plot_country["publications"].max()
)

N_INTERVALS = 5

raw_step = (
    max_publications * 1.08
    / N_INTERVALS
)

magnitude = 10 ** math.floor(
    math.log10(raw_step)
)

candidates = (
    np.array([
        1, 1.5, 2, 2.5, 3,
        4, 5, 6, 8, 10
    ])
    * magnitude
)

y_step = math.ceil(
    candidates[candidates >= raw_step][0]
)

y_max = y_step * N_INTERVALS

y_ticks = np.arange(
    N_INTERVALS + 1
) * y_step

print("\n[Common axis settings]")
print(f"Y-axis maximum : {y_max:,}")
print(f"Y-axis interval: {y_step:,}")
print(f"Number of ticks: {len(y_ticks)}")

# ==================================================
# 8. Color configuration
# ==================================================

# Panel A
publication_bar_color = "#C45A54"
contribution_bar_color = "#D9D9D9"

cmap_contribution = LinearSegmentedColormap.from_list(
    "contribution_map",
    [
        "#F2F2F2",
        "#FFCBC8",
        "#C45A54"
    ]
)

# Panel B
single_country_bar_color = "#FFC34C"
international_bar_color = "#6DE232"

cmap_collaboration = LinearSegmentedColormap.from_list(
    "collaboration_map",
    [
        "#FFC34C",
        "#FFFFFF",
        "#6DE232"
    ]
)

# ==================================================
# 9. Common world map function
# ==================================================

def add_background_map(
    fig,
    ax,
    column,
    cmap,
    colorbar_label
):

    ax.patch.set_alpha(0)

    # Background map
    axins = ax.inset_axes(
        [0.01, 0.04, 0.98, 0.98],
        zorder=0
    )

    world_map.plot(
        column=column,
        cmap=cmap,
        vmin=0,
        vmax=1,
        linewidth=0.25,
        edgecolor="#D0D0D0",
        missing_kwds={
            "color": "#F7F7F7"
        },
        ax=axins
    )

    axins.set_xlim(-180, 180)
    axins.set_ylim(-58, 85)

    axins.set_aspect(
        "equal",
        adjustable="box"
    )

    axins.margins(0)
    axins.set_axis_off()

    # Colorbar label
    ax.text(
        0.55,
        0.945,
        colorbar_label,
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=8.5,
        zorder=10
    )

    # Horizontal colorbar
    cax = ax.inset_axes(
        [0.565, 0.935, 0.20, 0.020],
        zorder=10
    )

    sm = ScalarMappable(
        norm=Normalize(vmin=0, vmax=1),
        cmap=cmap
    )

    sm.set_array([])

    cb = fig.colorbar(
        sm,
        cax=cax,
        orientation="horizontal"
    )

    cb.set_ticks([0, 1])

    cb.ax.tick_params(
        labelsize=8,
        length=2,
        pad=1,
        width=0.5,
        direction="out"
    )

    cb.outline.set_linewidth(0.5)

# ==================================================
# 10. Common axis styling function
# ==================================================

def style_country_axis(
    ax,
    panel_label
):

    x = np.arange(len(plot_country))

    ax.set_ylabel(
        "Number of documents",
        fontsize=14,
        fontweight="bold",
        labelpad=8
    )

    ax.set_ylim(0, y_max)
    ax.set_yticks(y_ticks)

    ax.yaxis.set_major_formatter(
        StrMethodFormatter("{x:,.0f}")
    )

    ax.set_xlim(
        -0.6,
        len(plot_country) - 0.4
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        plot_country["Country"],
        rotation=90,
        ha="center",
        va="top",
        fontsize=11,
        fontweight="normal"
    )

    ax.tick_params(
        axis="both",
        which="major",
        direction="out",
        width=1.0,
        length=5,
        labelsize=11,
        top=False,
        right=False
    )

    # Full box frame
    for spine in ax.spines.values():

        spine.set_visible(True)
        spine.set_linewidth(1.0)
        spine.set_color("black")
        spine.set_zorder(20)

    ax.minorticks_off()
    ax.grid(False)

    ax.legend(
        frameon=False,
        fontsize=10,
        loc="upper center",
        bbox_to_anchor=(0.50, 1.12),
        ncol=2,
        columnspacing=1.2,
        handlelength=1.5
    )

# ==================================================
# 11. Create combined figure
# ==================================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(11, 4.5)
)

ax_a, ax_b = axes

x = np.arange(len(plot_country))

# ==================================================
# 12. Fig. 3(a)
# Publications and contribution score
# ==================================================

add_background_map(
    fig=fig,
    ax=ax_a,
    column="normalized_contribution_score",
    cmap=cmap_contribution,
    colorbar_label="Normalized contribution score"
)

bar_width = 0.42

ax_a.bar(
    x - bar_width / 2,
    plot_country["publications"],
    width=bar_width,
    color=publication_bar_color,
    edgecolor="none",
    label="Publications",
    zorder=5
)

ax_a.bar(
    x + bar_width / 2,
    plot_country["contribution_score"],
    width=bar_width,
    color=contribution_bar_color,
    edgecolor="none",
    label="Contribution score",
    zorder=5
)

style_country_axis(
    ax_a,
    "(a)"
)

# ==================================================
# 13. Fig. 3(b)
# International collaboration
# ==================================================

add_background_map(
    fig=fig,
    ax=ax_b,
    column="international_collaboration_ratio",
    cmap=cmap_collaboration,
    colorbar_label="International collaboration ratio"
)

ax_b.bar(
    x,
    plot_country["single_country_documents"],
    width=0.72,
    color=single_country_bar_color,
    edgecolor="none",
    label="Single-country",
    zorder=5
)

ax_b.bar(
    x,
    plot_country["international_documents"],
    bottom=plot_country["single_country_documents"],
    width=0.72,
    color=international_bar_color,
    edgecolor="none",
    label="International collaboration",
    zorder=5
)

style_country_axis(
    ax_b,
    "(b)"
)

# ==================================================
# 14. Final figure layout
# ==================================================

fig.tight_layout(
    w_pad=2.0
)

# Display only — no figure export
plt.show()

# ==================================================
# 15. Additional manuscript statistics
# ==================================================

print("\n[Top 20 countries by publication count]")

display(
    plot_country[
        [
            "Country",
            "publications",
            "contribution_score",
            "single_country_documents",
            "international_documents",
            "international_collaboration_ratio"
        ]
    ].round(3)
)

print("\n[Top 10 countries by contribution score]")

display(
    country_summary
    .sort_values(
        "contribution_score",
        ascending=False
    )
    .head(10)
    .round(3)
)

print("\n[International collaboration ratio — Top 20 countries]")

display(
    plot_country[
        [
            "Country",
            "publications",
            "international_documents",
            "international_collaboration_ratio"
        ]
    ]
    .sort_values(
        "international_collaboration_ratio",
        ascending=False
    )
    .round(3)
)

# ==================================================
# 16. Export numerical results only
# ==================================================

country_summary.to_csv(
    TABLE_DIR / "Country_Contribution_Collaboration.csv",
    index=False,
    encoding="utf-8-sig"
)

plot_country.to_csv(
    TABLE_DIR / "Fig_3_Source_Data.csv",
    index=False,
    encoding="utf-8-sig"
)

df_map_unmatched.to_csv(
    TABLE_DIR / "World_Map_Unmatched_Countries.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nNumerical results exported successfully.")
print("Figure displayed without saving.")
print("Cell 11 completed successfully.")

# %% [markdown]
# ## 4. Keyword processing and frequency
# 
# Run the initial preprocessing and both refinement cells in order. They are cumulative harmonization steps, not alternative versions.

# %%
# ==================================================
# Cell 12. Keyword preprocessing and standardization
# ==================================================

import re
import html
import unicodedata

from collections import Counter

# ==================================================
# 1. Select keyword columns
# ==================================================

keyword_cols = [
    col for col in [
        "Author Keywords",
        "Index Keywords"
    ]
    if col in df_biblio.columns
]

if not keyword_cols:
    raise ValueError("No keyword columns found.")

print("Selected keyword columns:", keyword_cols)

# ==================================================
# 2. Basic keyword normalization
# ==================================================

def normalize_keyword_text(value):

    if pd.isna(value):
        return ""

    text = html.unescape(str(value))

    text = unicodedata.normalize("NFKC", text)

    text = text.casefold().strip()

    text = re.sub(
        r"[‐‑‒–—−]",
        "-",
        text
    )

    text = re.sub(r"\s+", " ", text)

    text = text.strip(" ,.;:")

    if text in [
        "", "nan", "none",
        "null", "n/a"
    ]:
        return ""

    return text


def split_keywords(value):

    if pd.isna(value):
        return []

    parts = re.split(
        r";|\|",
        str(value)
    )

    keywords = [
        normalize_keyword_text(part)
        for part in parts
    ]

    return [
        kw for kw in keywords
        if kw
    ]

# ==================================================
# 3. Extract raw keywords
# ==================================================

def extract_raw_keywords(values):

    keywords = []

    for value in values:

        keywords.extend(
            split_keywords(value)
        )

    # Remove duplicates within each document
    return list(dict.fromkeys(keywords))


df_biblio["raw_keywords"] = [

    extract_raw_keywords(values)

    for values in tqdm(
        df_biblio[keyword_cols].itertuples(
            index=False,
            name=None
        ),
        total=len(df_biblio),
        desc="Extracting raw keywords"
    )
]

df_biblio["n_raw_keywords"] = (
    df_biblio["raw_keywords"]
    .str.len()
)

# ==================================================
# 4. Keyword normalization dictionary
# ==================================================

keyword_groups = {

    # ----------------------------------------------
    # Veterinary public health
    # ----------------------------------------------

    "One Health": [
        "one health",
        "one-health"
    ],

    "zoonosis": [
        "zoonosis",
        "zoonoses"
    ],

    "zoonotic disease": [
        "zoonotic disease",
        "zoonotic diseases"
    ],

    # ----------------------------------------------
    # Infectious diseases
    # ----------------------------------------------

    "infection": [
        "infection",
        "infections"
    ],

    "infectious disease": [
        "infectious disease",
        "infectious diseases"
    ],

    "bacterial infection": [
        "bacterial infection",
        "bacterial infections"
    ],

    "viral infection": [
        "viral infection",
        "viral infections"
    ],

    "parasitic infection": [
        "parasitic infection",
        "parasitic infections"
    ],

    # ----------------------------------------------
    # Antimicrobial resistance
    # ----------------------------------------------

    "antimicrobial resistance": [
        "antimicrobial resistance",
        "anti-microbial resistance",
        "amr"
    ],

    "antibiotic resistance": [
        "antibiotic resistance",
        "antibacterial resistance"
    ],

    "multidrug resistance": [
        "multidrug resistance",
        "multi-drug resistance",
        "multi drug resistance"
    ],

    "antimicrobial susceptibility": [
        "antimicrobial susceptibility",
        "antimicrobial sensitivity"
    ],

    # ----------------------------------------------
    # Epidemiology
    # ----------------------------------------------

    "risk factor": [
        "risk factor",
        "risk factors"
    ],

    "diagnosis": [
        "diagnosis",
        "diagnoses",
        "diagnostics"
    ],

    # ----------------------------------------------
    # Laboratory methods
    # ----------------------------------------------

    "PCR": [
        "pcr",
        "polymerase chain reaction"
    ],

    "real-time PCR": [
        "real-time pcr",
        "real time pcr",
        "real-time polymerase chain reaction",
        "real time polymerase chain reaction"
    ],

    "RT-PCR": [
        "rt-pcr",
        "reverse transcription pcr",
        "reverse transcription polymerase chain reaction"
    ],

    "ELISA": [
        "elisa",
        "enzyme-linked immunosorbent assay",
        "enzyme linked immunosorbent assay"
    ],

    # ----------------------------------------------
    # Immune and host responses
    # ----------------------------------------------

    "immune response": [
        "immune response",
        "immune responses",
        "host immune response"
    ],

    "inflammation": [
        "inflammation",
        "inflammatory response",
        "inflammatory responses"
    ],

    "oxidative stress": [
        "oxidative stress"
    ],

    "antioxidant": [
        "antioxidant",
        "antioxidants"
    ],

    "cytokine": [
        "cytokine",
        "cytokines"
    ],

    # ----------------------------------------------
    # Companion animals
    # ----------------------------------------------

    "dog": [
        "dog",
        "dogs",
        "canine",
        "canis familiaris",
        "canis lupus familiaris"
    ],

    "cat": [
        "cat",
        "cats",
        "feline",
        "felis catus"
    ],

    "horse": [
        "horse",
        "horses",
        "equine",
        "equus caballus"
    ],

    # ----------------------------------------------
    # Livestock
    # ----------------------------------------------

    "cattle": [
        "cattle",
        "cow",
        "cows",
        "bovine",
        "bos taurus"
    ],

    "sheep": [
        "sheep",
        "ovine",
        "ovis aries"
    ],

    "goat": [
        "goat",
        "goats",
        "caprine",
        "capra hircus"
    ],

    "pig": [
        "pig",
        "pigs",
        "swine",
        "porcine"
    ],

    "chicken": [
        "chicken",
        "chickens",
        "gallus gallus domesticus"
    ],

    "broiler": [
        "broiler",
        "broilers",
        "broiler chicken",
        "broiler chickens"
    ],

    # ----------------------------------------------
    # Aquatic animals
    # ----------------------------------------------

    "fish": [
        "fish",
        "fishes"
    ],

    "rainbow trout": [
        "rainbow trout",
        "oncorhynchus mykiss"
    ],

    "Atlantic salmon": [
        "atlantic salmon",
        "salmo salar"
    ],

    "Nile tilapia": [
        "nile tilapia",
        "oreochromis niloticus"
    ],

    "zebrafish": [
        "zebrafish",
        "zebra fish",
        "danio rerio"
    ],

    "Pacific white shrimp": [
        "pacific white shrimp",
        "whiteleg shrimp",
        "litopenaeus vannamei",
        "penaeus vannamei"
    ],

    # ----------------------------------------------
    # Common pathogens
    # ----------------------------------------------

    "Escherichia coli": [
        "escherichia coli",
        "e. coli",
        "e.coli"
    ],

    "Staphylococcus aureus": [
        "staphylococcus aureus",
        "s. aureus",
        "s.aureus"
    ],

    "Salmonella": [
        "salmonella",
        "salmonella spp.",
        "salmonella spp"
    ],

    "Campylobacter": [
        "campylobacter",
        "campylobacter spp.",
        "campylobacter spp"
    ],

    "Toxoplasma gondii": [
        "toxoplasma gondii",
        "t. gondii",
        "t.gondii"
    ],

    # ----------------------------------------------
    # Animal nutrition and welfare
    # ----------------------------------------------

    "probiotic": [
        "probiotic",
        "probiotics"
    ],

    "prebiotic": [
        "prebiotic",
        "prebiotics"
    ],

    "feed additive": [
        "feed additive",
        "feed additives"
    ],

    "animal welfare": [
        "animal welfare",
        "animal well-being",
        "animal wellbeing"
    ],

    "behavior": [
        "behavior",
        "behaviour"
    ],

    "animal behavior": [
        "animal behavior",
        "animal behaviour"
    ],

    # ----------------------------------------------
    # Microbiome
    # ----------------------------------------------

    "gut microbiota": [
        "gut microbiota",
        "intestinal microbiota"
    ],

    "gut microbiome": [
        "gut microbiome",
        "intestinal microbiome"
    ],

    # ----------------------------------------------
    # Reproduction
    # ----------------------------------------------

    "artificial insemination": [
        "artificial insemination"
    ],

    "embryo transfer": [
        "embryo transfer",
        "embryo transfers"
    ],

    "in vitro fertilization": [
        "in vitro fertilization",
        "in vitro fertilisation",
        "ivf"
    ]
}

keyword_normalization = {}

for canonical, variants in keyword_groups.items():

    for variant in [canonical] + variants:

        key = normalize_keyword_text(variant)

        if (
            key in keyword_normalization
            and keyword_normalization[key] != canonical
        ):

            raise ValueError(
                f"Conflicting keyword mapping: {key}"
            )

        keyword_normalization[key] = canonical

print(
    f"Normalization dictionary: "
    f"{len(keyword_normalization):,} entries"
)

# ==================================================
# 5. Exclude generic indexing terms
# ==================================================

keyword_exclusion = {

    # Generic indexing terms
    "article",
    "review",
    "review article",
    "nonhuman",
    "non-human",
    "human",
    "humans",
    "animal",
    "animals",
    "animalia",

    # Generic demographic terms
    "male",
    "female",
    "adult",
    "adults",

    # Generic study descriptors
    "controlled study",
    "major clinical study",
    "clinical article",
    "comparative study",
    "experimental study",
    "animal experiment",
    "animal experiments",
    "animal model",
    "animal models",
    "priority journal",

    # Generic experimental terms
    "in vitro study",
    "in vitro studies",
    "in vivo study",
    "in vivo studies",
    "molecular sequence data",
    "dna extraction",

    # Generic publication descriptors
    "case report",
    "case reports",
    "research article",
    "journal article",

    # Missing values
    "nan",
    "none",
    "null",
    "n/a"
}

keyword_exclusion = {
    normalize_keyword_text(kw)
    for kw in keyword_exclusion
}

# ==================================================
# 6. Clean and standardize individual keywords
# ==================================================

def clean_keyword(keyword):

    key = normalize_keyword_text(keyword)

    if not key:
        return None

    if key in keyword_exclusion:
        return None

    # Remove purely numerical keywords
    if re.fullmatch(
        r"[\d\s.,%+-]+",
        key
    ):
        return None

    # Remove single-character keywords
    if len(key) < 2:
        return None

    canonical = keyword_normalization.get(
        key,
        key
    )

    if (
        normalize_keyword_text(canonical)
        in keyword_exclusion
    ):
        return None

    return canonical


def clean_keyword_list(keyword_list):

    cleaned = []

    for keyword in keyword_list:

        result = clean_keyword(keyword)

        if result is not None:
            cleaned.append(result)

    # Deduplicate after synonym normalization
    return list(dict.fromkeys(cleaned))

# ==================================================
# 7. Apply keyword preprocessing
# ==================================================

tqdm.pandas(
    desc="Cleaning and standardizing keywords"
)

df_biblio["clean_keywords"] = (
    df_biblio["raw_keywords"]
    .progress_apply(clean_keyword_list)
)

df_biblio["n_clean_keywords"] = (
    df_biblio["clean_keywords"]
    .str.len()
)

# ==================================================
# 8. Raw and cleaned keyword frequencies
# ==================================================

raw_counter = Counter(
    keyword
    for keywords in df_biblio["raw_keywords"]
    for keyword in keywords
)

clean_counter = Counter(
    keyword
    for keywords in df_biblio["clean_keywords"]
    for keyword in keywords
)


def counter_to_dataframe(counter):

    result = pd.DataFrame(
        counter.items(),
        columns=["Keyword", "Frequency"]
    )

    result = (
        result
        .sort_values(
            ["Frequency", "Keyword"],
            ascending=[False, True]
        )
        .reset_index(drop=True)
    )

    result.insert(
        0,
        "Rank",
        np.arange(1, len(result) + 1)
    )

    return result


raw_keyword_freq = counter_to_dataframe(
    raw_counter
)

final_keyword_freq = counter_to_dataframe(
    clean_counter
)

# ==================================================
# 9. Keyword normalization audit
# ==================================================

keyword_audit_records = []

for keyword, frequency in raw_counter.items():

    normalized = clean_keyword(keyword)

    if normalized is None:

        status = "Excluded"

    elif normalized != keyword:

        status = "Normalized"

    else:

        status = "Unchanged"

    keyword_audit_records.append({
        "Raw keyword": keyword,
        "Normalized keyword": normalized,
        "Raw frequency": frequency,
        "Status": status
    })

df_keyword_audit = (
    pd.DataFrame(keyword_audit_records)
    .sort_values(
        "Raw frequency",
        ascending=False
    )
    .reset_index(drop=True)
)

# ==================================================
# 10. Keyword coverage
# ==================================================

n_documents = len(df_biblio)

n_raw_documents = (
    df_biblio["n_raw_keywords"]
    .gt(0)
    .sum()
)

n_clean_documents = (
    df_biblio["n_clean_keywords"]
    .gt(0)
    .sum()
)

n_raw_unique = len(raw_counter)

n_clean_unique = len(clean_counter)

n_raw_occurrences = sum(
    raw_counter.values()
)

n_clean_occurrences = sum(
    clean_counter.values()
)

df_keyword_qc = pd.DataFrame({
    "Metric": [

        "Total bibliometric documents",

        "Documents with raw keywords",

        "Documents with cleaned keywords",

        "Documents without cleaned keywords",

        "Raw keyword coverage (%)",

        "Cleaned keyword coverage (%)",

        "Unique raw keywords",

        "Unique cleaned keywords",

        "Raw keyword occurrences",

        "Cleaned keyword occurrences",

        "Mean raw keywords per document",

        "Mean cleaned keywords per document"
    ],

    "Value": [

        n_documents,

        n_raw_documents,

        n_clean_documents,

        n_documents - n_clean_documents,

        n_raw_documents / n_documents * 100,

        n_clean_documents / n_documents * 100,

        n_raw_unique,

        n_clean_unique,

        n_raw_occurrences,

        n_clean_occurrences,

        df_biblio["n_raw_keywords"].mean(),

        df_biblio["n_clean_keywords"].mean()
    ]
})

print("=" * 75)
print("KEYWORD PREPROCESSING SUMMARY")
print("=" * 75)

display(
    df_keyword_qc.round(3)
)

# ==================================================
# 11. Display raw keyword frequency
# ==================================================

print("\n[Top 50 raw keywords]")

display(
    raw_keyword_freq.head(50)
)

# ==================================================
# 12. Display cleaned keyword frequency
# ==================================================

print("\n[Top 50 cleaned keywords]")

display(
    final_keyword_freq.head(50)
)

# ==================================================
# 13. Inspect excluded keywords
# ==================================================

print("\n[Top 50 excluded keywords]")

display(
    df_keyword_audit.loc[
        df_keyword_audit["Status"].eq("Excluded")
    ].head(50)
)

# ==================================================
# 14. Inspect normalized keywords
# ==================================================

print("\n[Top 50 normalized keywords]")

display(
    df_keyword_audit.loc[
        df_keyword_audit["Status"].eq("Normalized")
    ].head(50)
)

# ==================================================
# 15. Annual keyword coverage
# ==================================================

df_keyword_annual = (
    df_biblio
    .assign(
        Has_raw_keywords=(
            df_biblio["n_raw_keywords"].gt(0)
        ),

        Has_clean_keywords=(
            df_biblio["n_clean_keywords"].gt(0)
        )
    )
    .groupby("Year")
    .agg(
        Documents=("Document_ID", "count"),

        Documents_with_raw_keywords=(
            "Has_raw_keywords",
            "sum"
        ),

        Documents_with_clean_keywords=(
            "Has_clean_keywords",
            "sum"
        ),

        Mean_raw_keywords=(
            "n_raw_keywords",
            "mean"
        ),

        Mean_clean_keywords=(
            "n_clean_keywords",
            "mean"
        )
    )
    .reset_index()
)

df_keyword_annual["Keyword_coverage (%)"] = (
    df_keyword_annual["Documents_with_clean_keywords"]
    / df_keyword_annual["Documents"]
    * 100
)

print("\n[Annual keyword coverage]")

display(
    df_keyword_annual.round(3)
)

# ==================================================
# 16. Journal-level keyword coverage
# ==================================================

df_keyword_journal = (
    df_biblio
    .assign(
        Has_clean_keywords=(
            df_biblio["n_clean_keywords"].gt(0)
        )
    )
    .groupby("Journal")
    .agg(
        Documents=("Document_ID", "count"),

        Documents_with_keywords=(
            "Has_clean_keywords",
            "sum"
        ),

        Mean_keywords=(
            "n_clean_keywords",
            "mean"
        )
    )
    .reset_index()
)

df_keyword_journal["Keyword_coverage (%)"] = (
    df_keyword_journal["Documents_with_keywords"]
    / df_keyword_journal["Documents"]
    * 100
)

df_keyword_journal = (
    df_keyword_journal
    .sort_values(
        "Documents",
        ascending=False
    )
    .reset_index(drop=True)
)

print("\n[Journal-level keyword coverage]")

display(
    df_keyword_journal.round(3)
)

# ==================================================
# 17. Validation
# ==================================================

assert (
    df_biblio["n_clean_keywords"]
    <= df_biblio["n_raw_keywords"]
).all()

assert all(
    len(keywords) == len(set(keywords))
    for keywords in df_biblio["clean_keywords"]
)

assert all(
    frequency <= n_documents
    for frequency in clean_counter.values()
)

assert (
    final_keyword_freq["Frequency"].sum()
    == df_biblio["n_clean_keywords"].sum()
)

if not clean_counter:
    raise ValueError(
        "No cleaned keywords remain."
    )

# ==================================================
# 18. Export numerical results
# ==================================================

keyword_output_tables = {

    "Keyword_Raw_Frequency.csv":
        raw_keyword_freq,

    "Keyword_Cleaned_Frequency.csv":
        final_keyword_freq,

    "Keyword_Normalization_Audit.csv":
        df_keyword_audit,

    "Keyword_Preprocessing_QC.csv":
        df_keyword_qc,

    "Keyword_Annual_Coverage.csv":
        df_keyword_annual,

    "Keyword_Journal_Coverage.csv":
        df_keyword_journal
}

for filename, table in keyword_output_tables.items():

    table.to_csv(
        TABLE_DIR / filename,
        index=False,
        encoding="utf-8-sig"
    )

# ==================================================
# 19. Save preprocessing dictionary
# ==================================================

df_keyword_dictionary = pd.DataFrame(
    keyword_normalization.items(),
    columns=[
        "Original keyword",
        "Standardized keyword"
    ]
)

df_keyword_dictionary.to_csv(
    TABLE_DIR / "Keyword_Normalization_Dictionary.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame({
    "Excluded keyword": sorted(keyword_exclusion)
}).to_csv(
    TABLE_DIR / "Keyword_Exclusion_List.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# 20. Final report
# ==================================================

print("\n" + "=" * 75)
print("KEYWORD PREPROCESSING COMPLETED")
print("=" * 75)

print(
    f"Total documents         : "
    f"{n_documents:,}"
)

print(
    f"Documents with keywords : "
    f"{n_clean_documents:,}"
)

print(
    f"Keyword coverage        : "
    f"{n_clean_documents / n_documents * 100:.2f}%"
)

print(
    f"Unique raw keywords     : "
    f"{n_raw_unique:,}"
)

print(
    f"Unique cleaned keywords : "
    f"{n_clean_unique:,}"
)

print(
    f"Raw occurrences         : "
    f"{n_raw_occurrences:,}"
)

print(
    f"Cleaned occurrences     : "
    f"{n_clean_occurrences:,}"
)

print(
    f"Mean cleaned keywords   : "
    f"{df_biblio['n_clean_keywords'].mean():.2f}"
)

print("=" * 75)

gc.collect()

print("\nCell 12 completed successfully.")

# %%
# ==================================================
# Cell 12-1. Additional keyword refinement
# ==================================================

from collections import Counter

# ==================================================
# 1. Additional generic indexing terms
# ==================================================

additional_exclusion = {

    # Generic disciplinary descriptors
    "veterinary medicine",
    "veterinary",
    "animal disease",
    "animal diseases",
    "chemistry",

    # Generic specimen descriptors
    "animal tissue",
    "animal tissues",
    "animal cell",
    "animal cells",

    # Generic indexing categories
    "unclassified drug",
    "unclassified drugs",
    "unclassified animal",
    "unclassified animals",
    "animal food",
    "drug effect",
    "drug effects",
    "procedures",
    "procedure",
    "isolation and purification"
}

additional_exclusion = {
    normalize_keyword_text(kw)
    for kw in additional_exclusion
}

# ==================================================
# 2. Update keyword exclusion list
# ==================================================

previous_exclusion = keyword_exclusion.copy()

keyword_exclusion.update(
    additional_exclusion
)

print(
    f"Previous exclusion terms : "
    f"{len(previous_exclusion):,}"
)

print(
    f"Additional exclusion terms: "
    f"{len(keyword_exclusion - previous_exclusion):,}"
)

print(
    f"Total exclusion terms    : "
    f"{len(keyword_exclusion):,}"
)

# ==================================================
# 3. Reconstruct cleaned keywords
# ==================================================

tqdm.pandas(
    desc="Refining keywords"
)

df_biblio["clean_keywords"] = (
    df_biblio["raw_keywords"]
    .progress_apply(clean_keyword_list)
)

df_biblio["n_clean_keywords"] = (
    df_biblio["clean_keywords"]
    .str.len()
)

# ==================================================
# 4. Recalculate keyword frequency
# ==================================================

clean_counter = Counter(
    keyword
    for keywords in df_biblio["clean_keywords"]
    for keyword in keywords
)

final_keyword_freq = counter_to_dataframe(
    clean_counter
)

# Document-level keyword prevalence
final_keyword_freq["Prevalence (%)"] = (
    final_keyword_freq["Frequency"]
    / len(df_biblio)
    * 100
)

# ==================================================
# 5. Update keyword normalization audit
# ==================================================

keyword_audit_records = []

for keyword, frequency in raw_counter.items():

    normalized = clean_keyword(keyword)

    if normalized is None:
        status = "Excluded"

    elif normalized != keyword:
        status = "Normalized"

    else:
        status = "Unchanged"

    keyword_audit_records.append({
        "Raw keyword": keyword,
        "Normalized keyword": normalized,
        "Raw frequency": frequency,
        "Status": status
    })

df_keyword_audit = (
    pd.DataFrame(keyword_audit_records)
    .sort_values(
        "Raw frequency",
        ascending=False
    )
    .reset_index(drop=True)
)

# ==================================================
# 6. Inspect additionally excluded keywords
# ==================================================

df_additional_excluded = (
    df_keyword_audit.loc[
        df_keyword_audit["Raw keyword"]
        .isin(additional_exclusion)
    ]
    .sort_values(
        "Raw frequency",
        ascending=False
    )
    .reset_index(drop=True)
)

print("\n[Additionally excluded keywords]")

display(df_additional_excluded)

# ==================================================
# 7. Updated keyword coverage
# ==================================================

n_documents = len(df_biblio)

n_raw_documents = (
    df_biblio["n_raw_keywords"].gt(0).sum()
)

n_clean_documents = (
    df_biblio["n_clean_keywords"].gt(0).sum()
)

n_raw_unique = len(raw_counter)
n_clean_unique = len(clean_counter)

n_raw_occurrences = sum(
    raw_counter.values()
)

n_clean_occurrences = sum(
    clean_counter.values()
)

df_keyword_qc = pd.DataFrame({
    "Metric": [
        "Total bibliometric documents",
        "Documents with raw keywords",
        "Documents with cleaned keywords",
        "Documents without cleaned keywords",
        "Raw keyword coverage (%)",
        "Cleaned keyword coverage (%)",
        "Unique raw keywords",
        "Unique cleaned keywords",
        "Raw keyword occurrences",
        "Cleaned keyword occurrences",
        "Mean raw keywords per document",
        "Mean cleaned keywords per document"
    ],

    "Value": [
        n_documents,
        n_raw_documents,
        n_clean_documents,
        n_documents - n_clean_documents,
        n_raw_documents / n_documents * 100,
        n_clean_documents / n_documents * 100,
        n_raw_unique,
        n_clean_unique,
        n_raw_occurrences,
        n_clean_occurrences,
        df_biblio["n_raw_keywords"].mean(),
        df_biblio["n_clean_keywords"].mean()
    ]
})

print("\n[Updated keyword preprocessing summary]")

display(df_keyword_qc.round(3))

# ==================================================
# 8. Update annual keyword coverage
# ==================================================

df_keyword_annual = (
    df_biblio
    .assign(
        Has_raw_keywords=(
            df_biblio["n_raw_keywords"].gt(0)
        ),
        Has_clean_keywords=(
            df_biblio["n_clean_keywords"].gt(0)
        )
    )
    .groupby("Year")
    .agg(
        Documents=("Document_ID", "count"),
        Documents_with_raw_keywords=(
            "Has_raw_keywords", "sum"
        ),
        Documents_with_clean_keywords=(
            "Has_clean_keywords", "sum"
        ),
        Mean_raw_keywords=(
            "n_raw_keywords", "mean"
        ),
        Mean_clean_keywords=(
            "n_clean_keywords", "mean"
        )
    )
    .reset_index()
)

df_keyword_annual["Keyword_coverage (%)"] = (
    df_keyword_annual["Documents_with_clean_keywords"]
    / df_keyword_annual["Documents"]
    * 100
)

# ==================================================
# 9. Update journal-level keyword coverage
# ==================================================

df_keyword_journal = (
    df_biblio
    .assign(
        Has_clean_keywords=(
            df_biblio["n_clean_keywords"].gt(0)
        )
    )
    .groupby("Journal")
    .agg(
        Documents=("Document_ID", "count"),
        Documents_with_keywords=(
            "Has_clean_keywords", "sum"
        ),
        Mean_keywords=(
            "n_clean_keywords", "mean"
        )
    )
    .reset_index()
)

df_keyword_journal["Keyword_coverage (%)"] = (
    df_keyword_journal["Documents_with_keywords"]
    / df_keyword_journal["Documents"]
    * 100
)

df_keyword_journal = (
    df_keyword_journal
    .sort_values("Documents", ascending=False)
    .reset_index(drop=True)
)

# ==================================================
# 10. Display refined keyword frequency
# ==================================================

print("\n[Top 100 refined keywords]")

display(
    final_keyword_freq
    .head(100)
    .style
    .format({
        "Frequency": "{:,}",
        "Prevalence (%)": "{:.2f}"
    })
    .hide(axis="index")
)

# ==================================================
# 11. Validation
# ==================================================

assert all(
    normalize_keyword_text(kw)
    not in keyword_exclusion
    for kw in clean_counter
)

assert all(
    len(keywords) == len(set(keywords))
    for keywords in df_biblio["clean_keywords"]
)

assert (
    final_keyword_freq["Frequency"].sum()
    == df_biblio["n_clean_keywords"].sum()
)

assert (
    df_biblio["n_clean_keywords"]
    <= df_biblio["n_raw_keywords"]
).all()

assert len(clean_counter) > 0

# ==================================================
# 12. Update exported numerical results
# ==================================================

updated_keyword_tables = {

    "Keyword_Cleaned_Frequency.csv":
        final_keyword_freq,

    "Keyword_Normalization_Audit.csv":
        df_keyword_audit,

    "Keyword_Preprocessing_QC.csv":
        df_keyword_qc,

    "Keyword_Annual_Coverage.csv":
        df_keyword_annual,

    "Keyword_Journal_Coverage.csv":
        df_keyword_journal,

    "Keyword_Additional_Exclusions.csv":
        df_additional_excluded
}

for filename, table in updated_keyword_tables.items():

    table.to_csv(
        TABLE_DIR / filename,
        index=False,
        encoding="utf-8-sig"
    )

pd.DataFrame({
    "Excluded keyword": sorted(keyword_exclusion)
}).to_csv(
    TABLE_DIR / "Keyword_Exclusion_List.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# 13. Final report
# ==================================================

print("\n" + "=" * 75)
print("ADDITIONAL KEYWORD REFINEMENT COMPLETED")
print("=" * 75)

print(
    f"Unique refined keywords : "
    f"{n_clean_unique:,}"
)

print(
    f"Refined occurrences     : "
    f"{n_clean_occurrences:,}"
)

print(
    f"Documents with keywords : "
    f"{n_clean_documents:,}"
)

print(
    f"Keyword coverage        : "
    f"{n_clean_documents / n_documents * 100:.2f}%"
)

print(
    f"Mean keywords/document  : "
    f"{df_biblio['n_clean_keywords'].mean():.2f}"
)

print("=" * 75)

gc.collect()

print("\nCell 12-1 completed successfully.")

# %%
# ==================================================
# Cell 12-2. Final keyword harmonization
# ==================================================

from collections import Counter

# ==================================================
# 1. Additional synonym dictionary
# ==================================================

additional_keyword_groups = {

    # Animal diseases
    "cattle disease": [
        "cattle disease",
        "cattle diseases"
    ],

    "dog disease": [
        "dog disease",
        "dog diseases",
        "canine disease",
        "canine diseases"
    ],

    "cat disease": [
        "cat disease",
        "cat diseases",
        "feline disease",
        "feline diseases"
    ],

    "fish disease": [
        "fish disease",
        "fish diseases"
    ],

    "swine disease": [
        "swine disease",
        "swine diseases",
        "pig disease",
        "pig diseases",
        "porcine disease",
        "porcine diseases"
    ],

    "poultry disease": [
        "poultry disease",
        "poultry diseases"
    ],

    "bird disease": [
        "bird disease",
        "bird diseases",
        "avian disease",
        "avian diseases"
    ],

    "horse disease": [
        "horse disease",
        "horse diseases",
        "equine disease",
        "equine diseases"
    ],

    # Immunology
    "innate immunity": [
        "innate immunity",
        "immunity, innate"
    ],

    "adaptive immunity": [
        "adaptive immunity",
        "immunity, adaptive"
    ],

    # Microbiota
    "gut microbiota": [
        "gut microbiota",
        "intestinal microbiota",
        "intestine flora",
        "intestinal flora",
        "gut flora"
    ],

    # Molecular biology
    "mRNA": [
        "mrna",
        "messenger rna",
        "rna, messenger"
    ],

    "microRNA": [
        "microrna",
        "micrornas",
        "micro rna",
        "mirna",
        "mirnas"
    ],

    # Laboratory animals
    "mouse": [
        "mouse",
        "mice",
        "mus musculus"
    ],

    "rat": [
        "rat",
        "rats"
    ],

    # Sample terminology
    "feces": [
        "feces",
        "faeces"
    ],

    "feces analysis": [
        "feces analysis",
        "faeces analysis"
    ],

    # Molecular analysis
    "western blotting": [
        "western blotting",
        "western blot",
        "western blots"
    ],

    "tumor necrosis factor": [
        "tumor necrosis factor",
        "tumour necrosis factor"
    ],

    # Nutrition
    "diet supplementation": [
        "diet supplementation",
        "dietary supplementation"
    ],

    # Study methods
    "questionnaire": [
        "questionnaire",
        "questionnaires"
    ],

    "retrospective study": [
        "retrospective study",
        "retrospective studies"
    ]
}

# ==================================================
# 2. Update normalization dictionary
# ==================================================

previous_dictionary = keyword_normalization.copy()

for canonical, variants in additional_keyword_groups.items():

    for variant in [canonical] + variants:

        key = normalize_keyword_text(variant)

        keyword_normalization[key] = canonical

print(
    f"Previous dictionary entries : "
    f"{len(previous_dictionary):,}"
)

print(
    f"Updated dictionary entries  : "
    f"{len(keyword_normalization):,}"
)

# ==================================================
# 3. Reconstruct final cleaned keywords
# ==================================================

tqdm.pandas(
    desc="Final keyword harmonization"
)

df_biblio["clean_keywords"] = (
    df_biblio["raw_keywords"]
    .progress_apply(clean_keyword_list)
)

df_biblio["n_clean_keywords"] = (
    df_biblio["clean_keywords"]
    .str.len()
)

# ==================================================
# 4. Recalculate final keyword frequencies
# ==================================================

clean_counter = Counter(
    keyword
    for keywords in df_biblio["clean_keywords"]
    for keyword in keywords
)

final_keyword_freq = counter_to_dataframe(
    clean_counter
)

final_keyword_freq["Prevalence (%)"] = (
    final_keyword_freq["Frequency"]
    / len(df_biblio)
    * 100
)

# ==================================================
# 5. Update normalization audit
# ==================================================

keyword_audit_records = []

for keyword, frequency in raw_counter.items():

    normalized = clean_keyword(keyword)

    if normalized is None:

        status = "Excluded"

    elif normalized != keyword:

        status = "Normalized"

    else:

        status = "Unchanged"

    keyword_audit_records.append({
        "Raw keyword": keyword,
        "Normalized keyword": normalized,
        "Raw frequency": frequency,
        "Status": status
    })

df_keyword_audit = (
    pd.DataFrame(keyword_audit_records)
    .sort_values(
        "Raw frequency",
        ascending=False
    )
    .reset_index(drop=True)
)

# ==================================================
# 6. Check harmonized keywords
# ==================================================

df_harmonization_summary = (
    final_keyword_freq.loc[
        final_keyword_freq["Keyword"]
        .isin(additional_keyword_groups.keys())
    ]
    .copy()
    .reset_index(drop=True)
)

print("\n[Harmonized keyword frequencies]")

display(
    df_harmonization_summary
    .style
    .format({
        "Frequency": "{:,}",
        "Prevalence (%)": "{:.2f}"
    })
    .hide(axis="index")
)

# ==================================================
# 7. Update final quality-control statistics
# ==================================================

n_documents = len(df_biblio)

n_raw_documents = (
    df_biblio["n_raw_keywords"].gt(0).sum()
)

n_clean_documents = (
    df_biblio["n_clean_keywords"].gt(0).sum()
)

n_raw_unique = len(raw_counter)
n_clean_unique = len(clean_counter)

n_raw_occurrences = sum(raw_counter.values())
n_clean_occurrences = sum(clean_counter.values())

df_keyword_qc = pd.DataFrame({
    "Metric": [
        "Total bibliometric documents",
        "Documents with raw keywords",
        "Documents with cleaned keywords",
        "Documents without cleaned keywords",
        "Raw keyword coverage (%)",
        "Cleaned keyword coverage (%)",
        "Unique raw keywords",
        "Unique cleaned keywords",
        "Raw keyword occurrences",
        "Cleaned keyword occurrences",
        "Mean raw keywords per document",
        "Mean cleaned keywords per document"
    ],

    "Value": [
        n_documents,
        n_raw_documents,
        n_clean_documents,
        n_documents - n_clean_documents,
        n_raw_documents / n_documents * 100,
        n_clean_documents / n_documents * 100,
        n_raw_unique,
        n_clean_unique,
        n_raw_occurrences,
        n_clean_occurrences,
        df_biblio["n_raw_keywords"].mean(),
        df_biblio["n_clean_keywords"].mean()
    ]
})

print("\n[Final keyword preprocessing summary]")

display(df_keyword_qc.round(3))

# ==================================================
# 8. Update annual and journal-level coverage
# ==================================================

keyword_qc_base = df_biblio.assign(
    Has_raw_keywords=(
        df_biblio["n_raw_keywords"].gt(0)
    ),
    Has_clean_keywords=(
        df_biblio["n_clean_keywords"].gt(0)
    )
)

df_keyword_annual = (
    keyword_qc_base
    .groupby("Year")
    .agg(
        Documents=("Document_ID", "count"),
        Documents_with_raw_keywords=(
            "Has_raw_keywords", "sum"
        ),
        Documents_with_clean_keywords=(
            "Has_clean_keywords", "sum"
        ),
        Mean_raw_keywords=(
            "n_raw_keywords", "mean"
        ),
        Mean_clean_keywords=(
            "n_clean_keywords", "mean"
        )
    )
    .reset_index()
)

df_keyword_annual["Keyword_coverage (%)"] = (
    df_keyword_annual["Documents_with_clean_keywords"]
    / df_keyword_annual["Documents"]
    * 100
)

df_keyword_journal = (
    keyword_qc_base
    .groupby("Journal")
    .agg(
        Documents=("Document_ID", "count"),
        Documents_with_keywords=(
            "Has_clean_keywords", "sum"
        ),
        Mean_keywords=(
            "n_clean_keywords", "mean"
        )
    )
    .reset_index()
    .sort_values(
        "Documents",
        ascending=False
    )
    .reset_index(drop=True)
)

df_keyword_journal["Keyword_coverage (%)"] = (
    df_keyword_journal["Documents_with_keywords"]
    / df_keyword_journal["Documents"]
    * 100
)

# ==================================================
# 9. Display final top 100 keywords
# ==================================================

print("\n[Final top 100 keywords]")

display(
    final_keyword_freq
    .head(100)
    .style
    .format({
        "Frequency": "{:,}",
        "Prevalence (%)": "{:.2f}"
    })
    .hide(axis="index")
)

# ==================================================
# 10. Final validation
# ==================================================

assert all(
    len(keywords) == len(set(keywords))
    for keywords in df_biblio["clean_keywords"]
)

assert (
    final_keyword_freq["Frequency"].sum()
    == df_biblio["n_clean_keywords"].sum()
)

assert (
    df_biblio["n_clean_keywords"]
    <= df_biblio["n_raw_keywords"]
).all()

assert all(
    frequency <= n_documents
    for frequency in clean_counter.values()
)

assert all(
    normalize_keyword_text(kw)
    not in keyword_exclusion
    for kw in clean_counter
)

# ==================================================
# 11. Export final preprocessing results
# ==================================================

df_keyword_dictionary = pd.DataFrame(
    keyword_normalization.items(),
    columns=[
        "Original keyword",
        "Standardized keyword"
    ]
)

df_keyword_dictionary = (
    df_keyword_dictionary
    .sort_values(
        ["Standardized keyword", "Original keyword"]
    )
    .reset_index(drop=True)
)

final_keyword_tables = {

    "Keyword_Cleaned_Frequency.csv":
        final_keyword_freq,

    "Keyword_Normalization_Audit.csv":
        df_keyword_audit,

    "Keyword_Preprocessing_QC.csv":
        df_keyword_qc,

    "Keyword_Normalization_Dictionary.csv":
        df_keyword_dictionary,

    "Keyword_Harmonization_Summary.csv":
        df_harmonization_summary,

    "Keyword_Annual_Coverage.csv":
        df_keyword_annual,

    "Keyword_Journal_Coverage.csv":
        df_keyword_journal
}

for filename, table in final_keyword_tables.items():

    table.to_csv(
        TABLE_DIR / filename,
        index=False,
        encoding="utf-8-sig"
    )

# Save document-level keyword information
df_keyword_documents = df_biblio[
    [
        "Document_ID",
        "Year",
        "Journal",
        "raw_keywords",
        "clean_keywords",
        "n_raw_keywords",
        "n_clean_keywords"
    ]
].copy()

if parquet_available:

    df_keyword_documents.to_parquet(
        DATA_DIR / "Veterinary_Keyword_Dataset.parquet",
        index=False
    )

else:

    df_keyword_documents.to_csv(
        DATA_DIR / "Veterinary_Keyword_Dataset.csv",
        index=False,
        encoding="utf-8-sig"
    )

# ==================================================
# 12. Final report
# ==================================================

print("\n" + "=" * 75)
print("FINAL KEYWORD HARMONIZATION COMPLETED")
print("=" * 75)

print(f"Total documents          : {n_documents:,}")
print(f"Documents with keywords  : {n_clean_documents:,}")
print(f"Unique raw keywords      : {n_raw_unique:,}")
print(f"Unique final keywords    : {n_clean_unique:,}")
print(f"Raw keyword occurrences  : {n_raw_occurrences:,}")
print(f"Final keyword occurrences: {n_clean_occurrences:,}")

print(
    f"Keyword coverage         : "
    f"{n_clean_documents / n_documents * 100:.2f}%"
)

print("=" * 75)

gc.collect()

print("\nCell 12-2 completed successfully.")

# %%
# ==================================================
# Cell 13. Overall and period-specific
#          keyword frequency (Table 2)
# ==================================================

from collections import Counter

TOP_N_KEYWORDS = 20

# ==================================================
# 1. Restore keyword used in the original manuscript
# ==================================================

for term in ["animal disease", "animal diseases"]:

    key = normalize_keyword_text(term)

    keyword_exclusion.discard(key)

    keyword_normalization[key] = "animal disease"

# Reconstruct cleaned keywords
tqdm.pandas(desc="Finalizing keyword corpus")

df_biblio["clean_keywords"] = (
    df_biblio["raw_keywords"]
    .progress_apply(clean_keyword_list)
)

df_biblio["n_clean_keywords"] = (
    df_biblio["clean_keywords"].str.len()
)

# ==================================================
# 2. Define publication periods
# ==================================================

KEYWORD_PERIODS = {

    "2010–2025": (2010, 2025),

    "2010–2014": (2010, 2014),

    "2015–2019": (2015, 2019),

    "2020–2025": (2020, 2025)
}

# ==================================================
# 3. Keyword frequency calculation function
# ==================================================

def calculate_keyword_frequency(dataset):

    counter = Counter(
        keyword
        for keywords in dataset["clean_keywords"]
        for keyword in set(keywords)
    )

    result = pd.DataFrame(
        counter.items(),
        columns=["Keyword", "Frequency"]
    )

    result = (
        result
        .sort_values(
            ["Frequency", "Keyword"],
            ascending=[False, True]
        )
        .reset_index(drop=True)
    )

    result.insert(
        0,
        "Rank",
        np.arange(1, len(result) + 1)
    )

    result["Prevalence (%)"] = (
        result["Frequency"]
        / max(len(dataset), 1)
        * 100
    )

    return result


# ==================================================
# 4. Calculate overall and period-specific frequencies
# ==================================================

keyword_frequency_by_period = {}

period_summary_records = []

for period, (start, end) in KEYWORD_PERIODS.items():

    subset = df_biblio.loc[
        df_biblio["Year"].between(start, end)
    ]

    frequency_table = calculate_keyword_frequency(
        subset
    )

    keyword_frequency_by_period[period] = (
        frequency_table
    )

    period_summary_records.append({

        "Period": period,

        "Documents": len(subset),

        "Documents with keywords":
            subset["n_clean_keywords"].gt(0).sum(),

        "Unique keywords":
            len(frequency_table),

        "Keyword occurrences":
            frequency_table["Frequency"].sum(),

        "Mean keywords per document":
            subset["n_clean_keywords"].mean(),

        "Keyword coverage (%)":
            subset["n_clean_keywords"].gt(0).mean()
            * 100
    })

    print(
        f"{period}: "
        f"{len(subset):,} documents, "
        f"{len(frequency_table):,} unique keywords"
    )

df_keyword_period_summary = pd.DataFrame(
    period_summary_records
)

# Update overall frequency variables
final_keyword_freq = (
    keyword_frequency_by_period["2010–2025"]
    .copy()
)

clean_counter = Counter(
    dict(zip(
        final_keyword_freq["Keyword"],
        final_keyword_freq["Frequency"]
    ))
)

# ==================================================
# 5. Publication-period summary
# ==================================================

print("\n" + "=" * 75)
print("KEYWORD ANALYSIS BY PUBLICATION PERIOD")
print("=" * 75)

display(
    df_keyword_period_summary.style
    .format({
        "Documents": "{:,}",
        "Documents with keywords": "{:,}",
        "Unique keywords": "{:,}",
        "Keyword occurrences": "{:,}",
        "Mean keywords per document": "{:.2f}",
        "Keyword coverage (%)": "{:.2f}"
    })
    .hide(axis="index")
)

# ==================================================
# 6. Keyword formatting for manuscript
# ==================================================

def format_keyword(keyword):

    if not keyword:
        return ""

    # Capitalize only the initial character
    # Preserve abbreviations and scientific names

    if keyword in ["mRNA", "microRNA"]:
        return keyword

    return keyword[0].upper() + keyword[1:]


def format_keyword_frequency(keyword, frequency):

    return (
        f"{format_keyword(keyword)} "
        f"({int(frequency):,})"
    )


# ==================================================
# 7. Table 2 — Overall top 20 keywords
# ==================================================

overall_top20 = (
    keyword_frequency_by_period["2010–2025"]
    .head(TOP_N_KEYWORDS)
    .copy()
    .reset_index(drop=True)
)

assert len(overall_top20) == TOP_N_KEYWORDS

overall_top20["Keyword (frequency)"] = [

    format_keyword_frequency(keyword, frequency)

    for keyword, frequency in zip(
        overall_top20["Keyword"],
        overall_top20["Frequency"]
    )
]

# Original manuscript layout:
# Ranks 1–5 | 6–10 | 11–15 | 16–20

overall_blocks = []

for i, start in enumerate([0, 5, 10, 15], start=1):

    block = (
        overall_top20
        .iloc[start:start + 5][
            ["Rank", "Keyword (frequency)"]
        ]
        .reset_index(drop=True)
    )

    # Unique internal column names
    block.columns = [
        f"Rank_{i}",
        f"Keyword_{i}"
    ]

    overall_blocks.append(block)

df_table2_overall = pd.concat(
    overall_blocks,
    axis=1
)

# Validate unique column names
assert df_table2_overall.columns.is_unique

# ==================================================
# 8. Display overall top 20 keywords
# ==================================================

print("\n" + "=" * 75)
print("TABLE 2. OVERALL TOP 20 KEYWORDS, 2010–2025")
print("=" * 75)

display(
    df_table2_overall.style
    .set_properties(**{
        "font-family": "Arial",
        "font-size": "11pt"
    })
    .set_properties(
        subset=[
            "Rank_1",
            "Rank_2",
            "Rank_3",
            "Rank_4"
        ],
        **{
            "text-align": "center"
        }
    )
    .set_properties(
        subset=[
            "Keyword_1",
            "Keyword_2",
            "Keyword_3",
            "Keyword_4"
        ],
        **{
            "text-align": "left"
        }
    )
    .set_table_styles([
        {
            "selector": "th",
            "props": [
                ("font-family", "Arial"),
                ("font-size", "11pt"),
                ("font-weight", "bold"),
                ("text-align", "center")
            ]
        }
    ])
    .format_index(
        lambda x: x.split("_")[0],
        axis=1
    )
    .hide(axis="index")
)

# ==================================================
# 9. Table 2 — Period-specific top 20 keywords
# ==================================================

df_table2_period = pd.DataFrame({

    "Rank": np.arange(
        1, TOP_N_KEYWORDS + 1
    )
})

for period in [
    "2010–2014",
    "2015–2019",
    "2020–2025"
]:

    top_keywords = (
        keyword_frequency_by_period[period]
        .head(TOP_N_KEYWORDS)
        .reset_index(drop=True)
    )

    assert len(top_keywords) == TOP_N_KEYWORDS

    df_table2_period[period] = [

        format_keyword_frequency(
            keyword,
            frequency
        )

        for keyword, frequency in zip(
            top_keywords["Keyword"],
            top_keywords["Frequency"]
        )
    ]

# ==================================================
# 10. Display period-specific top 20 keywords
# ==================================================

print("\n" + "=" * 75)
print("TABLE 2. PERIOD-SPECIFIC TOP 20 KEYWORDS")
print("=" * 75)

display(
    df_table2_period.style
    .set_properties(**{
        "font-family": "Arial",
        "font-size": "11pt"
    })
    .set_table_styles([
        {
            "selector": "th",
            "props": [
                ("font-family", "Arial"),
                ("font-size", "11pt"),
                ("font-weight", "bold"),
                ("text-align", "center")
            ]
        }
    ])
    .hide(axis="index")
)

print(
    "\nNote: Numbers in parentheses "
    "indicate frequencies."
)

# ==================================================
# 11. Additional period-specific statistics
# ==================================================

# Combine keywords appearing in the top 20
# of at least one period

selected_keywords = set()

for period, table in keyword_frequency_by_period.items():

    selected_keywords.update(
        table.head(TOP_N_KEYWORDS)["Keyword"]
    )

df_keyword_comparison = pd.DataFrame({
    "Keyword": sorted(selected_keywords)
})

for period, table in keyword_frequency_by_period.items():

    lookup = table.set_index("Keyword")

    df_keyword_comparison[
        f"Rank ({period})"
    ] = (
        df_keyword_comparison["Keyword"]
        .map(lookup["Rank"])
        .astype("Int64")
    )

    df_keyword_comparison[
        f"Frequency ({period})"
    ] = (
        df_keyword_comparison["Keyword"]
        .map(lookup["Frequency"])
        .fillna(0)
        .astype(int)
    )

    df_keyword_comparison[
        f"Prevalence ({period}, %)"
    ] = (
        df_keyword_comparison["Keyword"]
        .map(lookup["Prevalence (%)"])
        .fillna(0)
    )

# ==================================================
# 12. Changes in relative keyword prominence
# ==================================================

df_keyword_comparison[
    "Prevalence change (percentage points)"
] = (

    df_keyword_comparison[
        "Prevalence (2020–2025, %)"
    ]

    - df_keyword_comparison[
        "Prevalence (2010–2014, %)"
    ]
)

df_keyword_comparison[
    "Rank improvement"
] = (

    df_keyword_comparison[
        "Rank (2010–2014)"
    ]

    - df_keyword_comparison[
        "Rank (2020–2025)"
    ]
)

df_keyword_comparison = (
    df_keyword_comparison
    .sort_values(
        "Rank (2010–2025)"
    )
    .reset_index(drop=True)
)

# ==================================================
# 13. Keywords with increasing relative prevalence
# ==================================================

comparison_columns = [

    "Keyword",

    "Rank (2010–2014)",

    "Rank (2015–2019)",

    "Rank (2020–2025)",

    "Prevalence (2010–2014, %)",

    "Prevalence (2015–2019, %)",

    "Prevalence (2020–2025, %)",

    "Prevalence change (percentage points)"
]

df_keyword_increasing = (
    df_keyword_comparison.loc[
        df_keyword_comparison[
            "Prevalence change (percentage points)"
        ].gt(0)
    ]
    .sort_values(
        "Prevalence change (percentage points)",
        ascending=False
    )
    .head(15)
)

print("\n[Increasing relative keyword prevalence]")

display(
    df_keyword_increasing[
        comparison_columns
    ].round(3)
)

# ==================================================
# 14. Keywords with decreasing relative prevalence
# ==================================================

df_keyword_decreasing = (
    df_keyword_comparison.loc[
        df_keyword_comparison[
            "Prevalence change (percentage points)"
        ].lt(0)
    ]
    .sort_values(
        "Prevalence change (percentage points)",
        ascending=True
    )
    .head(15)
)

print("\n[Decreasing relative keyword prevalence]")

display(
    df_keyword_decreasing[
        comparison_columns
    ].round(3)
)

# ==================================================
# 15. Top 20 keyword persistence
# ==================================================

period_top20_sets = {

    period: set(
        keyword_frequency_by_period[period]
        .head(TOP_N_KEYWORDS)["Keyword"]
    )

    for period in [
        "2010–2014",
        "2015–2019",
        "2020–2025"
    ]
}

persistent_keywords = set.intersection(
    *period_top20_sets.values()
)

recent_top20_entries = (
    period_top20_sets["2020–2025"]

    - period_top20_sets["2010–2014"]

    - period_top20_sets["2015–2019"]
)

disappeared_keywords = (
    period_top20_sets["2010–2014"]

    - period_top20_sets["2020–2025"]
)

print("\n[Keyword persistence and rank transitions]")

print(
    f"Persistent top 20 keywords: "
    f"{len(persistent_keywords)}"
)

print(
    ", ".join(sorted(persistent_keywords))
)

print(
    f"\nNew entries in the recent top 20: "
    f"{len(recent_top20_entries)}"
)

print(
    ", ".join(sorted(recent_top20_entries))
)

print(
    f"\nEarly-period keywords absent "
    f"from the recent top 20: "
    f"{len(disappeared_keywords)}"
)

print(
    ", ".join(sorted(disappeared_keywords))
)

# ==================================================
# 16. Validate keyword frequency calculations
# ==================================================

assert (

    df_keyword_period_summary.loc[
        df_keyword_period_summary["Period"]
        .ne("2010–2025"),
        "Documents"
    ].sum()

    == len(df_biblio)
)

assert (

    final_keyword_freq["Frequency"].sum()

    == df_biblio["n_clean_keywords"].sum()
)

for period, (start, end) in KEYWORD_PERIODS.items():

    n_period_documents = (
        df_biblio["Year"]
        .between(start, end)
        .sum()
    )

    assert (
        keyword_frequency_by_period[period]["Frequency"]
        <= n_period_documents
    ).all()

# Verify overall frequency equals the sum
# of frequencies across the three periods

period_frequency_sum = pd.concat([

    keyword_frequency_by_period[period][
        ["Keyword", "Frequency"]
    ]

    for period in [
        "2010–2014",
        "2015–2019",
        "2020–2025"
    ]

]).groupby("Keyword")["Frequency"].sum()

overall_frequency = (
    final_keyword_freq
    .set_index("Keyword")["Frequency"]
)

assert (
    overall_frequency.sort_index()
    .equals(period_frequency_sum.sort_index())
)

# ==================================================
# 17. Update preprocessing audit and QC
# ==================================================

df_keyword_audit = pd.DataFrame([

    {
        "Raw keyword": keyword,
        "Normalized keyword": clean_keyword(keyword),
        "Raw frequency": frequency,
        "Status": (
            "Excluded"
            if clean_keyword(keyword) is None
            else "Normalized"
            if clean_keyword(keyword) != keyword
            else "Unchanged"
        )
    }

    for keyword, frequency in raw_counter.items()

]).sort_values(
    "Raw frequency",
    ascending=False
).reset_index(drop=True)

n_documents = len(df_biblio)
n_raw_documents = df_biblio["n_raw_keywords"].gt(0).sum()
n_clean_documents = df_biblio["n_clean_keywords"].gt(0).sum()

n_raw_unique = len(raw_counter)
n_clean_unique = len(clean_counter)

n_raw_occurrences = sum(raw_counter.values())
n_clean_occurrences = sum(clean_counter.values())

df_keyword_qc = pd.DataFrame({

    "Metric": [
        "Total bibliometric documents",
        "Documents with raw keywords",
        "Documents with cleaned keywords",
        "Documents without cleaned keywords",
        "Raw keyword coverage (%)",
        "Cleaned keyword coverage (%)",
        "Unique raw keywords",
        "Unique cleaned keywords",
        "Raw keyword occurrences",
        "Cleaned keyword occurrences",
        "Mean raw keywords per document",
        "Mean cleaned keywords per document"
    ],

    "Value": [
        n_documents,
        n_raw_documents,
        n_clean_documents,
        n_documents - n_clean_documents,
        n_raw_documents / n_documents * 100,
        n_clean_documents / n_documents * 100,
        n_raw_unique,
        n_clean_unique,
        n_raw_occurrences,
        n_clean_occurrences,
        df_biblio["n_raw_keywords"].mean(),
        df_biblio["n_clean_keywords"].mean()
    ]
})

df_keyword_annual = (
    df_biblio.assign(
        Has_raw_keywords=df_biblio["n_raw_keywords"].gt(0),
        Has_clean_keywords=df_biblio["n_clean_keywords"].gt(0)
    )
    .groupby("Year")
    .agg(
        Documents=("Document_ID", "count"),
        Documents_with_raw_keywords=("Has_raw_keywords", "sum"),
        Documents_with_clean_keywords=("Has_clean_keywords", "sum"),
        Mean_raw_keywords=("n_raw_keywords", "mean"),
        Mean_clean_keywords=("n_clean_keywords", "mean")
    )
    .reset_index()
)

df_keyword_annual["Keyword_coverage (%)"] = (
    df_keyword_annual["Documents_with_clean_keywords"]
    / df_keyword_annual["Documents"] * 100
)

df_keyword_journal = (
    df_biblio.assign(
        Has_clean_keywords=df_biblio["n_clean_keywords"].gt(0)
    )
    .groupby("Journal")
    .agg(
        Documents=("Document_ID", "count"),
        Documents_with_keywords=("Has_clean_keywords", "sum"),
        Mean_keywords=("n_clean_keywords", "mean")
    )
    .reset_index()
    .sort_values("Documents", ascending=False)
)

df_keyword_journal["Keyword_coverage (%)"] = (
    df_keyword_journal["Documents_with_keywords"]
    / df_keyword_journal["Documents"] * 100
)

# ==================================================
# 18. Export Table 2 and numerical results
# ==================================================

keyword_tables = {

    "Table_2_Overall_Top20_Keywords.csv":
        df_table2_overall,

    "Table_2_Period_Specific_Top20_Keywords.csv":
        df_table2_period,

    "Keyword_Period_Summary.csv":
        df_keyword_period_summary,

    "Keyword_Temporal_Comparison.csv":
        df_keyword_comparison,

    "Keyword_Increasing_Prevalence.csv":
        df_keyword_increasing,

    "Keyword_Decreasing_Prevalence.csv":
        df_keyword_decreasing,

    "Keyword_Cleaned_Frequency.csv":
        final_keyword_freq,

    "Keyword_Normalization_Audit.csv":
        df_keyword_audit,

    "Keyword_Preprocessing_QC.csv":
        df_keyword_qc,

    "Keyword_Annual_Coverage.csv":
        df_keyword_annual,

    "Keyword_Journal_Coverage.csv":
        df_keyword_journal
}

for filename, table in keyword_tables.items():

    table.to_csv(
        TABLE_DIR / filename,
        index=False,
        encoding="utf-8-sig"
    )

# Export full keyword frequencies for each period

for period, table in keyword_frequency_by_period.items():

    filename = (
        f"Keyword_Frequency_"
        f"{period.replace('–', '_')}.csv"
    )

    table.to_csv(
        TABLE_DIR / filename,
        index=False,
        encoding="utf-8-sig"
    )

# ==================================================
# 19. Update final normalization dictionary
# ==================================================

df_keyword_dictionary = pd.DataFrame(

    keyword_normalization.items(),

    columns=[
        "Original keyword",
        "Standardized keyword"
    ]

).sort_values([
    "Standardized keyword",
    "Original keyword"
])

df_keyword_dictionary.to_csv(
    TABLE_DIR / "Keyword_Normalization_Dictionary.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame({

    "Excluded keyword": sorted(keyword_exclusion)

}).to_csv(
    TABLE_DIR / "Keyword_Exclusion_List.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# 20. Update document-level keyword dataset
# ==================================================

df_keyword_documents = df_biblio[
    [
        "Document_ID",
        "Year",
        "Journal",
        "raw_keywords",
        "clean_keywords",
        "n_raw_keywords",
        "n_clean_keywords"
    ]
].copy()

if parquet_available:

    df_keyword_documents.to_parquet(
        DATA_DIR / "Veterinary_Keyword_Dataset.parquet",
        index=False
    )

else:

    df_keyword_documents.to_csv(
        DATA_DIR / "Veterinary_Keyword_Dataset.csv",
        index=False,
        encoding="utf-8-sig"
    )

# ==================================================
# 21. Final report
# ==================================================

print("\n" + "=" * 75)
print("TABLE 2 GENERATION COMPLETED")
print("=" * 75)

print(
    f"Total documents       : "
    f"{len(df_biblio):,}"
)

print(
    f"Unique keywords       : "
    f"{len(final_keyword_freq):,}"
)

print(
    f"Total occurrences     : "
    f"{final_keyword_freq['Frequency'].sum():,}"
)

print(
    f"Persistent keywords   : "
    f"{len(persistent_keywords)}"
)

print(
    f"Recent top 20 entries : "
    f"{len(recent_top20_entries)}"
)

print("=" * 75)

gc.collect()

print("\nAll keyword frequency checks passed.")
print("Cell 13 completed successfully.")

# %% [markdown]
# ## 5. Collaboration networks and keyword centrality
# 
# Country and keyword networks, followed by the centrality tables.

# %%
# ==================================================
# Cell 14-A. International collaboration network
#            (Fig. 4a)
# ==================================================

import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import networkx as nx

from collections import Counter
from itertools import combinations
from tqdm.auto import tqdm
from IPython.display import display

# ==================================================
# 1. Analysis configuration
# ==================================================

TOP_N_COUNTRIES = 20
MAX_COUNTRY_EDGES = 80
MIN_COLLABORATION = 1

RANDOM_STATE = 42
LOUVAIN_RESOLUTION = 1.0

# ==================================================
# 2. Figure configuration
# ==================================================

FIGSIZE = (6, 6)

NODE_SIZE_MIN = 300
NODE_SIZE_MAX = 2400

EDGE_WIDTH_MIN = 0.4
EDGE_WIDTH_MAX = 4.0

NODE_ALPHA = 0.90
EDGE_ALPHA = 0.35

LABEL_FONT_SIZE = 11

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 12,
    "axes.labelsize": 14,
    "axes.labelweight": "bold",
    "axes.linewidth": 1.0,
    "figure.dpi": 150,
    "axes.unicode_minus": False
})

community_colors = [
    "#D989A6",
    "#79A9D1",
    "#91BE8B",
    "#E5B879",
    "#A99ACB",
    "#7BBEBB",
    "#D99B78",
    "#B5B5B5",
    "#C4C77B",
    "#D5A8CF"
]

# ==================================================
# 3. Check required variables
# ==================================================

required_doc_columns = [
    "Document_ID",
    "Countries"
]

required_summary_columns = [
    "Country",
    "Full_count",
    "Fractional_count"
]

assert all(
    col in df_country_docs.columns
    for col in required_doc_columns
)

assert all(
    col in df_country_summary.columns
    for col in required_summary_columns
)

assert df_country_docs["Document_ID"].is_unique

# ==================================================
# 4. Select top 20 countries
# ==================================================

df_country_candidates = (
    df_country_summary
    .sort_values(
        ["Full_count", "Country"],
        ascending=[False, True]
    )
    .head(TOP_N_COUNTRIES)
    .copy()
    .reset_index(drop=True)
)

candidate_countries = set(
    df_country_candidates["Country"]
)

country_publication_lookup = dict(zip(
    df_country_candidates["Country"],
    df_country_candidates["Full_count"]
))

country_fractional_lookup = dict(zip(
    df_country_candidates["Country"],
    df_country_candidates["Fractional_count"]
))

print("=" * 75)
print("INTERNATIONAL COLLABORATION NETWORK")
print("=" * 75)

print(
    f"Candidate countries: "
    f"{len(candidate_countries)}"
)

display(
    df_country_candidates[
        [
            "Country",
            "Full_count",
            "Fractional_count"
        ]
    ]
)

# ==================================================
# 5. Count international collaboration pairs
# ==================================================

country_pair_counter = Counter()

n_international_documents = 0
n_candidate_collaboration_documents = 0

for countries in tqdm(
    df_country_docs["Countries"],
    total=len(df_country_docs),
    desc="Counting international collaborations"
):

    if not isinstance(
        countries,
        (list, tuple, set, np.ndarray)
    ):
        continue

    unique_countries = set(countries)

    # International documents
    if len(unique_countries) >= 2:

        n_international_documents += 1

    # Retain candidate countries
    selected_countries = sorted(
        unique_countries & candidate_countries
    )

    if len(selected_countries) >= 2:

        n_candidate_collaboration_documents += 1

        country_pair_counter.update(
            combinations(
                selected_countries,
                2
            )
        )

# ==================================================
# 6. Construct country-pair table
# ==================================================

df_country_pairs = pd.DataFrame(

    [
        {
            "Country_1": country_1,
            "Country_2": country_2,
            "Collaboration": frequency
        }

        for (
            country_1,
            country_2
        ), frequency in country_pair_counter.items()
    ],

    columns=[
        "Country_1",
        "Country_2",
        "Collaboration"
    ]
)

df_country_pairs = (
    df_country_pairs
    .sort_values(
        [
            "Collaboration",
            "Country_1",
            "Country_2"
        ],
        ascending=[False, True, True]
    )
    .reset_index(drop=True)
)

if df_country_pairs.empty:

    raise ValueError(
        "No international collaboration pairs found."
    )

print("\n[International collaboration summary]")

print(
    f"International documents: "
    f"{n_international_documents:,}"
)

print(
    f"Documents involving at least two "
    f"candidate countries: "
    f"{n_candidate_collaboration_documents:,}"
)

print(
    f"Observed country pairs: "
    f"{len(df_country_pairs):,}"
)

print("\n[Top 20 international collaboration pairs]")

display(
    df_country_pairs.head(20)
)

# ==================================================
# 7. Construct complete candidate network
# ==================================================

G_country_full = nx.Graph()

for country in sorted(candidate_countries):

    G_country_full.add_node(

        country,

        frequency=int(
            country_publication_lookup[country]
        ),

        fractional_count=float(
            country_fractional_lookup[country]
        )
    )

eligible_country_pairs = (
    df_country_pairs.loc[
        df_country_pairs["Collaboration"]
        .ge(MIN_COLLABORATION)
    ]
    .copy()
)

for row in eligible_country_pairs.itertuples(
    index=False
):

    G_country_full.add_edge(

        row.Country_1,

        row.Country_2,

        weight=int(row.Collaboration)
    )

if G_country_full.number_of_edges() == 0:

    raise ValueError(
        "No edges remain after thresholding."
    )

# ==================================================
# 8. Connectivity-preserving edge selection
# ==================================================

# First retain the maximum spanning forest.
# This preserves connectivity within each
# connected component of the original network.

G_country_backbone = nx.maximum_spanning_tree(
    G_country_full,
    weight="weight",
    algorithm="kruskal"
)

backbone_edges = {

    tuple(sorted((u, v)))

    for u, v in G_country_backbone.edges()
}

if len(backbone_edges) > MAX_COUNTRY_EDGES:

    raise ValueError(
        "MAX_COUNTRY_EDGES is too small "
        "to preserve network connectivity."
    )

selected_country_edges = set(
    backbone_edges
)

# Add remaining edges in descending order
# of international collaboration frequency.

for row in eligible_country_pairs.itertuples(
    index=False
):

    if len(selected_country_edges) >= MAX_COUNTRY_EDGES:

        break

    pair = tuple(sorted((
        row.Country_1,
        row.Country_2
    )))

    selected_country_edges.add(pair)

# ==================================================
# 9. Construct final international network
# ==================================================

G_country = nx.Graph()

G_country.add_nodes_from(
    G_country_full.nodes(data=True)
)

for country_1, country_2 in sorted(
    selected_country_edges
):

    G_country.add_edge(

        country_1,

        country_2,

        weight=int(
            G_country_full[
                country_1
            ][
                country_2
            ]["weight"]
        )
    )

removed_country_isolates = list(
    nx.isolates(G_country)
)

G_country.remove_nodes_from(
    removed_country_isolates
)

if G_country.number_of_edges() == 0:

    raise ValueError(
        "Final country network contains no edges."
    )

print("\n[Network construction]")

print(
    f"Original candidate edges : "
    f"{G_country_full.number_of_edges()}"
)

print(
    f"Backbone edges           : "
    f"{len(backbone_edges)}"
)

print(
    f"Final nodes              : "
    f"{G_country.number_of_nodes()}"
)

print(
    f"Final edges              : "
    f"{G_country.number_of_edges()}"
)

print(
    f"Removed isolated nodes   : "
    f"{len(removed_country_isolates)}"
)

# ==================================================
# 10. Louvain community detection
# ==================================================

country_communities = (
    nx.community.louvain_communities(

        G_country,

        weight="weight",

        resolution=LOUVAIN_RESOLUTION,

        seed=RANDOM_STATE
    )
)

country_communities = sorted(

    country_communities,

    key=lambda community: (
        -len(community),
        sorted(community)[0]
    )
)

country_community_mapping = {}

for community_id, members in enumerate(
    country_communities,
    start=1
):

    for country in members:

        country_community_mapping[country] = (
            community_id
        )

nx.set_node_attributes(
    G_country,
    country_community_mapping,
    "community"
)

country_modularity = nx.community.modularity(

    G_country,

    country_communities,

    weight="weight",

    resolution=LOUVAIN_RESOLUTION
)

# ==================================================
# 11. Network statistics
# ==================================================

n_country_nodes = G_country.number_of_nodes()

n_country_edges = G_country.number_of_edges()

n_country_components = (
    nx.number_connected_components(G_country)
)

country_network_density = nx.density(
    G_country
)

country_average_degree = (
    2 * n_country_edges / n_country_nodes
)

df_country_network_summary = pd.DataFrame({

    "Metric": [

        "Candidate countries",

        "Final countries",

        "Original eligible edges",

        "Backbone edges",

        "Final edges",

        "Removed isolated countries",

        "Connected components",

        "Network density",

        "Average degree",

        "Detected communities",

        "Weighted modularity"
    ],

    "Value": [

        TOP_N_COUNTRIES,

        n_country_nodes,

        G_country_full.number_of_edges(),

        len(backbone_edges),

        n_country_edges,

        len(removed_country_isolates),

        n_country_components,

        country_network_density,

        country_average_degree,

        len(country_communities),

        country_modularity
    ]
})

print("\n[International network statistics]")

display(
    df_country_network_summary.round(4)
)

# ==================================================
# 12. Community-level statistics
# ==================================================

country_community_records = []

for community_id, members in enumerate(
    country_communities,
    start=1
):

    sorted_members = sorted(

        members,

        key=lambda country: (
            -country_publication_lookup[country],
            country
        )
    )

    country_community_records.append({

        "Community": community_id,

        "Countries": len(sorted_members),

        "Sum of publication counts": sum(

            country_publication_lookup[country]

            for country in sorted_members
        ),

        "Representative countries": ", ".join(
            sorted_members[:5]
        ),

        "All countries": ", ".join(
            sorted_members
        )
    })

df_country_communities = pd.DataFrame(
    country_community_records
)

print("\n[Detected country communities]")

display(
    df_country_communities
)

# ==================================================
# 13. Country label formatting
# ==================================================

country_label_mapping = {

    "United States": "USA",

    "United Kingdom": "UK",

    "United Arab Emirates": "UAE",

    "South Korea": "South Korea",

    "Korea, Republic of": "South Korea",

    "Republic of Korea": "South Korea",

    "Russian Federation": "Russia",

    "Iran, Islamic Republic of": "Iran",

    "Iran (Islamic Republic of)": "Iran",

    "Türkiye": "Türkiye",

    "Czech Republic": "Czechia",

    "China, People's Republic of": "China",

    "People's Republic of China": "China"
}

country_labels = {

    country: country_label_mapping.get(
        country,
        country
    )

    for country in G_country.nodes()
}

# ==================================================
# 14. Component-aware network layout
# ==================================================

# Kamada-Kawai layout uses graph distances.
# Strong collaborations are assigned shorter
# distances using inverse square-root weights.

G_country_layout = G_country.copy()

for u, v, data in G_country_layout.edges(
    data=True
):

    data["distance"] = (
        1.0 / np.sqrt(data["weight"])
    )

country_components = sorted(

    nx.connected_components(G_country_layout),

    key=lambda component: (
        -len(component),
        sorted(component)[0]
    )
)

pos_country = {}

if len(country_components) == 1:

    pos_country = nx.kamada_kawai_layout(

        G_country_layout,

        weight="distance",

        scale=1.0
    )

else:

    # Pack disconnected components into
    # separate grid positions.

    n_components = len(country_components)

    n_cols = int(
        np.ceil(np.sqrt(n_components))
    )

    for i, component in enumerate(
        country_components
    ):

        subgraph = G_country_layout.subgraph(
            component
        ).copy()

        sub_pos = nx.kamada_kawai_layout(

            subgraph,

            weight="distance",

            scale=1.0
        )

        component_scale = max(

            0.35,

            np.sqrt(
                len(component)
                / n_country_nodes
            )
        )

        row = i // n_cols
        col = i % n_cols

        center = np.array([
            col * 2.5,
            -row * 2.5
        ])

        for country, coordinates in sub_pos.items():

            pos_country[country] = (

                np.asarray(coordinates)

                * component_scale

                + center
            )

    pos_country = nx.rescale_layout_dict(
        pos_country,
        scale=1.0
    )

# ==================================================
# 15. Node spacing adjustment
# ==================================================

# Apply a deterministic repulsion step to reduce
# overlap between nearby nodes.

MIN_NODE_DISTANCE = 0.23

SPACING_ITERATIONS = 300

def improve_node_spacing(
    positions,
    min_distance=0.23,
    iterations=300
):

    nodes = list(positions.keys())

    coordinates = np.array([

        positions[node]

        for node in nodes

    ], dtype=float)

    for _ in range(iterations):

        displacement = np.zeros_like(
            coordinates
        )

        maximum_overlap = 0.0

        for i in range(len(nodes)):

            for j in range(i + 1, len(nodes)):

                delta = (
                    coordinates[i]
                    - coordinates[j]
                )

                distance = np.linalg.norm(
                    delta
                )

                if distance < 1e-12:

                    angle = (
                        (i + 1)
                        * (j + 1)
                        * 2.399963
                    )

                    direction = np.array([
                        np.cos(angle),
                        np.sin(angle)
                    ])

                else:

                    direction = (
                        delta / distance
                    )

                if distance < min_distance:

                    overlap = (
                        min_distance - distance
                    )

                    adjustment = (
                        direction
                        * overlap
                        * 0.25
                    )

                    displacement[i] += adjustment

                    displacement[j] -= adjustment

                    maximum_overlap = max(
                        maximum_overlap,
                        overlap
                    )

        coordinates += displacement

        if maximum_overlap < 1e-4:

            break

    coordinates -= coordinates.mean(
        axis=0
    )

    return {

        node: coordinates[i]

        for i, node in enumerate(nodes)
    }


pos_country = improve_node_spacing(

    pos_country,

    min_distance=MIN_NODE_DISTANCE,

    iterations=SPACING_ITERATIONS
)

# ==================================================
# 16. Scale node sizes and edge widths
# ==================================================

def scale_network_values(
    values,
    output_min,
    output_max
):

    values = np.asarray(
        values,
        dtype=float
    )

    if np.isclose(
        values.max(),
        values.min()
    ):

        return np.full(

            len(values),

            (output_min + output_max) / 2
        )

    return (

        output_min

        + (
            values - values.min()
        )
        / (
            values.max() - values.min()
        )
        * (
            output_max - output_min
        )
    )


country_node_order = list(
    G_country.nodes()
)

country_edge_order = list(
    G_country.edges()
)

country_node_frequencies = np.array([

    G_country.nodes[country]["frequency"]

    for country in country_node_order
])

country_edge_weights = np.array([

    G_country[u][v]["weight"]

    for u, v in country_edge_order
])

country_node_sizes = scale_network_values(

    country_node_frequencies,

    NODE_SIZE_MIN,

    NODE_SIZE_MAX
)

country_edge_widths = scale_network_values(

    country_edge_weights,

    EDGE_WIDTH_MIN,

    EDGE_WIDTH_MAX
)

country_node_colors = [

    community_colors[

        (
            country_community_mapping[country] - 1
        ) % len(community_colors)
    ]

    for country in country_node_order
]

# ==================================================
# 17. Fig. 4a — International collaboration network
# ==================================================

fig, ax = plt.subplots(
    figsize=FIGSIZE
)

# Draw collaboration edges
nx.draw_networkx_edges(

    G_country,

    pos=pos_country,

    edgelist=country_edge_order,

    width=country_edge_widths,

    edge_color="#808080",

    alpha=EDGE_ALPHA,

    ax=ax
)

# Draw country nodes
nx.draw_networkx_nodes(

    G_country,

    pos=pos_country,

    nodelist=country_node_order,

    node_size=country_node_sizes,

    node_color=country_node_colors,

    edgecolors="white",

    linewidths=1.0,

    alpha=NODE_ALPHA,

    ax=ax
)

# Draw country labels
country_label_artists = (
    nx.draw_networkx_labels(

        G_country,

        pos=pos_country,

        labels=country_labels,

        font_size=LABEL_FONT_SIZE,

        font_family="Arial",

        font_weight="normal",

        font_color="black",

        ax=ax
    )
)

# White text outline
for text_artist in country_label_artists.values():

    text_artist.set_path_effects([

        path_effects.withStroke(

            linewidth=2.5,

            foreground="white"
        )
    ])

# ==================================================
# 18. Figure styling
# ==================================================

ax.set_aspect(
    "equal",
    adjustable="box"
)

ax.margins(0.20)

ax.set_axis_off()

fig.subplots_adjust(

    left=0.03,

    right=0.97,

    bottom=0.03,

    top=0.97
)

# No title
# No panel label
# No box frame
# No figure saving

plt.show()

# ==================================================
# 19. Export country network nodes
# ==================================================

df_country_network_nodes = pd.DataFrame([

    {

        "Country": country,

        "Label": country_labels[country],

        "Publication_count":
            G_country.nodes[country]["frequency"],

        "Fractional_count":
            G_country.nodes[country]["fractional_count"],

        "Community":
            country_community_mapping[country],

        "Degree":
            G_country.degree(country),

        "Weighted_degree":
            G_country.degree(
                country,
                weight="weight"
            ),

        "X":
            float(pos_country[country][0]),

        "Y":
            float(pos_country[country][1])
    }

    for country in country_node_order
])

df_country_network_nodes = (
    df_country_network_nodes
    .sort_values(
        "Publication_count",
        ascending=False
    )
    .reset_index(drop=True)
)

# ==================================================
# 20. Export country network edges
# ==================================================

df_country_network_edges = pd.DataFrame([

    {

        "Country_1": u,

        "Country_2": v,

        "Collaboration":
            G_country[u][v]["weight"],

        "Community_1":
            country_community_mapping[u],

        "Community_2":
            country_community_mapping[v],

        "Backbone_edge":
            tuple(sorted((u, v))) in backbone_edges,

        "Connection_type": (

            "Within-community"

            if country_community_mapping[u]
            == country_community_mapping[v]

            else "Between-community"
        )
    }

    for u, v in country_edge_order
])

df_country_network_edges = (
    df_country_network_edges
    .sort_values(
        "Collaboration",
        ascending=False
    )
    .reset_index(drop=True)
)

print("\n[Top 20 retained international connections]")

display(
    df_country_network_edges.head(20)
)

# ==================================================
# 21. Final validation
# ==================================================

assert (
    G_country.number_of_nodes()
    <= TOP_N_COUNTRIES
)

assert (
    G_country.number_of_edges()
    <= MAX_COUNTRY_EDGES
)

assert (
    nx.number_of_selfloops(G_country)
    == 0
)

assert (
    len(list(nx.isolates(G_country)))
    == 0
)

assert (
    set(country_community_mapping.keys())
    == set(G_country.nodes())
)

assert (
    len(df_country_network_edges)
    == G_country.number_of_edges()
)

# Verify that connectivity is preserved
# for every non-isolated original component.

original_components = {

    frozenset(component)

    for component in nx.connected_components(
        G_country_full
    )

    if len(component) > 1
}

final_components = {

    frozenset(component)

    for component in nx.connected_components(
        G_country
    )
}

assert original_components == final_components

# Collaboration frequency cannot exceed
# either country's publication count.

for row in df_country_network_edges.itertuples(
    index=False
):

    assert row.Collaboration <= min(

        country_publication_lookup[row.Country_1],

        country_publication_lookup[row.Country_2]
    )

# ==================================================
# 22. Save numerical results only
# ==================================================

country_network_tables = {

    "Country_Collaboration_All_Pairs.csv":
        df_country_pairs,

    "Country_Network_Summary.csv":
        df_country_network_summary,

    "Country_Network_Nodes.csv":
        df_country_network_nodes,

    "Country_Network_Edges.csv":
        df_country_network_edges,

    "Country_Network_Communities.csv":
        df_country_communities
}

for filename, table in country_network_tables.items():

    table.to_csv(

        TABLE_DIR / filename,

        index=False,

        encoding="utf-8-sig"
    )

# Save graph structure, not figure
nx.write_graphml(

    G_country,

    MODEL_DIR / "International_Collaboration_Network.graphml"
)

# ==================================================
# 23. Final report
# ==================================================

print("\n" + "=" * 75)
print("INTERNATIONAL COLLABORATION NETWORK COMPLETED")
print("=" * 75)

print(
    f"Final countries       : "
    f"{n_country_nodes}"
)

print(
    f"Final edges           : "
    f"{n_country_edges}"
)

print(
    f"Connected components  : "
    f"{n_country_components}"
)

print(
    f"Network density       : "
    f"{country_network_density:.4f}"
)

print(
    f"Average degree        : "
    f"{country_average_degree:.4f}"
)

print(
    f"Detected communities  : "
    f"{len(country_communities)}"
)

print(
    f"Weighted modularity   : "
    f"{country_modularity:.4f}"
)

print("=" * 75)

gc.collect()

print("\nAll network validation checks passed.")
print("Numerical results exported successfully.")
print("Figure displayed without saving.")
print("Cell 14-A completed successfully.")

# %%
# ==================================================
# Cell 14-B. Keyword co-occurrence network
#            (Fig. 4b)
# ==================================================

import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import networkx as nx

from collections import Counter
from itertools import combinations
from tqdm.auto import tqdm
from IPython.display import display

# ==================================================
# 1. Analysis configuration
# ==================================================

TOP_N_NODES = 40
MAX_EDGES = 120
MIN_COOCCURRENCE = 80

RANDOM_STATE = 42
LOUVAIN_RESOLUTION = 1.0

# ==================================================
# 2. Figure configuration
# ==================================================

FIGSIZE = (6, 6)

NODE_SIZE_MIN = 250
NODE_SIZE_MAX = 1800

EDGE_WIDTH_MIN = 0.4
EDGE_WIDTH_MAX = 4.0

NODE_ALPHA = 0.90
EDGE_ALPHA = 0.35

LABEL_FONT_SIZE = 10

MIN_NODE_DISTANCE = 0.28
SPACING_ITERATIONS = 500

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 12,
    "axes.labelsize": 14,
    "axes.labelweight": "bold",
    "axes.linewidth": 1.0,
    "figure.dpi": 150,
    "axes.unicode_minus": False
})

# Same color palette as Fig. 4a
community_colors = [
    "#D989A6",
    "#79A9D1",
    "#91BE8B",
    "#E5B879",
    "#A99ACB",
    "#7BBEBB",
    "#D99B78",
    "#B5B5B5",
    "#C4C77B",
    "#D5A8CF"
]

# ==================================================
# 3. Check required variables
# ==================================================

assert "clean_keywords" in df_biblio.columns

assert df_biblio["Document_ID"].is_unique

assert len(final_keyword_freq) >= TOP_N_NODES

# ==================================================
# 4. Select top 40 keywords
# ==================================================

df_candidate_keywords = (
    final_keyword_freq
    .sort_values(
        ["Frequency", "Keyword"],
        ascending=[False, True]
    )
    .head(TOP_N_NODES)
    .copy()
    .reset_index(drop=True)
)

candidate_keywords = set(
    df_candidate_keywords["Keyword"]
)

keyword_frequency_lookup = dict(zip(
    df_candidate_keywords["Keyword"],
    df_candidate_keywords["Frequency"]
))

print("=" * 75)
print("KEYWORD CO-OCCURRENCE NETWORK")
print("=" * 75)

print(
    f"Bibliometric documents : "
    f"{len(df_biblio):,}"
)

print(
    f"Candidate keywords     : "
    f"{len(candidate_keywords)}"
)

display(df_candidate_keywords)

# ==================================================
# 5. Count keyword co-occurrence pairs
# ==================================================

cooccurrence_counter = Counter()

n_network_documents = 0

for keywords in tqdm(

    df_biblio["clean_keywords"],

    total=len(df_biblio),

    desc="Counting keyword co-occurrences"
):

    selected_keywords = sorted(

        set(keywords)
        & candidate_keywords
    )

    if len(selected_keywords) >= 2:

        n_network_documents += 1

        cooccurrence_counter.update(

            combinations(
                selected_keywords,
                2
            )
        )

# ==================================================
# 6. Construct keyword-pair table
# ==================================================

df_cooccurrence = pd.DataFrame(

    [
        {
            "Keyword_1": keyword_1,

            "Keyword_2": keyword_2,

            "Cooccurrence": frequency
        }

        for (
            keyword_1,
            keyword_2
        ), frequency in cooccurrence_counter.items()
    ],

    columns=[
        "Keyword_1",
        "Keyword_2",
        "Cooccurrence"
    ]
)

df_cooccurrence = (
    df_cooccurrence
    .sort_values(
        [
            "Cooccurrence",
            "Keyword_1",
            "Keyword_2"
        ],
        ascending=[False, True, True]
    )
    .reset_index(drop=True)
)

if df_cooccurrence.empty:

    raise ValueError(
        "No keyword co-occurrence pairs found."
    )

print("\n[Co-occurrence summary]")

print(
    f"Documents containing at least "
    f"two candidate keywords: "
    f"{n_network_documents:,}"
)

print(
    f"Observed keyword pairs: "
    f"{len(df_cooccurrence):,}"
)

print("\n[Top 20 keyword pairs]")

display(
    df_cooccurrence.head(20)
)

# ==================================================
# 7. Construct complete candidate network
# ==================================================

G_keyword_full = nx.Graph()

for keyword in sorted(candidate_keywords):

    G_keyword_full.add_node(

        keyword,

        frequency=int(
            keyword_frequency_lookup[keyword]
        )
    )

eligible_keyword_pairs = (
    df_cooccurrence.loc[
        df_cooccurrence["Cooccurrence"]
        .ge(MIN_COOCCURRENCE)
    ]
    .copy()
)

for row in eligible_keyword_pairs.itertuples(
    index=False
):

    G_keyword_full.add_edge(

        row.Keyword_1,

        row.Keyword_2,

        weight=int(row.Cooccurrence)
    )

if G_keyword_full.number_of_edges() == 0:

    raise ValueError(
        "No edges remain after thresholding."
    )

# ==================================================
# 8. Connectivity-preserving edge selection
# ==================================================

# Retain the maximum spanning forest first.
# This preserves connectivity within each
# connected component of the eligible network.

G_keyword_backbone = nx.maximum_spanning_tree(

    G_keyword_full,

    weight="weight",

    algorithm="kruskal"
)

keyword_backbone_edges = {

    tuple(sorted((u, v)))

    for u, v in G_keyword_backbone.edges()
}

if len(keyword_backbone_edges) > MAX_EDGES:

    raise ValueError(
        "MAX_EDGES is too small "
        "to preserve network connectivity."
    )

selected_keyword_edges = set(
    keyword_backbone_edges
)

# Add remaining edges in descending order
# of keyword co-occurrence frequency.

for row in eligible_keyword_pairs.itertuples(
    index=False
):

    if len(selected_keyword_edges) >= MAX_EDGES:

        break

    pair = tuple(sorted((

        row.Keyword_1,

        row.Keyword_2
    )))

    selected_keyword_edges.add(pair)

# ==================================================
# 9. Construct final keyword network
# ==================================================

G_keyword = nx.Graph()

G_keyword.add_nodes_from(
    G_keyword_full.nodes(data=True)
)

for keyword_1, keyword_2 in sorted(
    selected_keyword_edges
):

    G_keyword.add_edge(

        keyword_1,

        keyword_2,

        weight=int(
            G_keyword_full[
                keyword_1
            ][
                keyword_2
            ]["weight"]
        )
    )

removed_isolates = list(
    nx.isolates(G_keyword)
)

G_keyword.remove_nodes_from(
    removed_isolates
)

if G_keyword.number_of_edges() == 0:

    raise ValueError(
        "Final keyword network contains no edges."
    )

print("\n[Network construction]")

print(
    f"Original eligible edges : "
    f"{G_keyword_full.number_of_edges()}"
)

print(
    f"Backbone edges          : "
    f"{len(keyword_backbone_edges)}"
)

print(
    f"Final nodes             : "
    f"{G_keyword.number_of_nodes()}"
)

print(
    f"Final edges             : "
    f"{G_keyword.number_of_edges()}"
)

print(
    f"Removed isolated nodes  : "
    f"{len(removed_isolates)}"
)

# ==================================================
# 10. Louvain community detection
# ==================================================

keyword_communities = (
    nx.community.louvain_communities(

        G_keyword,

        weight="weight",

        resolution=LOUVAIN_RESOLUTION,

        seed=RANDOM_STATE
    )
)

keyword_communities = sorted(

    keyword_communities,

    key=lambda community: (
        -len(community),
        sorted(community)[0]
    )
)

community_mapping = {}

for community_id, members in enumerate(
    keyword_communities,
    start=1
):

    for keyword in members:

        community_mapping[keyword] = (
            community_id
        )

nx.set_node_attributes(

    G_keyword,

    community_mapping,

    "community"
)

network_modularity = nx.community.modularity(

    G_keyword,

    keyword_communities,

    weight="weight",

    resolution=LOUVAIN_RESOLUTION
)

# ==================================================
# 11. Network statistics
# ==================================================

n_nodes = G_keyword.number_of_nodes()

n_edges = G_keyword.number_of_edges()

n_components = nx.number_connected_components(
    G_keyword
)

network_density = nx.density(
    G_keyword
)

average_degree = (
    2 * n_edges / n_nodes
)

df_network_summary = pd.DataFrame({

    "Metric": [

        "Candidate keywords",

        "Minimum co-occurrence threshold",

        "Maximum edges",

        "Original eligible edges",

        "Backbone edges",

        "Final nodes",

        "Final edges",

        "Removed isolated keywords",

        "Connected components",

        "Network density",

        "Average degree",

        "Detected communities",

        "Weighted modularity"
    ],

    "Value": [

        TOP_N_NODES,

        MIN_COOCCURRENCE,

        MAX_EDGES,

        G_keyword_full.number_of_edges(),

        len(keyword_backbone_edges),

        n_nodes,

        n_edges,

        len(removed_isolates),

        n_components,

        network_density,

        average_degree,

        len(keyword_communities),

        network_modularity
    ]
})

print("\n[Keyword network statistics]")

display(
    df_network_summary.round(4)
)

print("\n[Removed isolated keywords]")

print(
    ", ".join(removed_isolates)
    if removed_isolates
    else "None"
)

# ==================================================
# 12. Community-level statistics
# ==================================================

community_records = []

for community_id, members in enumerate(
    keyword_communities,
    start=1
):

    sorted_members = sorted(

        members,

        key=lambda keyword: (

            -keyword_frequency_lookup[keyword],

            keyword
        )
    )

    community_records.append({

        "Community":
            community_id,

        "Number of keywords":
            len(sorted_members),

        "Sum of keyword frequencies":
            sum(
                keyword_frequency_lookup[keyword]
                for keyword in sorted_members
            ),

        "Representative keywords":
            ", ".join(sorted_members[:5]),

        "All keywords":
            ", ".join(sorted_members)
    })

df_keyword_communities = pd.DataFrame(
    community_records
)

print("\n[Detected keyword communities]")

display(
    df_keyword_communities
)

# ==================================================
# 13. Keyword label formatting
# ==================================================

import textwrap

def format_network_keyword(keyword):

    if keyword in [
        "mRNA",
        "microRNA",
        "PCR",
        "RT-PCR",
        "ELISA"
    ]:

        label = keyword

    else:

        label = (
            keyword[0].upper()
            + keyword[1:]
        )

    # Wrap long labels into multiple lines
    label = textwrap.fill(

        label,

        width=19,

        break_long_words=False,

        break_on_hyphens=False
    )

    return label


network_labels = {

    keyword: format_network_keyword(keyword)

    for keyword in G_keyword.nodes()
}

# ==================================================
# 14. Component-aware Kamada-Kawai layout
# ==================================================

G_keyword_layout = G_keyword.copy()

# Stronger relationships correspond
# to shorter graph distances.

for u, v, data in G_keyword_layout.edges(
    data=True
):

    data["distance"] = (
        1.0 / np.sqrt(data["weight"])
    )

keyword_components = sorted(

    nx.connected_components(G_keyword_layout),

    key=lambda component: (
        -len(component),
        sorted(component)[0]
    )
)

pos_keyword = {}

if len(keyword_components) == 1:

    pos_keyword = nx.kamada_kawai_layout(

        G_keyword_layout,

        weight="distance",

        scale=1.0
    )

else:

    # Separate layout for each component
    # to prevent compression of the main network.

    n_layout_components = len(
        keyword_components
    )

    n_cols = int(
        np.ceil(
            np.sqrt(n_layout_components)
        )
    )

    for i, component in enumerate(
        keyword_components
    ):

        subgraph = (
            G_keyword_layout
            .subgraph(component)
            .copy()
        )

        sub_pos = nx.kamada_kawai_layout(

            subgraph,

            weight="distance",

            scale=1.0
        )

        component_scale = max(

            0.35,

            np.sqrt(
                len(component) / n_nodes
            )
        )

        row = i // n_cols

        col = i % n_cols

        center = np.array([

            col * 2.5,

            -row * 2.5
        ])

        for keyword, coordinates in sub_pos.items():

            pos_keyword[keyword] = (

                np.asarray(coordinates)

                * component_scale

                + center
            )

    pos_keyword = nx.rescale_layout_dict(

        pos_keyword,

        scale=1.0
    )

# ==================================================
# 15. Node spacing adjustment
# ==================================================

def improve_keyword_spacing(

    positions,

    min_distance=0.28,

    iterations=500
):

    nodes = list(positions.keys())

    coordinates = np.array([

        positions[node]

        for node in nodes

    ], dtype=float)

    for _ in range(iterations):

        displacement = np.zeros_like(
            coordinates
        )

        maximum_overlap = 0.0

        for i in range(len(nodes)):

            for j in range(i + 1, len(nodes)):

                delta = (

                    coordinates[i]

                    - coordinates[j]
                )

                distance = np.linalg.norm(
                    delta
                )

                if distance < 1e-12:

                    angle = (

                        (i + 1)

                        * (j + 1)

                        * 2.399963
                    )

                    direction = np.array([

                        np.cos(angle),

                        np.sin(angle)
                    ])

                else:

                    direction = (
                        delta / distance
                    )

                if distance < min_distance:

                    overlap = (
                        min_distance - distance
                    )

                    adjustment = (

                        direction

                        * overlap

                        * 0.25
                    )

                    displacement[i] += adjustment

                    displacement[j] -= adjustment

                    maximum_overlap = max(

                        maximum_overlap,

                        overlap
                    )

        coordinates += displacement

        if maximum_overlap < 1e-4:

            break

    coordinates -= coordinates.mean(
        axis=0
    )

    return {

        node: coordinates[i]

        for i, node in enumerate(nodes)
    }


pos_keyword = improve_keyword_spacing(

    pos_keyword,

    min_distance=MIN_NODE_DISTANCE,

    iterations=SPACING_ITERATIONS
)

# ==================================================
# 16. Scale node sizes and edge widths
# ==================================================

def scale_keyword_values(

    values,

    output_min,

    output_max
):

    values = np.asarray(
        values,
        dtype=float
    )

    if np.isclose(
        values.max(),
        values.min()
    ):

        return np.full(

            len(values),

            (output_min + output_max) / 2
        )

    return (

        output_min

        + (
            values - values.min()
        )

        / (
            values.max() - values.min()
        )

        * (
            output_max - output_min
        )
    )


node_order = list(
    G_keyword.nodes()
)

edge_order = list(
    G_keyword.edges()
)

node_frequencies = np.array([

    G_keyword.nodes[keyword]["frequency"]

    for keyword in node_order
])

edge_weights = np.array([

    G_keyword[u][v]["weight"]

    for u, v in edge_order
])

node_sizes = scale_keyword_values(

    node_frequencies,

    NODE_SIZE_MIN,

    NODE_SIZE_MAX
)

edge_widths = scale_keyword_values(

    edge_weights,

    EDGE_WIDTH_MIN,

    EDGE_WIDTH_MAX
)

node_colors = [

    community_colors[

        (
            community_mapping[keyword] - 1
        ) % len(community_colors)
    ]

    for keyword in node_order
]

# ==================================================
# 17. Fig. 4b — Keyword co-occurrence network
# ==================================================

fig, ax = plt.subplots(
    figsize=FIGSIZE
)

# Draw edges
nx.draw_networkx_edges(

    G_keyword,

    pos=pos_keyword,

    edgelist=edge_order,

    width=edge_widths,

    edge_color="#808080",

    alpha=EDGE_ALPHA,

    ax=ax
)

# Draw nodes
nx.draw_networkx_nodes(

    G_keyword,

    pos=pos_keyword,

    nodelist=node_order,

    node_size=node_sizes,

    node_color=node_colors,

    edgecolors="white",

    linewidths=1.0,

    alpha=NODE_ALPHA,

    ax=ax
)

# Draw labels
label_artists = nx.draw_networkx_labels(

    G_keyword,

    pos=pos_keyword,

    labels=network_labels,

    font_size=LABEL_FONT_SIZE,

    font_family="Arial",

    font_weight="normal",

    font_color="black",

    ax=ax
)

# White outline for readability
for text_artist in label_artists.values():

    text_artist.set_path_effects([

        path_effects.withStroke(

            linewidth=2.0,

            foreground="white"
        )
    ])

# ==================================================
# 18. Figure styling
# ==================================================

ax.set_aspect(
    "equal",
    adjustable="box"
)

ax.margins(0.20)

ax.set_axis_off()

fig.subplots_adjust(

    left=0.03,

    right=0.97,

    bottom=0.03,

    top=0.97
)

# ==================================================
# 19. Automatic label overlap adjustment
# ==================================================

# Optional dependency:
# %pip install adjustText

try:

    from adjustText import adjust_text

    fig.canvas.draw()

    text_list = [

        label_artists[keyword]

        for keyword in node_order
    ]

    target_x = [

        pos_keyword[keyword][0]

        for keyword in node_order
    ]

    target_y = [

        pos_keyword[keyword][1]

        for keyword in node_order
    ]

    # Preserve the global random state
    previous_random_state = np.random.get_state()

    np.random.seed(RANDOM_STATE)

    try:

        adjust_text(

            text_list,

            target_x=target_x,

            target_y=target_y,

            ax=ax,

            expand=(1.10, 1.20),

            force_text=(0.25, 0.35),

            force_static=(0.05, 0.10),

            force_pull=(0.02, 0.02),

            ensure_inside_axes=True,

            iter_lim=500,

            min_arrow_len=8,

            arrowprops=dict(

                arrowstyle="-",

                color="#999999",

                lw=0.5,

                alpha=0.6
            )
        )

    finally:

        np.random.set_state(
            previous_random_state
        )

    print(
        "\nAutomatic label adjustment completed."
    )

except ImportError:

    print(
        "\nadjustText is not installed."
    )

    print(
        "Install using: %pip install adjustText"
    )

# No title
# No panel label
# No box frame
# No figure saving

plt.show()

# ==================================================
# 20. Node-level information
# ==================================================

df_network_nodes = pd.DataFrame([

    {

        "Keyword": keyword,

        "Frequency":
            G_keyword.nodes[keyword]["frequency"],

        "Community":
            community_mapping[keyword],

        "Degree":
            G_keyword.degree(keyword),

        "Weighted degree":
            G_keyword.degree(
                keyword,
                weight="weight"
            ),

        "X":
            float(pos_keyword[keyword][0]),

        "Y":
            float(pos_keyword[keyword][1]),

        "Label_X":
            float(
                label_artists[keyword]
                .get_position()[0]
            ),

        "Label_Y":
            float(
                label_artists[keyword]
                .get_position()[1]
            )
    }

    for keyword in node_order
])

df_network_nodes = (
    df_network_nodes
    .sort_values(

        ["Community", "Frequency", "Keyword"],

        ascending=[True, False, True]
    )
    .reset_index(drop=True)
)

print("\n[Keyword network nodes]")

display(df_network_nodes)

# ==================================================
# 21. Edge-level information
# ==================================================

df_network_edges = pd.DataFrame([

    {

        "Keyword_1": u,

        "Keyword_2": v,

        "Cooccurrence":
            G_keyword[u][v]["weight"],

        "Community_1":
            community_mapping[u],

        "Community_2":
            community_mapping[v],

        "Backbone_edge":
            tuple(sorted((u, v)))
            in keyword_backbone_edges,

        "Connection_type": (

            "Within-community"

            if community_mapping[u]
            == community_mapping[v]

            else "Between-community"
        )
    }

    for u, v in edge_order
])

df_network_edges = (
    df_network_edges
    .sort_values(

        ["Cooccurrence", "Keyword_1", "Keyword_2"],

        ascending=[False, True, True]
    )
    .reset_index(drop=True)
)

print("\n[Top 20 retained keyword connections]")

display(
    df_network_edges.head(20)
)

# ==================================================
# 22. Within- and between-community connections
# ==================================================

df_community_connections = (
    df_network_edges
    .groupby("Connection_type")
    .agg(

        Edges=(
            "Cooccurrence",
            "count"
        ),

        Total_cooccurrence=(
            "Cooccurrence",
            "sum"
        ),

        Mean_cooccurrence=(
            "Cooccurrence",
            "mean"
        )
    )
    .reset_index()
)

print("\n[Community connections]")

display(
    df_community_connections.round(3)
)

# ==================================================
# 23. Final validation
# ==================================================

assert n_nodes <= TOP_N_NODES

assert n_edges <= MAX_EDGES

assert len(df_network_nodes) == n_nodes

assert len(df_network_edges) == n_edges

assert nx.number_of_selfloops(
    G_keyword
) == 0

assert len(
    list(nx.isolates(G_keyword))
) == 0

assert set(
    community_mapping.keys()
) == set(
    G_keyword.nodes()
)

assert (
    df_network_edges["Cooccurrence"]
    .ge(MIN_COOCCURRENCE)
).all()

# Verify connectivity preservation

original_keyword_components = {

    frozenset(component)

    for component in nx.connected_components(
        G_keyword_full
    )

    if len(component) > 1
}

final_keyword_components = {

    frozenset(component)

    for component in nx.connected_components(
        G_keyword
    )
}

assert (
    original_keyword_components
    == final_keyword_components
)

# Co-occurrence cannot exceed
# either keyword's frequency.

for row in df_network_edges.itertuples(
    index=False
):

    assert row.Cooccurrence <= min(

        keyword_frequency_lookup[
            row.Keyword_1
        ],

        keyword_frequency_lookup[
            row.Keyword_2
        ]
    )

# ==================================================
# 24. Export numerical results only
# ==================================================

df_network_layout = df_network_nodes[

    [
        "Keyword",
        "Frequency",
        "Community",
        "X",
        "Y",
        "Label_X",
        "Label_Y"
    ]

].copy()

network_output_tables = {

    "Keyword_Cooccurrence_All_Pairs.csv":
        df_cooccurrence,

    "Keyword_Network_Summary.csv":
        df_network_summary,

    "Keyword_Network_Nodes.csv":
        df_network_nodes,

    "Keyword_Network_Edges.csv":
        df_network_edges,

    "Keyword_Network_Communities.csv":
        df_keyword_communities,

    "Keyword_Network_Layout.csv":
        df_network_layout,

    "Keyword_Community_Connections.csv":
        df_community_connections
}

for filename, table in network_output_tables.items():

    table.to_csv(

        TABLE_DIR / filename,

        index=False,

        encoding="utf-8-sig"
    )

# Save graph structure for Cell 15
nx.write_graphml(

    G_keyword,

    MODEL_DIR / "Keyword_Cooccurrence_Network.graphml"
)

# ==================================================
# 25. Final report
# ==================================================

print("\n" + "=" * 75)
print("KEYWORD CO-OCCURRENCE NETWORK COMPLETED")
print("=" * 75)

print(
    f"Candidate keywords   : "
    f"{TOP_N_NODES}"
)

print(
    f"Final nodes          : "
    f"{n_nodes}"
)

print(
    f"Final edges          : "
    f"{n_edges}"
)

print(
    f"Connected components : "
    f"{n_components}"
)

print(
    f"Network density      : "
    f"{network_density:.4f}"
)

print(
    f"Average degree       : "
    f"{average_degree:.4f}"
)

print(
    f"Detected communities : "
    f"{len(keyword_communities)}"
)

print(
    f"Weighted modularity  : "
    f"{network_modularity:.4f}"
)

print("=" * 75)

gc.collect()

print("\nAll network validation checks passed.")
print("Numerical results exported successfully.")
print("Figure displayed without saving.")
print("Cell 14-B completed successfully.")

# %%
# ==================================================
# Cell 15. Network centrality analysis (Table 3)
# ==================================================

import gc
import numpy as np
import pandas as pd
import networkx as nx

from IPython.display import display

# ==================================================
# 1. Analysis configuration
# ==================================================

TOP_N_CENTRALITY = 10

CENTRALITY_MAX_ITER = 5000
CENTRALITY_TOL = 1e-10

CENTRALITY_METRICS = [
    "Degree centrality",
    "Closeness centrality",
    "Betweenness centrality",
    "Eigenvector centrality"
]

# ==================================================
# 2. Check required networks
# ==================================================

assert isinstance(G_keyword, nx.Graph)
assert isinstance(G_country, nx.Graph)

assert G_keyword.number_of_nodes() > 1
assert G_country.number_of_nodes() > 1

assert G_keyword.number_of_edges() > 0
assert G_country.number_of_edges() > 0

print("=" * 75)
print("NETWORK CENTRALITY ANALYSIS")
print("=" * 75)

print(
    f"Keyword network : "
    f"{G_keyword.number_of_nodes()} nodes, "
    f"{G_keyword.number_of_edges()} edges"
)

print(
    f"Country network : "
    f"{G_country.number_of_nodes()} nodes, "
    f"{G_country.number_of_edges()} edges"
)

# ==================================================
# 3. Centrality calculation function
# ==================================================

def calculate_network_centrality(
    graph,
    node_column="Keyword"
):

    # Explicitly construct an unweighted network
    G_unweighted = nx.Graph()

    G_unweighted.add_nodes_from(
        graph.nodes()
    )

    G_unweighted.add_edges_from(
        graph.edges()
    )

    # ----------------------------------------------
    # Degree centrality
    # ----------------------------------------------

    degree_centrality = nx.degree_centrality(
        G_unweighted
    )

    # ----------------------------------------------
    # Closeness centrality
    # ----------------------------------------------

    closeness_centrality = nx.closeness_centrality(

        G_unweighted,

        distance=None,

        wf_improved=True
    )

    # ----------------------------------------------
    # Betweenness centrality
    # ----------------------------------------------

    betweenness_centrality = (
        nx.betweenness_centrality(

            G_unweighted,

            normalized=True,

            weight=None,

            endpoints=False
        )
    )

    # ----------------------------------------------
    # Eigenvector centrality
    # ----------------------------------------------

    try:

        eigenvector_centrality = (
            nx.eigenvector_centrality(

                G_unweighted,

                max_iter=CENTRALITY_MAX_ITER,

                tol=CENTRALITY_TOL,

                weight=None
            )
        )

    except nx.PowerIterationFailedConvergence:

        raise RuntimeError(
            "Eigenvector centrality did not converge."
        )

    # ----------------------------------------------
    # Combine centrality measures
    # ----------------------------------------------

    records = []

    for node in G_unweighted.nodes():

        records.append({

            node_column:
                node,

            "Frequency":
                graph.nodes[node].get(
                    "frequency",
                    np.nan
                ),

            "Community":
                graph.nodes[node].get(
                    "community",
                    np.nan
                ),

            "Degree":
                G_unweighted.degree(node),

            "Weighted degree":
                graph.degree(
                    node,
                    weight="weight"
                ),

            "Degree centrality":
                degree_centrality[node],

            "Closeness centrality":
                closeness_centrality[node],

            "Betweenness centrality":
                betweenness_centrality[node],

            "Eigenvector centrality":
                eigenvector_centrality[node]
        })

    result = pd.DataFrame(records)

    # ----------------------------------------------
    # Rank each centrality measure
    # ----------------------------------------------

    for metric in CENTRALITY_METRICS:

        result[f"{metric} rank"] = (

            result[metric]

            .rank(
                method="min",
                ascending=False
            )

            .astype(int)
        )

    result = (
        result
        .sort_values(
            ["Degree centrality", node_column],
            ascending=[False, True]
        )
        .reset_index(drop=True)
    )

    return result


# ==================================================
# 4. Keyword centrality analysis
# ==================================================

df_keyword_centrality = (
    calculate_network_centrality(

        G_keyword,

        node_column="Keyword"
    )
)

print("\n[Keyword centrality results]")

display(
    df_keyword_centrality[
        [
            "Keyword",
            "Frequency",
            "Community",
            "Degree",
            "Degree centrality",
            "Closeness centrality",
            "Betweenness centrality",
            "Eigenvector centrality"
        ]
    ].round(4)
)

# ==================================================
# 5. Country centrality analysis
# ==================================================

df_country_centrality = (
    calculate_network_centrality(

        G_country,

        node_column="Country"
    )
)

print("\n[Country centrality results]")

display(
    df_country_centrality[
        [
            "Country",
            "Frequency",
            "Community",
            "Degree",
            "Degree centrality",
            "Closeness centrality",
            "Betweenness centrality",
            "Eigenvector centrality"
        ]
    ].round(4)
)

# ==================================================
# 6. Construct Table 3
# ==================================================

# Original manuscript format:
#
# Rank |
# Degree keyword | Value |
# Closeness keyword | Value |
# Betweenness keyword | Value |
# Eigenvector keyword | Value

def construct_centrality_table(
    centrality_df,
    node_column,
    top_n=10,
    label_function=None
):

    top_n = min(
        top_n,
        len(centrality_df)
    )

    table = pd.DataFrame({

        "Rank": np.arange(
            1,
            top_n + 1
        )
    })

    metric_prefixes = {

        "Degree centrality":
            "Degree",

        "Closeness centrality":
            "Closeness",

        "Betweenness centrality":
            "Betweenness",

        "Eigenvector centrality":
            "Eigenvector"
    }

    for metric in CENTRALITY_METRICS:

        prefix = metric_prefixes[metric]

        ranked = (
            centrality_df
            .sort_values(
                [metric, node_column],
                ascending=[False, True]
            )
            .head(top_n)
            .reset_index(drop=True)
        )

        labels = ranked[node_column].tolist()

        if label_function is not None:

            labels = [
                label_function(label)
                for label in labels
            ]

        table[f"{prefix}_{node_column}"] = (
            labels
        )

        table[f"{prefix}_Value"] = (
            ranked[metric].to_numpy()
        )

    return table


# ==================================================
# 7. Keyword label formatting
# ==================================================

def format_centrality_keyword(keyword):

    if keyword in [
        "mRNA",
        "microRNA",
        "PCR",
        "RT-PCR",
        "ELISA"
    ]:

        return keyword

    return (
        keyword[0].upper()
        + keyword[1:]
    )


# ==================================================
# 8. Table 3 — Keyword centrality
# ==================================================

df_table3_keyword = (
    construct_centrality_table(

        df_keyword_centrality,

        node_column="Keyword",

        top_n=TOP_N_CENTRALITY,

        label_function=format_centrality_keyword
    )
)

# ==================================================
# 9. Display function for manuscript-style tables
# ==================================================

def display_centrality_table(
    table,
    node_column
):

    display_table = table.copy()

    # Use unique MultiIndex columns
    # to avoid duplicated-column Styler errors.

    display_table.columns = pd.MultiIndex.from_tuples([

        ("Rank", ""),

        ("Degree centrality", node_column),
        ("Degree centrality", "Value"),

        ("Closeness centrality", node_column),
        ("Closeness centrality", "Value"),

        ("Betweenness centrality", node_column),
        ("Betweenness centrality", "Value"),

        ("Eigenvector centrality", node_column),
        ("Eigenvector centrality", "Value")
    ])

    value_columns = [

        column

        for column in display_table.columns

        if column[1] == "Value"
    ]

    node_columns = [

        column

        for column in display_table.columns

        if column[1] == node_column
    ]

    assert display_table.columns.is_unique

    styled_table = (

        display_table.style

        .format({

            column: "{:.3f}"

            for column in value_columns
        })

        .set_properties(**{

            "font-family": "Arial",

            "font-size": "11pt"
        })

        .set_properties(

            subset=value_columns,

            **{
                "text-align": "center"
            }
        )

        .set_properties(

            subset=node_columns,

            **{
                "text-align": "left"
            }
        )

        .set_table_styles([

            {
                "selector": "th",

                "props": [

                    ("font-family", "Arial"),

                    ("font-size", "11pt"),

                    ("font-weight", "bold"),

                    ("text-align", "center")
                ]
            }
        ])

        .hide(axis="index")
    )

    display(styled_table)


# ==================================================
# 10. Display Table 3
# ==================================================

print("\n" + "=" * 75)
print("TABLE 3. TOP 10 KEYWORDS BY NETWORK CENTRALITY")
print("=" * 75)

display_centrality_table(

    df_table3_keyword,

    node_column="Keyword"
)

# ==================================================
# 11. Additional country centrality table
# ==================================================

def format_centrality_country(country):

    label_mapping = {

        "United States": "USA",

        "United Kingdom": "UK",

        "Korea, Republic of": "South Korea",

        "Republic of Korea": "South Korea",

        "Russian Federation": "Russia"
    }

    return label_mapping.get(
        country,
        country
    )


df_table_country_centrality = (
    construct_centrality_table(

        df_country_centrality,

        node_column="Country",

        top_n=TOP_N_CENTRALITY,

        label_function=format_centrality_country
    )
)

print("\n" + "=" * 75)
print("ADDITIONAL TABLE. TOP 10 COUNTRIES BY CENTRALITY")
print("=" * 75)

display_centrality_table(

    df_table_country_centrality,

    node_column="Country"
)

# ==================================================
# 12. Identify structurally important keywords
# ==================================================

rank_columns = [

    f"{metric} rank"

    for metric in CENTRALITY_METRICS
]

df_keyword_centrality[
    "Top 10 centrality appearances"
] = (

    df_keyword_centrality[rank_columns]

    .le(TOP_N_CENTRALITY)

    .sum(axis=1)
)

df_keyword_centrality[
    "Mean centrality rank"
] = (

    df_keyword_centrality[rank_columns]

    .mean(axis=1)
)

df_keyword_structural_importance = (
    df_keyword_centrality
    .sort_values(
        [
            "Top 10 centrality appearances",
            "Mean centrality rank",
            "Keyword"
        ],
        ascending=[False, True, True]
    )
    .reset_index(drop=True)
)

print("\n[Structurally important keywords]")

display(

    df_keyword_structural_importance[
        [
            "Keyword",
            "Frequency",
            "Community",
            "Degree centrality rank",
            "Closeness centrality rank",
            "Betweenness centrality rank",
            "Eigenvector centrality rank",
            "Top 10 centrality appearances",
            "Mean centrality rank"
        ]
    ]

    .head(20)

    .round(3)
)

# ==================================================
# 13. Identify structurally important countries
# ==================================================

df_country_centrality[
    "Top 10 centrality appearances"
] = (

    df_country_centrality[rank_columns]

    .le(TOP_N_CENTRALITY)

    .sum(axis=1)
)

df_country_centrality[
    "Mean centrality rank"
] = (

    df_country_centrality[rank_columns]

    .mean(axis=1)
)

df_country_structural_importance = (
    df_country_centrality
    .sort_values(
        [
            "Top 10 centrality appearances",
            "Mean centrality rank",
            "Country"
        ],
        ascending=[False, True, True]
    )
    .reset_index(drop=True)
)

print("\n[Structurally important countries]")

display(

    df_country_structural_importance[
        [
            "Country",
            "Frequency",
            "Community",
            "Degree centrality rank",
            "Closeness centrality rank",
            "Betweenness centrality rank",
            "Eigenvector centrality rank",
            "Top 10 centrality appearances",
            "Mean centrality rank"
        ]
    ]

    .head(20)

    .round(3)
)

# ==================================================
# 14. Frequency-centrality relationships
# ==================================================

# Spearman correlation evaluates whether
# frequently appearing nodes also occupy
# structurally central network positions.

df_keyword_centrality_correlation = (

    df_keyword_centrality[
        ["Frequency"] + CENTRALITY_METRICS
    ]

    .corr(method="spearman")
)

df_country_centrality_correlation = (

    df_country_centrality[
        ["Frequency"] + CENTRALITY_METRICS
    ]

    .corr(method="spearman")
)

print("\n[Keyword frequency-centrality correlations]")

display(
    df_keyword_centrality_correlation.round(3)
)

print("\n[Country frequency-centrality correlations]")

display(
    df_country_centrality_correlation.round(3)
)

# ==================================================
# 15. Community-level centrality statistics
# ==================================================

df_keyword_community_centrality = (

    df_keyword_centrality

    .groupby("Community")

    .agg(

        Keywords=("Keyword", "count"),

        Mean_degree_centrality=(
            "Degree centrality",
            "mean"
        ),

        Mean_closeness_centrality=(
            "Closeness centrality",
            "mean"
        ),

        Mean_betweenness_centrality=(
            "Betweenness centrality",
            "mean"
        ),

        Mean_eigenvector_centrality=(
            "Eigenvector centrality",
            "mean"
        )
    )

    .reset_index()
)

df_country_community_centrality = (

    df_country_centrality

    .groupby("Community")

    .agg(

        Countries=("Country", "count"),

        Mean_degree_centrality=(
            "Degree centrality",
            "mean"
        ),

        Mean_closeness_centrality=(
            "Closeness centrality",
            "mean"
        ),

        Mean_betweenness_centrality=(
            "Betweenness centrality",
            "mean"
        ),

        Mean_eigenvector_centrality=(
            "Eigenvector centrality",
            "mean"
        )
    )

    .reset_index()
)

print("\n[Keyword community centrality]")

display(
    df_keyword_community_centrality.round(4)
)

print("\n[Country community centrality]")

display(
    df_country_community_centrality.round(4)
)

# ==================================================
# 16. Network connectivity diagnostics
# ==================================================

df_centrality_network_qc = pd.DataFrame([

    {

        "Network": "Keyword",

        "Nodes":
            G_keyword.number_of_nodes(),

        "Edges":
            G_keyword.number_of_edges(),

        "Connected components":
            nx.number_connected_components(
                G_keyword
            ),

        "Connected":
            nx.is_connected(G_keyword),

        "Density":
            nx.density(G_keyword)
    },

    {

        "Network": "Country",

        "Nodes":
            G_country.number_of_nodes(),

        "Edges":
            G_country.number_of_edges(),

        "Connected components":
            nx.number_connected_components(
                G_country
            ),

        "Connected":
            nx.is_connected(G_country),

        "Density":
            nx.density(G_country)
    }
])

print("\n[Centrality network diagnostics]")

display(
    df_centrality_network_qc.round(4)
)

for graph, name in [
    (G_keyword, "Keyword"),
    (G_country, "Country")
]:

    if not nx.is_connected(graph):

        print(

            f"WARNING: {name} network is disconnected. "

            "Eigenvector centrality may be dominated "

            "by the component with the largest "

            "spectral radius."
        )

# ==================================================
# 17. Validate centrality calculations
# ==================================================

for centrality_df, graph, node_column in [

    (
        df_keyword_centrality,
        G_keyword,
        "Keyword"
    ),

    (
        df_country_centrality,
        G_country,
        "Country"
    )
]:

    assert len(centrality_df) == (
        graph.number_of_nodes()
    )

    assert centrality_df[node_column].is_unique

    assert centrality_df[
        CENTRALITY_METRICS
    ].notna().all().all()

    assert np.isfinite(

        centrality_df[
            CENTRALITY_METRICS
        ].to_numpy()

    ).all()

    assert (

        centrality_df[
            CENTRALITY_METRICS
        ] >= -1e-10

    ).all().all()

    assert (

        centrality_df[
            CENTRALITY_METRICS
        ] <= 1 + 1e-10

    ).all().all()

    # Verify degree centrality

    expected_degree_centrality = (

        centrality_df["Degree"]

        / (
            graph.number_of_nodes() - 1
        )
    )

    assert np.allclose(

        centrality_df["Degree centrality"],

        expected_degree_centrality
    )

    # NetworkX eigenvector centrality
    # uses unit Euclidean norm.

    assert np.isclose(

        np.linalg.norm(
            centrality_df[
                "Eigenvector centrality"
            ]
        ),

        1.0,

        atol=1e-6
    )

# ==================================================
# 18. Export numerical results
# ==================================================

centrality_output_tables = {

    "Table_3_Keyword_Centrality.csv":
        df_table3_keyword,

    "Country_Centrality_Top10.csv":
        df_table_country_centrality,

    "Keyword_Centrality_All_Nodes.csv":
        df_keyword_centrality,

    "Country_Centrality_All_Nodes.csv":
        df_country_centrality,

    "Keyword_Structural_Importance.csv":
        df_keyword_structural_importance,

    "Country_Structural_Importance.csv":
        df_country_structural_importance,

    "Keyword_Centrality_Correlation.csv":
        df_keyword_centrality_correlation
        .reset_index(),

    "Country_Centrality_Correlation.csv":
        df_country_centrality_correlation
        .reset_index(),

    "Keyword_Community_Centrality.csv":
        df_keyword_community_centrality,

    "Country_Community_Centrality.csv":
        df_country_community_centrality,

    "Centrality_Network_QC.csv":
        df_centrality_network_qc
}

for filename, table in (
    centrality_output_tables.items()
):

    table.to_csv(

        TABLE_DIR / filename,

        index=False,

        encoding="utf-8-sig"
    )

# ==================================================
# 19. Add centrality attributes to graph objects
# ==================================================

for graph, centrality_df, node_column in [

    (
        G_keyword,
        df_keyword_centrality,
        "Keyword"
    ),

    (
        G_country,
        df_country_centrality,
        "Country"
    )
]:

    for metric in CENTRALITY_METRICS:

        attribute_name = (

            metric

            .lower()

            .replace(" ", "_")
        )

        attribute_mapping = {

            node: float(value)

            for node, value in zip(

                centrality_df[node_column],

                centrality_df[metric]
            )
        }

        nx.set_node_attributes(

            graph,

            attribute_mapping,

            attribute_name
        )

# Save updated graph structures

nx.write_graphml(

    G_keyword,

    MODEL_DIR / "Keyword_Cooccurrence_Network.graphml"
)

nx.write_graphml(

    G_country,

    MODEL_DIR / "International_Collaboration_Network.graphml"
)

# ==================================================
# 20. Final report
# ==================================================

print("\n" + "=" * 75)
print("NETWORK CENTRALITY ANALYSIS COMPLETED")
print("=" * 75)

print("\n[Highest-ranking keywords]")

for metric in CENTRALITY_METRICS:

    top_row = (
        df_keyword_centrality
        .sort_values(
            [metric, "Keyword"],
            ascending=[False, True]
        )
        .iloc[0]
    )

    print(

        f"{metric:<25}: "

        f"{top_row['Keyword']} "

        f"({top_row[metric]:.4f})"
    )

print("\n[Highest-ranking countries]")

for metric in CENTRALITY_METRICS:

    top_row = (
        df_country_centrality
        .sort_values(
            [metric, "Country"],
            ascending=[False, True]
        )
        .iloc[0]
    )

    print(

        f"{metric:<25}: "

        f"{top_row['Country']} "

        f"({top_row[metric]:.4f})"
    )

print("\n" + "=" * 75)

gc.collect()

print("All centrality validation checks passed.")
print("Table 3 generated successfully.")
print("Numerical results exported successfully.")
print("Cell 15 completed successfully.")

# %% [markdown]
# ## 6. E1 embeddings and GPU validation
# 
# CUDA-enabled PyTorch and an NVIDIA GPU are required for the original embedding workflow. Saved core datasets can be restored here; this does not restore every earlier interactive variable.

# %%
# ==================================================
# Cell 16. GPU-accelerated SentenceTransformer
#          embedding generation
# ==================================================

import os
import gc
import sys
import json
import time
import random
import hashlib
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from tqdm.auto import tqdm
from IPython.display import display
from importlib.metadata import version

# ==================================================
# 1. GPU environment check
# ==================================================

print("=" * 75)
print("GPU ENVIRONMENT CHECK")
print("=" * 75)

print("Python path    :", sys.executable)
print("PyTorch version:", torch.__version__)
print("CUDA version   :", torch.version.cuda)
print("CUDA available :", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA GPU is not available. "
        "Check CUDA-enabled PyTorch installation "
        "and Jupyter kernel."
    )

DEVICE = "cuda:0"

torch.cuda.set_device(0)

GPU_NAME = torch.cuda.get_device_name(0)

GPU_MEMORY_GB = (
    torch.cuda.get_device_properties(0)
    .total_memory / 1024**3
)

print("Selected device:", DEVICE)
print("GPU            :", GPU_NAME)
print(f"GPU memory     : {GPU_MEMORY_GB:.2f} GB")

# GPU calculation test
x = torch.randn(1000, 1000, device=DEVICE)
y = x @ x

print("GPU test       :", y.device)

del x, y

torch.cuda.empty_cache()

# Import after CUDA verification
from sentence_transformers import SentenceTransformer

# ==================================================
# 2. Analysis configuration
# ==================================================

RANDOM_STATE = 42

EMBEDDING_MODEL_NAME = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

MAX_SEQUENCE_LENGTH = 256

BATCH_SIZE = 64
MIN_BATCH_SIZE = 8

NORMALIZE_EMBEDDINGS = True

FORCE_RECOMPUTE = False

TOKEN_BATCH_SIZE = 256

N_SIMILARITY_PAIRS = 10000

# ==================================================
# 3. Random seed and numerical precision
# ==================================================

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

torch.manual_seed(RANDOM_STATE)
torch.cuda.manual_seed_all(RANDOM_STATE)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

# ==================================================
# 4. Restore directory configuration
# ==================================================

# Portable project paths; see project_config.py and README.md.
import os
import sys
from pathlib import Path

if os.environ.get("VET_PROJECT_ROOT"):
    _project_candidates = [Path(os.environ["VET_PROJECT_ROOT"]).expanduser().resolve()]
else:
    _project_candidates = []
    if "__file__" in globals():
        _script_directory = Path(__file__).resolve().parent
        _project_candidates.extend([_script_directory, *_script_directory.parents])
    _project_candidates.extend([Path.cwd(), *Path.cwd().parents])

PROJECT_ROOT = next(
    (p for p in _project_candidates if (p / "project_config.py").is_file()),
    None,
)
if PROJECT_ROOT is None:
    raise FileNotFoundError(
        "Cannot find project_config.py. Start Jupyter from the 34_journals "
        "directory or set VET_PROJECT_ROOT to that directory."
    )
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from project_config import load_project_paths
globals().update(load_project_paths(PROJECT_ROOT))

if not DATA_DIR.exists():
    raise FileNotFoundError(
        f"Dataset directory not found:\n{DATA_DIR}"
    )

for directory in [
    TABLE_DIR,
    MODEL_DIR,
    EMBEDDING_DIR
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )

print("\n[Directory configuration]")

print("Dataset directory:", DATA_DIR)
print("Table directory  :", TABLE_DIR)
print("Model directory  :", MODEL_DIR)
print("Embedding directory:", EMBEDDING_DIR)

print("\n[Available dataset files]")

for path in sorted(DATA_DIR.iterdir()):

    if path.suffix.lower() in [
        ".csv",
        ".parquet"
    ]:

        print(path.name)

# ==================================================
# 5. Dataset restoration function
# ==================================================

def load_saved_dataset(
    directory,
    dataset_type,
    required_columns
):

    candidates = [
        path
        for path in Path(directory).glob("*")
        if path.suffix.lower() in [
            ".parquet",
            ".csv"
        ]
    ]

    # Prefer Parquet over CSV
    candidates = sorted(
        candidates,
        key=lambda path: (
            path.suffix.lower() != ".parquet",
            path.name.lower()
        )
    )

    valid_candidates = []

    for path in candidates:

        # Restrict to the requested dataset type
        if dataset_type.lower() not in path.stem.lower():
            continue

        try:

            if path.suffix.lower() == ".parquet":

                import pyarrow.parquet as pq

                columns = pq.read_schema(path).names

            else:

                columns = pd.read_csv(
                    path,
                    nrows=0,
                    encoding="utf-8-sig"
                ).columns.tolist()

            if set(required_columns).issubset(columns):

                valid_candidates.append(path)

        except Exception as error:

            print(
                f"Skipping {path.name}: {error}"
            )

    # Remove duplicate CSV/Parquet versions
    unique_candidates = {}

    for path in valid_candidates:

        unique_candidates.setdefault(
            path.stem,
            path
        )

    valid_candidates = list(
        unique_candidates.values()
    )

    if len(valid_candidates) != 1:

        raise RuntimeError(
            f"Could not uniquely identify "
            f"the {dataset_type} dataset.\n"
            f"Matching files: {valid_candidates}\n"
            "Check the available dataset files above."
        )

    selected_path = valid_candidates[0]

    if selected_path.suffix.lower() == ".parquet":

        dataset = pd.read_parquet(
            selected_path
        )

    else:

        dataset = pd.read_csv(
            selected_path,
            encoding="utf-8-sig",
            dtype={"Document_ID": str},
            low_memory=False
        )

    print(
        f"Loaded: {selected_path.name}"
    )

    print(
        f"Documents: {len(dataset):,}"
    )

    return dataset


# ==================================================
# 6. Restore datasets after kernel restart
# ==================================================

if "df_topic" not in globals():

    df_topic = load_saved_dataset(
        DATA_DIR,
        dataset_type="topic",
        required_columns=[
            "Document_ID",
            "Year",
            "Journal",
            "Title_clean",
            "Abstract_clean",
            "Text"
        ]
    )

if "df_biblio" not in globals():

    df_biblio = load_saved_dataset(
        DATA_DIR,
        dataset_type="biblio",
        required_columns=[
            "Document_ID",
            "Year",
            "Journal"
        ]
    )

# ==================================================
# 7. Validate BERTopic dataset
# ==================================================

required_columns = [
    "Document_ID",
    "Year",
    "Journal",
    "Title_clean",
    "Abstract_clean",
    "Text"
]

missing_columns = [
    column
    for column in required_columns
    if column not in df_topic.columns
]

if missing_columns:

    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

df_topic = (
    df_topic
    .reset_index(drop=True)
    .copy()
)

assert df_topic["Document_ID"].notna().all()

assert df_topic["Document_ID"].is_unique

assert df_topic["Text"].notna().all()

assert df_topic["Text"].str.strip().ne("").all()

docs = (
    df_topic["Text"]
    .astype(str)
    .tolist()
)

doc_ids = (
    df_topic["Document_ID"]
    .astype(str)
    .tolist()
)

years = (
    pd.to_numeric(
        df_topic["Year"],
        errors="raise"
    )
    .astype(int)
    .to_numpy()
)

n_topic_documents = len(docs)

assert n_topic_documents > 0

assert len(docs) == len(doc_ids) == len(years)

assert set(doc_ids).issubset(
    set(df_biblio["Document_ID"].astype(str))
)

print("\n[BERTopic dataset]")

print(
    f"Bibliometric documents : "
    f"{len(df_biblio):,}"
)

print(
    f"BERTopic documents      : "
    f"{n_topic_documents:,}"
)

print(
    f"Excluded documents      : "
    f"{len(df_biblio) - n_topic_documents:,}"
)

print(
    f"Document retention      : "
    f"{n_topic_documents / len(df_biblio) * 100:.2f}%"
)

# ==================================================
# 8. Load SentenceTransformer on GPU
# ==================================================

print("\nLoading SentenceTransformer model...")

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL_NAME,
    device=DEVICE
)

embedding_model.max_seq_length = (
    MAX_SEQUENCE_LENGTH
)

embedding_model = embedding_model.to(DEVICE)

embedding_model.float()
embedding_model.eval()

EMBEDDING_DIMENSION = (
    embedding_model
    .get_sentence_embedding_dimension()
)

actual_model_device = next(
    embedding_model.parameters()
).device

assert actual_model_device.type == "cuda"

assert EMBEDDING_DIMENSION == 384

print("\n[Embedding model configuration]")

print("Model:", EMBEDDING_MODEL_NAME)
print("Model device:", actual_model_device)
print("Embedding dimension:", EMBEDDING_DIMENSION)
print("Maximum sequence length:", MAX_SEQUENCE_LENGTH)
print("Initial batch size:", BATCH_SIZE)

# ==================================================
# 9. GPU embedding test
# ==================================================

with torch.inference_mode():

    test_embeddings = embedding_model.encode(
        docs[:min(4, len(docs))],
        batch_size=4,
        device=DEVICE,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

assert test_embeddings.device.type == "cuda"

print("\n[GPU embedding test]")

print(
    "Test embedding shape:",
    tuple(test_embeddings.shape)
)

print(
    "Test embedding device:",
    test_embeddings.device
)

del test_embeddings

torch.cuda.empty_cache()

# ==================================================
# 10. Embedding cache configuration
# ==================================================

EMBEDDING_PATH = (
    EMBEDDING_DIR
    / "Veterinary_MiniLM_Embeddings.npy"
)

EMBEDDING_METADATA_PATH = (
    EMBEDDING_DIR
    / "Veterinary_MiniLM_Metadata.json"
)

EMBEDDING_DOCUMENT_PATH = (
    EMBEDDING_DIR
    / "Veterinary_MiniLM_Document_Order.csv"
)

# ==================================================
# 11. Dataset fingerprint
# ==================================================

dataset_hasher = hashlib.sha256()

for document_id, text in tqdm(
    zip(doc_ids, docs),
    total=n_topic_documents,
    desc="Generating dataset fingerprint"
):

    for value in (document_id, text):

        encoded = value.encode("utf-8")

        dataset_hasher.update(
            len(encoded).to_bytes(8, "big")
        )

        dataset_hasher.update(encoded)

dataset_fingerprint = (
    dataset_hasher.hexdigest()
)

print(
    "\nDataset fingerprint:",
    dataset_fingerprint[:20] + "..."
)

# ==================================================
# 12. Embedding configuration metadata
# ==================================================

embedding_config = {

    "model_name":
        EMBEDDING_MODEL_NAME,

    "embedding_dimension":
        int(EMBEDDING_DIMENSION),

    "max_sequence_length":
        int(MAX_SEQUENCE_LENGTH),

    "normalize_embeddings":
        bool(NORMALIZE_EMBEDDINGS),

    "dtype":
        "float32",

    "n_documents":
        int(n_topic_documents),

    "dataset_fingerprint":
        dataset_fingerprint,

    "random_state":
        int(RANDOM_STATE),

    "device_type":
        "cuda",

    "torch_version":
        str(torch.__version__),

    "cuda_version":
        str(torch.version.cuda),

    "sentence_transformers_version":
        version("sentence-transformers"),

    "transformers_version":
        version("transformers")
}

# ==================================================
# 13. Validate existing embedding cache
# ==================================================

cache_valid = False

if (
    not FORCE_RECOMPUTE
    and EMBEDDING_PATH.exists()
    and EMBEDDING_METADATA_PATH.exists()
    and EMBEDDING_DOCUMENT_PATH.exists()
):

    try:

        with open(
            EMBEDDING_METADATA_PATH,
            "r",
            encoding="utf-8"
        ) as f:

            saved_config = json.load(f)

        saved_doc_ids = (
            pd.read_csv(
                EMBEDDING_DOCUMENT_PATH,
                dtype={"Document_ID": str}
            )["Document_ID"]
            .tolist()
        )

        metadata_matches = all(
            saved_config.get(key) == value
            for key, value in embedding_config.items()
        )

        document_order_matches = (
            saved_doc_ids == doc_ids
        )

        if (
            metadata_matches
            and document_order_matches
        ):

            cached_embeddings = np.load(
                EMBEDDING_PATH,
                mmap_mode="r",
                allow_pickle=False
            )

            cache_valid = (
                cached_embeddings.shape
                == (
                    n_topic_documents,
                    EMBEDDING_DIMENSION
                )
                and cached_embeddings.dtype
                == np.float32
            )

            if cache_valid:

                cache_valid = (
                    np.isfinite(cached_embeddings).all()
                    and np.allclose(
                        np.linalg.norm(
                            cached_embeddings,
                            axis=1
                        ),
                        1.0,
                        atol=1e-4
                    )
                )

            del cached_embeddings

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError
    ) as error:

        print(
            f"Cache validation failed: {error}"
        )

        cache_valid = False

# ==================================================
# 14. Generate or load embeddings
# ==================================================

start_time = time.perf_counter()

current_batch_size = BATCH_SIZE

torch.cuda.reset_peak_memory_stats()

if cache_valid:

    print("\nValid GPU embedding cache found.")

    embeddings = np.load(
        EMBEDDING_PATH,
        allow_pickle=False
    )

    embedding_source = "Cached"

else:

    print("\n" + "=" * 75)
    print("GENERATING DOCUMENT EMBEDDINGS ON GPU")
    print("=" * 75)

    print("GPU:", GPU_NAME)
    print(f"Documents: {n_topic_documents:,}")
    print("Batch size:", current_batch_size)

    # Preallocate CPU memory for final embeddings
    embeddings = np.empty(
        (
            n_topic_documents,
            EMBEDDING_DIMENSION
        ),
        dtype=np.float32
    )

    start_index = 0

    with tqdm(
        total=n_topic_documents,
        desc="GPU embedding generation",
        unit="docs",
        dynamic_ncols=True
    ) as progress_bar:

        while start_index < n_topic_documents:

            end_index = min(
                start_index + current_batch_size,
                n_topic_documents
            )

            batch_docs = docs[
                start_index:end_index
            ]

            oom_detected = False

            try:

                with torch.inference_mode():

                    batch_embeddings = (
                        embedding_model.encode(
                            batch_docs,
                            batch_size=current_batch_size,
                            device=DEVICE,
                            show_progress_bar=False,
                            convert_to_numpy=True,
                            normalize_embeddings=True
                        )
                    )

            except torch.cuda.OutOfMemoryError:

                oom_detected = True

            if oom_detected:

                gc.collect()
                torch.cuda.empty_cache()

                if current_batch_size <= MIN_BATCH_SIZE:

                    raise RuntimeError(
                        "Insufficient GPU memory "
                        "at minimum batch size."
                    )

                current_batch_size = max(
                    MIN_BATCH_SIZE,
                    current_batch_size // 2
                )

                tqdm.write(
                    f"CUDA OOM: reducing batch size "
                    f"to {current_batch_size}"
                )

                continue

            embeddings[
                start_index:end_index
            ] = np.asarray(
                batch_embeddings,
                dtype=np.float32
            )

            progress_bar.update(
                end_index - start_index
            )

            start_index = end_index

            del batch_embeddings

            allocated_gb = (
                torch.cuda.memory_allocated()
                / 1024**3
            )

            reserved_gb = (
                torch.cuda.memory_reserved()
                / 1024**3
            )

            progress_bar.set_postfix(
                {
                    "batch": current_batch_size,
                    "allocated": f"{allocated_gb:.2f} GB",
                    "reserved": f"{reserved_gb:.2f} GB"
                },
                refresh=False
            )

    torch.cuda.synchronize()

    embedding_source = "Generated on GPU"

elapsed_seconds = (
    time.perf_counter() - start_time
)

peak_gpu_memory_gb = (
    torch.cuda.max_memory_allocated()
    / 1024**3
)

# ==================================================
# 15. Embedding validation
# ==================================================

expected_shape = (
    n_topic_documents,
    EMBEDDING_DIMENSION
)

assert embeddings.shape == expected_shape

assert embeddings.dtype == np.float32

assert np.isfinite(embeddings).all()

embedding_norms = np.linalg.norm(
    embeddings,
    axis=1
)

assert np.all(embedding_norms > 0)

assert np.allclose(
    embedding_norms,
    1.0,
    atol=1e-4
)

print("\n[Embedding validation]")

print("Embedding shape:", embeddings.shape)
print("Data type:", embeddings.dtype)

print(
    f"Mean L2 norm: "
    f"{embedding_norms.mean():.6f}"
)

print(
    f"Minimum L2 norm: "
    f"{embedding_norms.min():.6f}"
)

print(
    f"Maximum L2 norm: "
    f"{embedding_norms.max():.6f}"
)

print(
    f"Embedding memory: "
    f"{embeddings.nbytes / 1024**2:.2f} MB"
)

# ==================================================
# 16. Save validated embeddings
# ==================================================

df_embedding_documents = pd.DataFrame({

    "Embedding_index":
        np.arange(n_topic_documents),

    "Document_ID":
        doc_ids,

    "Year":
        years,

    "Journal":
        df_topic["Journal"].to_numpy()
})

if not cache_valid:

    # Save to temporary files first
    temporary_embedding_path = (
        EMBEDDING_DIR
        / "Veterinary_MiniLM_Embeddings.tmp.npy"
    )

    temporary_document_path = (
        EMBEDDING_DIR
        / "Veterinary_MiniLM_Document_Order.tmp.csv"
    )

    temporary_metadata_path = (
        EMBEDDING_DIR
        / "Veterinary_MiniLM_Metadata.tmp.json"
    )

    np.save(
        temporary_embedding_path,
        embeddings,
        allow_pickle=False
    )

    df_embedding_documents.to_csv(
        temporary_document_path,
        index=False,
        encoding="utf-8-sig"
    )

    with open(
        temporary_metadata_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            embedding_config,
            f,
            indent=4,
            ensure_ascii=False
        )

    # Invalidate old metadata before replacing cache
    if EMBEDDING_METADATA_PATH.exists():

        EMBEDDING_METADATA_PATH.unlink()

    os.replace(
        temporary_embedding_path,
        EMBEDDING_PATH
    )

    os.replace(
        temporary_document_path,
        EMBEDDING_DOCUMENT_PATH
    )

    os.replace(
        temporary_metadata_path,
        EMBEDDING_METADATA_PATH
    )

    print(
        "\nGPU embedding cache saved successfully."
    )

# ==================================================
# 17. Document token-length diagnostics
# ==================================================

# This stage runs on CPU.
# No truncation is applied during diagnostics.

token_lengths = []

for start in tqdm(
    range(
        0,
        n_topic_documents,
        TOKEN_BATCH_SIZE
    ),
    desc="Checking document token lengths",
    dynamic_ncols=True
):

    batch_docs = docs[
        start:start + TOKEN_BATCH_SIZE
    ]

    encoded = embedding_model.tokenizer(
        batch_docs,
        add_special_tokens=True,
        truncation=False,
        padding=False,
        return_attention_mask=False,
        verbose=False
    )

    token_lengths.extend([
        len(token_ids)
        for token_ids in encoded["input_ids"]
    ])

token_lengths = np.asarray(
    token_lengths,
    dtype=np.int32
)

assert len(token_lengths) == n_topic_documents

truncated_mask = (
    token_lengths > MAX_SEQUENCE_LENGTH
)

n_truncated_documents = int(
    truncated_mask.sum()
)

truncation_ratio = (
    n_truncated_documents
    / n_topic_documents
    * 100
)

# Approximate token retention including special tokens
retained_token_ratio = (
    np.minimum(
        token_lengths,
        MAX_SEQUENCE_LENGTH
    )
    / token_lengths
    * 100
)

# ==================================================
# 18. Token-length quality control
# ==================================================

df_embedding_token_qc = pd.DataFrame({

    "Metric": [
        "Documents",
        "Mean tokens",
        "Median tokens",
        "Minimum tokens",
        "Maximum tokens",
        "25th percentile",
        "75th percentile",
        "90th percentile",
        "95th percentile",
        "Maximum sequence length",
        "Documents exceeding token limit",
        "Documents exceeding token limit (%)",
        "Mean retained token ratio (%)"
    ],

    "Value": [
        n_topic_documents,
        token_lengths.mean(),
        np.median(token_lengths),
        token_lengths.min(),
        token_lengths.max(),
        np.percentile(token_lengths, 25),
        np.percentile(token_lengths, 75),
        np.percentile(token_lengths, 90),
        np.percentile(token_lengths, 95),
        MAX_SEQUENCE_LENGTH,
        n_truncated_documents,
        truncation_ratio,
        retained_token_ratio.mean()
    ]
})

print("\n[Document token-length diagnostics]")

display(
    df_embedding_token_qc.round(3)
)

# ==================================================
# 19. Document-level token information
# ==================================================

df_token_documents = pd.DataFrame({

    "Document_ID":
        doc_ids,

    "Year":
        years,

    "Journal":
        df_topic["Journal"].to_numpy(),

    "Token_length":
        token_lengths,

    "Exceeds_token_limit":
        truncated_mask,

    "Retained_token_ratio (%)":
        retained_token_ratio
})

# ==================================================
# 20. Annual and journal-level diagnostics
# ==================================================

def summarize_token_lengths(
    dataset,
    group_column
):

    result = (
        dataset
        .groupby(group_column)
        .agg(
            Documents=(
                "Document_ID", "count"
            ),

            Mean_tokens=(
                "Token_length", "mean"
            ),

            Median_tokens=(
                "Token_length", "median"
            ),

            Documents_exceeding_limit=(
                "Exceeds_token_limit", "sum"
            ),

            Mean_retained_token_ratio=(
                "Retained_token_ratio (%)", "mean"
            )
        )
        .reset_index()
    )

    result[
        "Documents exceeding limit (%)"
    ] = (
        result["Documents_exceeding_limit"]
        / result["Documents"]
        * 100
    )

    return result


df_token_annual = summarize_token_lengths(
    df_token_documents,
    "Year"
)

df_token_journal = summarize_token_lengths(
    df_token_documents,
    "Journal"
)

df_token_journal = (
    df_token_journal
    .sort_values(
        "Documents",
        ascending=False
    )
    .reset_index(drop=True)
)

print("\n[Annual token-length diagnostics]")

display(
    df_token_annual.round(3)
)

print("\n[Journal-level token-length diagnostics]")

display(
    df_token_journal.round(3)
)

# ==================================================
# 21. Embedding quality diagnostics
# ==================================================

embedding_variance = np.var(
    embeddings,
    axis=0,
    dtype=np.float64
)

rng = np.random.default_rng(
    RANDOM_STATE
)

pair_index_1 = rng.integers(
    0,
    n_topic_documents,
    size=N_SIMILARITY_PAIRS
)

pair_index_2 = rng.integers(
    0,
    n_topic_documents,
    size=N_SIMILARITY_PAIRS
)

valid_pairs = (
    pair_index_1 != pair_index_2
)

pair_index_1 = pair_index_1[valid_pairs]
pair_index_2 = pair_index_2[valid_pairs]

sampled_cosine_similarities = np.einsum(
    "ij,ij->i",
    embeddings[pair_index_1],
    embeddings[pair_index_2]
)

sampled_cosine_similarities = np.clip(
    sampled_cosine_similarities,
    -1.0,
    1.0
)

df_embedding_qc = pd.DataFrame({

    "Metric": [
        "Number of documents",
        "Embedding dimension",
        "Mean L2 norm",
        "Standard deviation of L2 norms",
        "Mean dimension variance",
        "Minimum dimension variance",
        "Maximum dimension variance",
        "Sampled document pairs",
        "Mean pairwise cosine similarity",
        "Median pairwise cosine similarity",
        "Standard deviation of cosine similarity",
        "5th percentile cosine similarity",
        "95th percentile cosine similarity",
        "Embedding memory (MB)",
        "Peak GPU allocated memory (GB)",
        "Elapsed time (minutes)"
    ],

    "Value": [
        n_topic_documents,
        EMBEDDING_DIMENSION,
        embedding_norms.mean(),
        embedding_norms.std(),
        embedding_variance.mean(),
        embedding_variance.min(),
        embedding_variance.max(),
        len(sampled_cosine_similarities),
        sampled_cosine_similarities.mean(),
        np.median(sampled_cosine_similarities),
        sampled_cosine_similarities.std(),
        np.percentile(
            sampled_cosine_similarities, 5
        ),
        np.percentile(
            sampled_cosine_similarities, 95
        ),
        embeddings.nbytes / 1024**2,
        peak_gpu_memory_gb,
        elapsed_seconds / 60
    ]
})

print("\n[Embedding quality-control statistics]")

display(
    df_embedding_qc.round(6)
)

# ==================================================
# 22. Dataset summary for manuscript
# ==================================================

df_embedding_dataset_summary = pd.DataFrame({

    "Metric": [
        "Bibliometric documents",
        "BERTopic documents",
        "Excluded documents",
        "Document retention (%)",
        "Embedding model",
        "Embedding dimension",
        "Maximum sequence length",
        "L2 normalization",
        "Data type",
        "Computing device",
        "GPU",
        "GPU memory (GB)",
        "PyTorch version",
        "CUDA version",
        "Initial batch size",
        "Final batch size",
        "Embedding source"
    ],

    "Value": [
        len(df_biblio),
        n_topic_documents,
        len(df_biblio) - n_topic_documents,
        n_topic_documents / len(df_biblio) * 100,
        EMBEDDING_MODEL_NAME,
        EMBEDDING_DIMENSION,
        MAX_SEQUENCE_LENGTH,
        NORMALIZE_EMBEDDINGS,
        str(embeddings.dtype),
        DEVICE,
        GPU_NAME,
        GPU_MEMORY_GB,
        str(torch.__version__),
        str(torch.version.cuda),
        BATCH_SIZE,
        current_batch_size if not cache_valid else "N/A",
        embedding_source
    ]
})

print("\n[Embedding dataset summary]")

display(
    df_embedding_dataset_summary
)

# ==================================================
# 23. Export numerical results
# ==================================================

embedding_output_tables = {

    "Embedding_Dataset_Summary.csv":
        df_embedding_dataset_summary,

    "Embedding_Quality_Control.csv":
        df_embedding_qc,

    "Embedding_Token_Length_QC.csv":
        df_embedding_token_qc,

    "Embedding_Annual_Token_Length.csv":
        df_token_annual,

    "Embedding_Journal_Token_Length.csv":
        df_token_journal
}

for filename, table in embedding_output_tables.items():

    table.to_csv(
        TABLE_DIR / filename,
        index=False,
        encoding="utf-8-sig"
    )

df_token_documents.to_csv(
    EMBEDDING_DIR / "Document_Token_Length.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# 24. Final validation
# ==================================================

assert len(docs) == embeddings.shape[0]

assert len(doc_ids) == embeddings.shape[0]

assert len(years) == embeddings.shape[0]

assert (
    df_topic["Document_ID"]
    .astype(str)
    .tolist()
    == doc_ids
)

assert next(
    embedding_model.parameters()
).device.type == "cuda"

assert embeddings.dtype == np.float32

assert np.isfinite(embeddings).all()

# ==================================================
# 25. Final report
# ==================================================

print("\n" + "=" * 75)
print("GPU EMBEDDING GENERATION COMPLETED")
print("=" * 75)

print(
    f"GPU                       : "
    f"{GPU_NAME}"
)

print(
    f"Computing device          : "
    f"{DEVICE}"
)

print(
    f"BERTopic documents        : "
    f"{n_topic_documents:,}"
)

print(
    f"Embedding model           : "
    f"{EMBEDDING_MODEL_NAME}"
)

print(
    f"Embedding shape           : "
    f"{embeddings.shape}"
)

print(
    f"Embedding memory          : "
    f"{embeddings.nbytes / 1024**2:.2f} MB"
)

print(
    f"Embedding source          : "
    f"{embedding_source}"
)

print(
    f"Peak GPU allocated memory : "
    f"{peak_gpu_memory_gb:.2f} GB"
)

print(
    f"Elapsed time              : "
    f"{elapsed_seconds / 60:.2f} min"
)

if not cache_valid:

    print(
        f"Final batch size          : "
        f"{current_batch_size}"
    )

    print(
        f"Processing speed          : "
        f"{n_topic_documents / max(elapsed_seconds, 1e-9):.2f} "
        f"documents/sec"
    )

print(
    f"Documents exceeding limit : "
    f"{truncation_ratio:.2f}%"
)

print(
    f"Mean retained token ratio : "
    f"{retained_token_ratio.mean():.2f}%"
)

print("=" * 75)

gc.collect()

torch.cuda.empty_cache()

print("\nAll embedding validation checks passed.")
print("GPU embeddings ready for BERTopic modeling.")
print("Cell 16 completed successfully.")

# %% [markdown]
# ## 7. E2 and E3 embeddings
# 
# The successful direct-token E3 encoder and its validation have been integrated into this cell. The obsolete failure/recovery sequence has been removed. Cache provenance records the encoding implementation.

# %%
# ==================================================
# Cell 16-A. Extended and chunk-based embeddings
# ==================================================

import os
import gc
import json
import time
import hashlib
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from tqdm.auto import tqdm
from IPython.display import display
from importlib.metadata import version
from sentence_transformers import SentenceTransformer

# ==================================================
# 1. Analysis configuration
# ==================================================

RANDOM_STATE = 42

DEVICE = "cuda:0"

E1_MAX_LENGTH = 256
E2_MAX_LENGTH = 512
E3_MAX_LENGTH = 256

E2_BATCH_SIZE = 32
E3_BATCH_SIZE = 64

MIN_BATCH_SIZE = 8

TOKEN_BATCH_SIZE = 256

DOCUMENT_BLOCK_SIZE = 512

FORCE_RECOMPUTE_E2 = False
FORCE_RECOMPUTE_E3 = False

EMBEDDING_DIMENSION = 384

# ==================================================
# 2. GPU and dataset validation
# ==================================================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is not available.")

torch.cuda.set_device(0)

np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)
torch.cuda.manual_seed_all(RANDOM_STATE)

assert len(docs) == len(doc_ids)
assert len(docs) == len(df_topic)
assert len(docs) == len(embeddings)

assert embeddings.shape[1] == EMBEDDING_DIMENSION

assert (
    df_topic["Document_ID"].astype(str).tolist()
    == doc_ids
)

n_topic_documents = len(docs)

GPU_NAME = torch.cuda.get_device_name(0)

print("=" * 75)
print("EXTENDED AND CHUNK-BASED EMBEDDINGS")
print("=" * 75)

print("GPU:", GPU_NAME)
print("Device:", DEVICE)
print(f"Documents: {n_topic_documents:,}")
print("Embedding dimension:", EMBEDDING_DIMENSION)

# ==================================================
# 3. Preserve E1 baseline
# ==================================================

embeddings_E1 = embeddings

assert embeddings_E1.dtype == np.float32

assert np.isfinite(embeddings_E1).all()

assert np.allclose(
    np.linalg.norm(embeddings_E1, axis=1),
    1.0,
    atol=1e-4
)

print("\n[E1 baseline]")

print("Shape:", embeddings_E1.shape)
print("Maximum sequence length:", E1_MAX_LENGTH)

# ==================================================
# 4. Load and validate embedding model
# ==================================================

EMBEDDING_MODEL_NAME = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

if "embedding_model" not in globals():

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL_NAME,
        device=DEVICE
    )

embedding_model = embedding_model.to(DEVICE)

embedding_model.float()
embedding_model.eval()

tokenizer = embedding_model.tokenizer

transformer_module = embedding_model[0]

transformer_config = (
    transformer_module.auto_model.config
)

max_position_embeddings = int(
    transformer_config.max_position_embeddings
)

N_SPECIAL_TOKENS = (
    tokenizer.num_special_tokens_to_add(
        pair=False
    )
)

# Explicit BERT special tokens from the successful E3 recovery.
CLS_TOKEN_ID = tokenizer.cls_token_id
SEP_TOKEN_ID = tokenizer.sep_token_id
PAD_TOKEN_ID = tokenizer.pad_token_id
assert CLS_TOKEN_ID is not None
assert SEP_TOKEN_ID is not None
assert PAD_TOKEN_ID is not None
assert N_SPECIAL_TOKENS == 2, "This implementation requires the MiniLM BERT tokenizer with CLS and SEP."

E3_CONTENT_LENGTH = (
    E3_MAX_LENGTH - N_SPECIAL_TOKENS
)

assert E2_MAX_LENGTH <= max_position_embeddings

assert E3_CONTENT_LENGTH > 0

print("\n[Model configuration]")

print("Model:", EMBEDDING_MODEL_NAME)

print(
    "Maximum positional embeddings:",
    max_position_embeddings
)

print(
    "Special tokens per sequence:",
    N_SPECIAL_TOKENS
)

print(
    "E3 content tokens per chunk:",
    E3_CONTENT_LENGTH
)

# ==================================================
# 5. Output directories
# ==================================================

EMBEDDING_DIR = MODEL_DIR / "Embeddings"

EMBEDDING_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TABLE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# Separate files for each strategy
E2_PATH = (
    EMBEDDING_DIR
    / "Veterinary_MiniLM_E2_512.npy"
)

E3_PATH = (
    EMBEDDING_DIR
    / "Veterinary_MiniLM_E3_Chunked.npy"
)

E2_METADATA_PATH = (
    EMBEDDING_DIR
    / "Veterinary_MiniLM_E2_512_Metadata.json"
)

E3_METADATA_PATH = (
    EMBEDDING_DIR
    / "Veterinary_MiniLM_E3_Chunked_Metadata.json"
)

E3_CHUNK_QC_PATH = (
    EMBEDDING_DIR
    / "Veterinary_MiniLM_E3_Chunk_QC.csv"
)

# ==================================================
# 6. Dataset fingerprint
# ==================================================

dataset_hasher = hashlib.sha256()

for document_id, text in tqdm(
    zip(doc_ids, docs),
    total=n_topic_documents,
    desc="Checking dataset fingerprint"
):

    for value in (document_id, text):

        encoded = value.encode("utf-8")

        dataset_hasher.update(
            len(encoded).to_bytes(8, "big")
        )

        dataset_hasher.update(encoded)

dataset_fingerprint = (
    dataset_hasher.hexdigest()
)

common_metadata = {

    "model_name":
        EMBEDDING_MODEL_NAME,

    "dataset_fingerprint":
        dataset_fingerprint,

    "n_documents":
        n_topic_documents,

    "embedding_dimension":
        EMBEDDING_DIMENSION,

    "dtype":
        "float32",

    "normalize_embeddings":
        True,

    "random_state":
        RANDOM_STATE,

    "torch_version":
        str(torch.__version__),

    "sentence_transformers_version":
        version("sentence-transformers"),

    "transformers_version":
        version("transformers"),

    "cuda_version":
        str(torch.version.cuda)
}

E2_METADATA = {

    **common_metadata,

    "strategy":
        "extended_input",

    "max_sequence_length":
        E2_MAX_LENGTH
}

E3_METADATA = {

    **common_metadata,

    "strategy":
        "nonoverlapping_chunking",

    "max_sequence_length":
        E3_MAX_LENGTH,

    "content_tokens_per_chunk":
        E3_CONTENT_LENGTH,

    "chunk_overlap":
        0,

    "aggregation":
        "token_weighted_mean_of_raw_chunk_embeddings",

    "final_normalization":
        "L2"
}

E3_METADATA["encoding_implementation"] = "direct_bert_special_tokens_and_padding"

# ==================================================
# 7. Embedding validation function
# ==================================================

def validate_embeddings(
    array,
    name
):

    assert array.shape == (
        n_topic_documents,
        EMBEDDING_DIMENSION
    ), f"{name}: invalid shape"

    assert array.dtype == np.float32

    assert np.isfinite(array).all()

    norms = np.linalg.norm(
        array,
        axis=1
    )

    assert np.allclose(
        norms,
        1.0,
        atol=1e-4
    )

    print(f"\n[{name} validation]")

    print("Shape:", array.shape)
    print("Data type:", array.dtype)
    print(f"Mean L2 norm: {norms.mean():.6f}")

    print(
        f"Memory: "
        f"{array.nbytes / 1024**2:.2f} MB"
    )

    return norms


# ==================================================
# 8. Cache loading and saving functions
# ==================================================

def load_embedding_cache(
    array_path,
    metadata_path,
    expected_metadata,
    force_recompute=False
):

    if force_recompute:
        return None

    if not array_path.exists():
        return None

    if not metadata_path.exists():
        return None

    try:

        with open(
            metadata_path,
            "r",
            encoding="utf-8"
        ) as f:

            saved_metadata = json.load(f)

        if not all(
            saved_metadata.get(key) == value
            for key, value in
            expected_metadata.items()
        ):

            return None

        array = np.load(
            array_path,
            allow_pickle=False
        )

        validate_embeddings(
            array,
            array_path.stem
        )

        return array

    except (
        OSError,
        ValueError,
        AssertionError,
        KeyError,
        TypeError
    ) as error:

        print(
            f"Cache validation failed: {error}"
        )

        return None


def save_embedding_cache(
    array,
    array_path,
    metadata_path,
    metadata
):

    temporary_array_path = (
        array_path.with_suffix(".tmp.npy")
    )

    temporary_metadata_path = (
        metadata_path.with_suffix(".tmp.json")
    )

    np.save(
        temporary_array_path,
        array,
        allow_pickle=False
    )

    with open(
        temporary_metadata_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metadata,
            f,
            indent=4,
            ensure_ascii=False
        )

    if metadata_path.exists():
        metadata_path.unlink()

    os.replace(
        temporary_array_path,
        array_path
    )

    os.replace(
        temporary_metadata_path,
        metadata_path
    )

    print(
        f"Saved: {array_path.name}"
    )


# ==================================================
# 9. E2 — Extended input embedding
# ==================================================

print("\n" + "=" * 75)
print("E2. EXTENDED INPUT EMBEDDING (512 TOKENS)")
print("=" * 75)

embedding_model.max_seq_length = E2_MAX_LENGTH

embeddings_E2 = load_embedding_cache(
    E2_PATH,
    E2_METADATA_PATH,
    E2_METADATA,
    force_recompute=FORCE_RECOMPUTE_E2
)

E2_start_time = time.perf_counter()

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

E2_current_batch = E2_BATCH_SIZE

if embeddings_E2 is None:

    E2_source = "Generated on GPU"

    embeddings_E2 = np.empty(
        (
            n_topic_documents,
            EMBEDDING_DIMENSION
        ),
        dtype=np.float32
    )

    start_index = 0

    with tqdm(
        total=n_topic_documents,
        desc="E2: 512-token embedding",
        unit="docs",
        dynamic_ncols=True
    ) as progress_bar:

        while start_index < n_topic_documents:

            end_index = min(
                start_index + E2_current_batch,
                n_topic_documents
            )

            oom_detected = False

            try:

                with torch.inference_mode():

                    batch_embeddings = (
                        embedding_model.encode(
                            docs[start_index:end_index],
                            batch_size=E2_current_batch,
                            device=DEVICE,
                            convert_to_numpy=True,
                            normalize_embeddings=True,
                            show_progress_bar=False
                        )
                    )

            except torch.cuda.OutOfMemoryError:

                oom_detected = True

            if oom_detected:

                gc.collect()
                torch.cuda.empty_cache()

                if E2_current_batch <= MIN_BATCH_SIZE:

                    raise RuntimeError(
                        "E2 GPU memory insufficient."
                    )

                E2_current_batch = max(
                    MIN_BATCH_SIZE,
                    E2_current_batch // 2
                )

                tqdm.write(
                    f"E2 batch size reduced to "
                    f"{E2_current_batch}"
                )

                continue

            embeddings_E2[
                start_index:end_index
            ] = np.asarray(
                batch_embeddings,
                dtype=np.float32
            )

            progress_bar.update(
                end_index - start_index
            )

            start_index = end_index

            del batch_embeddings

            progress_bar.set_postfix(
                batch=E2_current_batch,
                memory=(
                    f"{torch.cuda.memory_reserved() / 1024**3:.2f} GB"
                ),
                refresh=False
            )

    torch.cuda.synchronize()

    validate_embeddings(
        embeddings_E2,
        "E2"
    )

    save_embedding_cache(
        embeddings_E2,
        E2_PATH,
        E2_METADATA_PATH,
        E2_METADATA
    )

else:

    E2_source = "Cached"

    print("Valid E2 cache loaded.")

E2_elapsed_seconds = (
    time.perf_counter() - E2_start_time
)

E2_peak_memory = (
    torch.cuda.max_memory_allocated()
    / 1024**3
)

print(
    f"E2 elapsed time: "
    f"{E2_elapsed_seconds / 60:.2f} min"
)

gc.collect()
torch.cuda.empty_cache()

# ==================================================
# 10. E3 — Full-input chunk-based embedding
# ==================================================

print("\n" + "=" * 75)
print("E3. FULL-INPUT CHUNK-BASED EMBEDDING")
print("=" * 75)

embedding_model.max_seq_length = E3_MAX_LENGTH

embeddings_E3 = load_embedding_cache(
    E3_PATH,
    E3_METADATA_PATH,
    E3_METADATA,
    force_recompute=FORCE_RECOMPUTE_E3
)

# ==================================================
# 11. Direct token-based chunk embedding function
# ==================================================

# Token IDs are passed directly to the model.
#
# This avoids decoding and re-tokenizing chunks,
# which could change token boundaries.
#
# Chunk embeddings are pooled using the original
# SentenceTransformer model.
#
# The document-level vector is normalized only
# after token-weighted aggregation.

def encode_token_chunks(chunk_token_ids):

    sequences = [

        [CLS_TOKEN_ID]
        + list(token_ids)
        + [SEP_TOKEN_ID]

        for token_ids in chunk_token_ids
    ]

    max_length = max(
        len(sequence)
        for sequence in sequences
    )

    assert max_length <= E3_MAX_LENGTH

    batch_size = len(sequences)

    input_ids = torch.full(

        (batch_size, max_length),

        fill_value=PAD_TOKEN_ID,

        dtype=torch.long
    )

    attention_mask = torch.zeros(

        (batch_size, max_length),

        dtype=torch.long
    )

    for i, sequence in enumerate(sequences):

        sequence_length = len(sequence)

        input_ids[i, :sequence_length] = (
            torch.tensor(
                sequence,
                dtype=torch.long
            )
        )

        attention_mask[i, :sequence_length] = 1

    batch_features = {

        "input_ids":
            input_ids.to(DEVICE),

        "attention_mask":
            attention_mask.to(DEVICE)
    }

    # MiniLM uses a BERT-based architecture
    if "token_type_ids" in tokenizer.model_input_names:

        batch_features["token_type_ids"] = (
            torch.zeros_like(
                batch_features["input_ids"]
            )
        )

    with torch.inference_mode():

        output_features = batch_features

        # Skip final normalization before
        # document-level weighted aggregation.

        for module in embedding_model.children():

            if module.__class__.__name__ == "Normalize":
                continue

            output_features = module(
                output_features
            )

        chunk_embeddings = (
            output_features["sentence_embedding"]
        )

    assert chunk_embeddings.device.type == "cuda"

    return (

        chunk_embeddings
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )


# ==================================================
# 11-B. Validate direct token encoding
# ==================================================

test_token_ids = tokenizer(

    docs[:4],

    add_special_tokens=False,

    truncation=False,

    padding=False,

    return_attention_mask=False

)["input_ids"]

test_chunks = [

    token_ids[:E3_CONTENT_LENGTH]

    for token_ids in test_token_ids
]

test_embeddings = encode_token_chunks(
    test_chunks
)

assert test_embeddings.shape == (
    len(test_chunks),
    EMBEDDING_DIMENSION
)

assert np.isfinite(
    test_embeddings
).all()

# Compare direct token encoding with standard encoding

test_norms = np.linalg.norm(
    test_embeddings,
    axis=1,
    keepdims=True
)

test_embeddings_normalized = (
    test_embeddings / test_norms
)

reference_embeddings = embedding_model.encode(

    docs[:4],

    batch_size=4,

    device=DEVICE,

    convert_to_numpy=True,

    normalize_embeddings=True,

    show_progress_bar=False
)

test_cosine_similarity = np.einsum(

    "ij,ij->i",

    test_embeddings_normalized,

    reference_embeddings
)

print("\n[Corrected encoding test]")

print("Test shape:", test_embeddings.shape)

print(
    "Cosine similarity with standard encoding:",
    test_cosine_similarity
)

assert np.allclose(

    test_cosine_similarity,

    1.0,

    atol=1e-4

), "Direct token encoding differs from standard encoding."

print("Encoding validation passed.")

del test_embeddings
del test_embeddings_normalized
del reference_embeddings

gc.collect()
torch.cuda.empty_cache()

# ==================================================
# 12. Generate E3 embeddings
# ==================================================

E3_start_time = time.perf_counter()

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

E3_current_batch = E3_BATCH_SIZE

if embeddings_E3 is not None:

    if not E3_CHUNK_QC_PATH.exists():

        print(
            "E3 chunk diagnostics missing. "
            "Regenerating E3."
        )

        embeddings_E3 = None

    else:

        df_e3_chunk_qc = pd.read_csv(
            E3_CHUNK_QC_PATH,
            dtype={"Document_ID": str}
        )

        if (
            df_e3_chunk_qc["Document_ID"].tolist()
            != doc_ids
        ):

            print(
                "E3 chunk diagnostics mismatch. "
                "Regenerating E3."
            )

            embeddings_E3 = None

if embeddings_E3 is None:

    E3_source = "Generated on GPU"

    embeddings_E3 = np.zeros(
        (
            n_topic_documents,
            EMBEDDING_DIMENSION
        ),
        dtype=np.float32
    )

    document_chunk_counts = np.zeros(
        n_topic_documents,
        dtype=np.int32
    )

    document_content_tokens = np.zeros(
        n_topic_documents,
        dtype=np.int32
    )

    document_processed_tokens = np.zeros(
        n_topic_documents,
        dtype=np.int32
    )

    with tqdm(
        total=n_topic_documents,
        desc="E3: Full-input chunking",
        unit="docs",
        dynamic_ncols=True
    ) as progress_bar:

        for block_start in range(
            0,
            n_topic_documents,
            DOCUMENT_BLOCK_SIZE
        ):

            block_end = min(
                block_start + DOCUMENT_BLOCK_SIZE,
                n_topic_documents
            )

            block_docs = docs[
                block_start:block_end
            ]

            # Tokenize without special tokens
            # and without truncation.

            encoded = tokenizer(
                block_docs,
                add_special_tokens=False,
                truncation=False,
                padding=False,
                return_attention_mask=False,
                verbose=False
            )

            block_token_ids = encoded["input_ids"]

            chunk_token_ids = []
            chunk_document_indices = []
            chunk_weights = []

            # --------------------------------------
            # Split documents into nonoverlapping
            # chunks of at most 254 content tokens.
            # --------------------------------------

            for local_index, token_ids in enumerate(
                block_token_ids
            ):

                global_index = (
                    block_start + local_index
                )

                n_content_tokens = len(
                    token_ids
                )

                if n_content_tokens == 0:

                    raise ValueError(
                        f"Empty token sequence: "
                        f"{doc_ids[global_index]}"
                    )

                document_content_tokens[
                    global_index
                ] = n_content_tokens

                chunks = [

                    token_ids[
                        start:start + E3_CONTENT_LENGTH
                    ]

                    for start in range(
                        0,
                        n_content_tokens,
                        E3_CONTENT_LENGTH
                    )
                ]

                document_chunk_counts[
                    global_index
                ] = len(chunks)

                for chunk in chunks:

                    chunk_token_ids.append(
                        chunk
                    )

                    chunk_document_indices.append(
                        global_index
                    )

                    chunk_weights.append(
                        len(chunk)
                    )

            chunk_document_indices = np.asarray(
                chunk_document_indices,
                dtype=np.int64
            )

            chunk_weights = np.asarray(
                chunk_weights,
                dtype=np.float32
            )

            # --------------------------------------
            # GPU embedding of chunks
            # --------------------------------------

            chunk_start = 0

            n_block_chunks = len(
                chunk_token_ids
            )

            while chunk_start < n_block_chunks:

                chunk_end = min(
                    chunk_start + E3_current_batch,
                    n_block_chunks
                )

                oom_detected = False

                try:

                    batch_chunk_embeddings = (
                        encode_token_chunks(
                            chunk_token_ids[
                                chunk_start:chunk_end
                            ]
                        )
                    )

                except torch.cuda.OutOfMemoryError:

                    oom_detected = True

                if oom_detected:

                    gc.collect()
                    torch.cuda.empty_cache()

                    if (
                        E3_current_batch
                        <= MIN_BATCH_SIZE
                    ):

                        raise RuntimeError(
                            "E3 GPU memory insufficient."
                        )

                    E3_current_batch = max(
                        MIN_BATCH_SIZE,
                        E3_current_batch // 2
                    )

                    tqdm.write(
                        f"E3 batch size reduced to "
                        f"{E3_current_batch}"
                    )

                    continue

                batch_indices = (
                    chunk_document_indices[
                        chunk_start:chunk_end
                    ]
                )

                batch_weights = (
                    chunk_weights[
                        chunk_start:chunk_end
                    ]
                )

                # Token-weighted aggregation
                np.add.at(
                    embeddings_E3,
                    batch_indices,
                    (
                        batch_chunk_embeddings
                        * batch_weights[:, None]
                    )
                )

                np.add.at(
                    document_processed_tokens,
                    batch_indices,
                    batch_weights.astype(np.int32)
                )

                chunk_start = chunk_end

                del batch_chunk_embeddings

            progress_bar.update(
                block_end - block_start
            )

            progress_bar.set_postfix(
                batch=E3_current_batch,
                chunks=int(
                    document_chunk_counts[
                        :block_end
                    ].sum()
                ),
                refresh=False
            )

    # ----------------------------------------------
    # Verify complete content-token coverage
    # ----------------------------------------------

    assert np.array_equal(
        document_content_tokens,
        document_processed_tokens
    )

    assert np.all(
        document_content_tokens > 0
    )

    assert np.all(
        document_chunk_counts >= 1
    )

    # Weighted mean
    embeddings_E3 /= (
        document_processed_tokens[:, None]
    )

    # Final document-level L2 normalization
    E3_norms = np.linalg.norm(
        embeddings_E3,
        axis=1,
        keepdims=True
    )

    assert np.all(
        E3_norms > 0
    )

    embeddings_E3 /= E3_norms

    embeddings_E3 = embeddings_E3.astype(
        np.float32
    )

    torch.cuda.synchronize()

    validate_embeddings(
        embeddings_E3,
        "E3"
    )

    # ----------------------------------------------
    # Save document-level chunk diagnostics
    # ----------------------------------------------

    df_e3_chunk_qc = pd.DataFrame({

        "Document_ID":
            doc_ids,

        "Year":
            years,

        "Journal":
            df_topic["Journal"].to_numpy(),

        "Content_tokens":
            document_content_tokens,

        "Processed_content_tokens":
            document_processed_tokens,

        "Number_of_chunks":
            document_chunk_counts,

        "Token_coverage_percent":
            (
                document_processed_tokens
                / document_content_tokens
                * 100
            )
    })

    df_e3_chunk_qc.to_csv(
        E3_CHUNK_QC_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    save_embedding_cache(
        embeddings_E3,
        E3_PATH,
        E3_METADATA_PATH,
        E3_METADATA
    )

else:

    E3_source = "Cached"

    print("Valid E3 cache loaded.")

E3_elapsed_seconds = (
    time.perf_counter() - E3_start_time
)

E3_peak_memory = (
    torch.cuda.max_memory_allocated()
    / 1024**3
)

print(
    f"E3 elapsed time: "
    f"{E3_elapsed_seconds / 60:.2f} min"
)

# ==================================================
# 13. Validate E3 token coverage
# ==================================================

assert (
    df_e3_chunk_qc["Document_ID"].tolist()
    == doc_ids
)

assert (
    df_e3_chunk_qc["Content_tokens"] > 0
).all()

assert (
    df_e3_chunk_qc["Number_of_chunks"] >= 1
).all()

assert np.array_equal(
    df_e3_chunk_qc["Content_tokens"].to_numpy(),
    df_e3_chunk_qc["Processed_content_tokens"].to_numpy()
)

assert np.allclose(
    df_e3_chunk_qc["Token_coverage_percent"],
    100.0
)

document_content_tokens = (
    df_e3_chunk_qc["Content_tokens"]
    .to_numpy(dtype=np.int32)
)

document_chunk_counts = (
    df_e3_chunk_qc["Number_of_chunks"]
    .to_numpy(dtype=np.int32)
)

# ==================================================
# 14. Compare token coverage
# ==================================================

E1_content_limit = (
    E1_MAX_LENGTH - N_SPECIAL_TOKENS
)

E2_content_limit = (
    E2_MAX_LENGTH - N_SPECIAL_TOKENS
)

E1_retained_tokens = np.minimum(
    document_content_tokens,
    E1_content_limit
)

E2_retained_tokens = np.minimum(
    document_content_tokens,
    E2_content_limit
)

E3_retained_tokens = (
    document_content_tokens.copy()
)

E1_coverage = (
    E1_retained_tokens
    / document_content_tokens
    * 100
)

E2_coverage = (
    E2_retained_tokens
    / document_content_tokens
    * 100
)

E3_coverage = (
    E3_retained_tokens
    / document_content_tokens
    * 100
)

E1_truncation_ratio = (
    document_content_tokens > E1_content_limit
).mean() * 100

E2_truncation_ratio = (
    document_content_tokens > E2_content_limit
).mean() * 100

E3_truncation_ratio = 0.0

# ==================================================
# 15. Token coverage comparison table
# ==================================================

df_embedding_strategy_comparison = pd.DataFrame({

    "Model": [
        "E1",
        "E2",
        "E3"
    ],

    "Strategy": [
        "Conventional truncation",
        "Extended input",
        "Full-input chunking"
    ],

    "Maximum_sequence_length": [
        E1_MAX_LENGTH,
        E2_MAX_LENGTH,
        E3_MAX_LENGTH
    ],

    "Embedding_dimension": [
        EMBEDDING_DIMENSION
    ] * 3,

    "Documents": [
        n_topic_documents
    ] * 3,

    "Documents_truncated_percent": [
        E1_truncation_ratio,
        E2_truncation_ratio,
        E3_truncation_ratio
    ],

    "Mean_document_token_coverage_percent": [
        E1_coverage.mean(),
        E2_coverage.mean(),
        E3_coverage.mean()
    ],

    "Corpus_token_coverage_percent": [

        E1_retained_tokens.sum()
        / document_content_tokens.sum()
        * 100,

        E2_retained_tokens.sum()
        / document_content_tokens.sum()
        * 100,

        100.0
    ],

    "Mean_sequences_per_document": [
        1.0,
        1.0,
        document_chunk_counts.mean()
    ],

    "Total_sequences": [
        n_topic_documents,
        n_topic_documents,
        document_chunk_counts.sum()
    ]
})

print("\n" + "=" * 75)
print("EMBEDDING STRATEGY COMPARISON")
print("=" * 75)

display(
    df_embedding_strategy_comparison.round(3)
)

# ==================================================
# 16. Chunk distribution
# ==================================================

df_chunk_distribution = (

    pd.Series(
        document_chunk_counts,
        name="Number_of_chunks"
    )

    .value_counts()

    .sort_index()

    .rename("Documents")

    .reset_index()
)

df_chunk_distribution["Percentage"] = (

    df_chunk_distribution["Documents"]

    / n_topic_documents

    * 100
)

print("\n[E3 chunk distribution]")

display(
    df_chunk_distribution.round(3)
)

print(
    f"Total chunks: "
    f"{document_chunk_counts.sum():,}"
)

print(
    f"Mean chunks per document: "
    f"{document_chunk_counts.mean():.3f}"
)

print(
    f"Maximum chunks per document: "
    f"{document_chunk_counts.max():,}"
)

# ==================================================
# 17. Paired embedding cosine similarities
# ==================================================

# Compare different embeddings of the same document.
# All vectors are L2-normalized.

cosine_E1_E2 = np.einsum(
    "ij,ij->i",
    embeddings_E1,
    embeddings_E2
)

cosine_E1_E3 = np.einsum(
    "ij,ij->i",
    embeddings_E1,
    embeddings_E3
)

cosine_E2_E3 = np.einsum(
    "ij,ij->i",
    embeddings_E2,
    embeddings_E3
)

cosine_E1_E2 = np.clip(
    cosine_E1_E2,
    -1.0,
    1.0
)

cosine_E1_E3 = np.clip(
    cosine_E1_E3,
    -1.0,
    1.0
)

cosine_E2_E3 = np.clip(
    cosine_E2_E3,
    -1.0,
    1.0
)

similarity_records = []

for pair_name, similarities in [

    ("E1 vs E2", cosine_E1_E2),

    ("E1 vs E3", cosine_E1_E3),

    ("E2 vs E3", cosine_E2_E3)
]:

    similarity_records.append({

        "Comparison":
            pair_name,

        "Mean":
            similarities.mean(),

        "Median":
            np.median(similarities),

        "SD":
            similarities.std(),

        "Minimum":
            similarities.min(),

        "5th_percentile":
            np.percentile(
                similarities, 5
            ),

        "95th_percentile":
            np.percentile(
                similarities, 95
            ),

        "Maximum":
            similarities.max()
    })

df_embedding_similarity_comparison = pd.DataFrame(
    similarity_records
)

print("\n[Paired document embedding similarity]")

display(
    df_embedding_similarity_comparison.round(4)
)

# ==================================================
# 18. Document-level strategy comparison
# ==================================================

df_embedding_document_comparison = pd.DataFrame({

    "Document_ID":
        doc_ids,

    "Year":
        years,

    "Journal":
        df_topic["Journal"].to_numpy(),

    "Content_tokens":
        document_content_tokens,

    "E1_token_coverage":
        E1_coverage,

    "E2_token_coverage":
        E2_coverage,

    "E3_token_coverage":
        E3_coverage,

    "E3_number_of_chunks":
        document_chunk_counts,

    "Cosine_E1_E2":
        cosine_E1_E2,

    "Cosine_E1_E3":
        cosine_E1_E3,

    "Cosine_E2_E3":
        cosine_E2_E3
})

# ==================================================
# 19. Similarity by document length
# ==================================================

df_embedding_document_comparison[
    "Token_length_group"
] = pd.cut(

    df_embedding_document_comparison[
        "Content_tokens"
    ],

    bins=[
        0,
        E1_content_limit,
        E2_content_limit,
        750,
        1000,
        np.inf
    ],

    labels=[
        f"1-{E1_content_limit}",
        f"{E1_content_limit + 1}-{E2_content_limit}",
        f"{E2_content_limit + 1}-750",
        "751-1000",
        ">1000"
    ],

    include_lowest=True
)

df_embedding_length_comparison = (

    df_embedding_document_comparison

    .groupby(
        "Token_length_group",
        observed=True
    )

    .agg(

        Documents=(
            "Document_ID",
            "count"
        ),

        Mean_E1_coverage=(
            "E1_token_coverage",
            "mean"
        ),

        Mean_E2_coverage=(
            "E2_token_coverage",
            "mean"
        ),

        Mean_E3_coverage=(
            "E3_token_coverage",
            "mean"
        ),

        Mean_cosine_E1_E2=(
            "Cosine_E1_E2",
            "mean"
        ),

        Mean_cosine_E1_E3=(
            "Cosine_E1_E3",
            "mean"
        ),

        Mean_cosine_E2_E3=(
            "Cosine_E2_E3",
            "mean"
        )
    )

    .reset_index()
)

print("\n[Embedding comparison by document length]")

display(
    df_embedding_length_comparison.round(4)
)

# ==================================================
# 20. Annual and journal-level comparisons
# ==================================================

def summarize_embedding_strategy(
    dataset,
    group_column
):

    return (

        dataset

        .groupby(group_column)

        .agg(

            Documents=(
                "Document_ID",
                "count"
            ),

            Mean_content_tokens=(
                "Content_tokens",
                "mean"
            ),

            Mean_E1_coverage=(
                "E1_token_coverage",
                "mean"
            ),

            Mean_E2_coverage=(
                "E2_token_coverage",
                "mean"
            ),

            Mean_E3_coverage=(
                "E3_token_coverage",
                "mean"
            ),

            Mean_E3_chunks=(
                "E3_number_of_chunks",
                "mean"
            ),

            Mean_cosine_E1_E2=(
                "Cosine_E1_E2",
                "mean"
            ),

            Mean_cosine_E1_E3=(
                "Cosine_E1_E3",
                "mean"
            ),

            Mean_cosine_E2_E3=(
                "Cosine_E2_E3",
                "mean"
            )
        )

        .reset_index()
    )


df_embedding_annual_comparison = (
    summarize_embedding_strategy(
        df_embedding_document_comparison,
        "Year"
    )
)

df_embedding_journal_comparison = (
    summarize_embedding_strategy(
        df_embedding_document_comparison,
        "Journal"
    )
)

print("\n[Annual embedding comparison]")

display(
    df_embedding_annual_comparison.round(4)
)

print("\n[Journal-level embedding comparison]")

display(
    df_embedding_journal_comparison.round(4)
)

# ==================================================
# 21. Visualize token coverage
# ==================================================

import matplotlib.pyplot as plt

plt.rcParams.update({

    "font.family": "Arial",

    "font.size": 11,

    "axes.labelsize": 14,

    "axes.labelweight": "bold",

    "axes.linewidth": 1.0,

    "figure.dpi": 150,

    "axes.unicode_minus": False
})

strategy_colors = [
    "#B1B1B1",
    "#79A9D1",
    "#91BE8B"
]

strategy_labels = [
    "E1\n256 tokens",
    "E2\n512 tokens",
    "E3\nChunking"
]

coverage_values = [
    E1_coverage.mean(),
    E2_coverage.mean(),
    E3_coverage.mean()
]

fig, ax = plt.subplots(
    figsize=(5.5, 4)
)

bars = ax.bar(
    strategy_labels,
    coverage_values,
    color=strategy_colors,
    edgecolor="black",
    linewidth=0.8,
    width=0.60
)

for bar, value in zip(
    bars,
    coverage_values
):

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 2,
        f"{value:.1f}%",
        ha="center",
        va="bottom",
        fontsize=11
    )

ax.set_ylabel(
    "Mean token coverage (%)"
)

ax.set_ylim(0, 110)

ax.set_yticks(
    np.arange(0, 101, 20)
)

ax.tick_params(
    axis="both",
    labelsize=11,
    direction="out"
)

ax.grid(False)
ax.minorticks_off()

for spine in ax.spines.values():
    spine.set_visible(True)
    spine.set_linewidth(1.0)

plt.tight_layout()

# No figure saving
plt.show()

# ==================================================
# 22. Visualize paired embedding similarities
# ==================================================

fig, ax = plt.subplots(
    figsize=(5.5, 4)
)

boxplot = ax.boxplot(

    [
        cosine_E1_E2,
        cosine_E1_E3,
        cosine_E2_E3
    ],

    patch_artist=True,

    widths=0.55,

    showfliers=False,

    medianprops={
        "color": "black",
        "linewidth": 1.2
    },

    boxprops={
        "linewidth": 1.0
    },

    whiskerprops={
        "linewidth": 1.0
    },

    capprops={
        "linewidth": 1.0
    }
)

for patch, color in zip(
    boxplot["boxes"],
    strategy_colors
):

    patch.set_facecolor(color)
    patch.set_alpha(0.85)

ax.set_xticks([1, 2, 3])

ax.set_xticklabels([
    "E1 vs E2",
    "E1 vs E3",
    "E2 vs E3"
])

ax.set_ylabel(
    "Cosine similarity"
)

ax.set_ylim(-1, 1.05)

ax.set_yticks(
    np.arange(-1, 1.01, 0.5)
)

ax.tick_params(
    axis="both",
    labelsize=11,
    direction="out"
)

ax.grid(False)
ax.minorticks_off()

for spine in ax.spines.values():
    spine.set_visible(True)
    spine.set_linewidth(1.0)

plt.tight_layout()

# No figure saving
plt.show()

# ==================================================
# 23. Computing performance
# ==================================================

df_embedding_computing_performance = pd.DataFrame({

    "Model": [
        "E2",
        "E3"
    ],

    "Device": [
        DEVICE,
        DEVICE
    ],

    "Source": [
        E2_source,
        E3_source
    ],

    "Elapsed_minutes": [
        E2_elapsed_seconds / 60,
        E3_elapsed_seconds / 60
    ],

    "Peak_GPU_allocated_GB": [
        E2_peak_memory,
        E3_peak_memory
    ],

    "Final_batch_size": [
        E2_current_batch
        if E2_source != "Cached"
        else np.nan,

        E3_current_batch
        if E3_source != "Cached"
        else np.nan
    ],

    "Embedding_memory_MB": [
        embeddings_E2.nbytes / 1024**2,
        embeddings_E3.nbytes / 1024**2
    ]
})

print("\n[Computing performance]")

display(
    df_embedding_computing_performance.round(3)
)

# ==================================================
# 24. Prepare embedding candidates for Cell 16-B
# ==================================================

embedding_candidates = {

    "E1": embeddings_E1,

    "E2": embeddings_E2,

    "E3": embeddings_E3
}

embedding_strategy_names = {

    "E1":
        "MiniLM-256",

    "E2":
        "MiniLM-512",

    "E3":
        "MiniLM-Chunked"
}

for model_id, array in (
    embedding_candidates.items()
):

    validate_embeddings(
        array,
        model_id
    )

# Verify all embedding matrices have
# identical document order and dimensions.

assert (
    embeddings_E1.shape
    == embeddings_E2.shape
    == embeddings_E3.shape
)

assert len(doc_ids) == (
    embeddings_E1.shape[0]
)

assert np.allclose(
    E3_coverage,
    100.0
)

# ==================================================
# 25. Export numerical results
# ==================================================

embedding_strategy_tables = {

    "Embedding_Strategy_Comparison.csv":
        df_embedding_strategy_comparison,

    "Embedding_Chunk_Distribution.csv":
        df_chunk_distribution,

    "Embedding_Paired_Similarity.csv":
        df_embedding_similarity_comparison,

    "Embedding_Length_Comparison.csv":
        df_embedding_length_comparison,

    "Embedding_Annual_Comparison.csv":
        df_embedding_annual_comparison,

    "Embedding_Journal_Comparison.csv":
        df_embedding_journal_comparison,

    "Embedding_Computing_Performance.csv":
        df_embedding_computing_performance
}

for filename, table in (
    embedding_strategy_tables.items()
):

    table.to_csv(
        TABLE_DIR / filename,
        index=False,
        encoding="utf-8-sig"
    )

df_embedding_document_comparison.to_csv(

    EMBEDDING_DIR
    / "Embedding_Document_Strategy_Comparison.csv",

    index=False,

    encoding="utf-8-sig"
)

# ==================================================
# 26. Final report
# ==================================================

print("\n" + "=" * 75)
print("EMBEDDING STRATEGY GENERATION COMPLETED")
print("=" * 75)

print(
    f"Documents: {n_topic_documents:,}"
)

print(
    f"E1 shape: {embeddings_E1.shape}"
)

print(
    f"E2 shape: {embeddings_E2.shape}"
)

print(
    f"E3 shape: {embeddings_E3.shape}"
)

print("\n[Mean content-token coverage]")

print(
    f"E1 (256 tokens): "
    f"{E1_coverage.mean():.2f}%"
)

print(
    f"E2 (512 tokens): "
    f"{E2_coverage.mean():.2f}%"
)

print(
    f"E3 (Chunking)  : "
    f"{E3_coverage.mean():.2f}%"
)

print("\n[Documents with truncation]")

print(
    f"E1: {E1_truncation_ratio:.2f}%"
)

print(
    f"E2: {E2_truncation_ratio:.2f}%"
)

print(
    f"E3: {E3_truncation_ratio:.2f}%"
)

print("\n[Paired cosine similarity]")

print(
    f"E1 vs E2: "
    f"{cosine_E1_E2.mean():.4f}"
)

print(
    f"E1 vs E3: "
    f"{cosine_E1_E3.mean():.4f}"
)

print(
    f"E2 vs E3: "
    f"{cosine_E2_E3.mean():.4f}"
)

print("\n[Computing time]")

print(
    f"E2: {E2_elapsed_seconds / 60:.2f} min"
)

print(
    f"E3: {E3_elapsed_seconds / 60:.2f} min"
)

total_embedding_memory = sum(

    array.nbytes

    for array in
    embedding_candidates.values()
)

print(
    f"\nTotal embedding memory: "
    f"{total_embedding_memory / 1024**2:.2f} MB"
)

print("=" * 75)

# Restore original model sequence length.
# Final strategy will be selected in Cell 16-B.

embedding_model.max_seq_length = E1_MAX_LENGTH

gc.collect()
torch.cuda.empty_cache()

print("\nAll embedding validation checks passed.")

print("E1, E2, and E3 are ready for comparison.")

print("Original E1 embeddings preserved.")

print("Figures displayed without saving.")

print("Cell 16-A completed successfully.")

# %% [markdown]
# ## 8. Stage I: embedding evaluation
# 
# Compare E1, E2 and E3 using the preserved quality, coverage and stability procedures. This study selected E2 / MiniLM-512.

# %%
# ==================================================
# Cell 16-B. Quantitative evaluation of
#            document embedding strategies
# ==================================================

import os
import gc
import json
import time
import random
import hashlib
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from itertools import combinations
from collections import Counter
from importlib.metadata import version

from tqdm.auto import tqdm
from IPython.display import display

from bertopic import BERTopic
from bertopic.vectorizers import ClassTfidfTransformer

from umap import UMAP
from hdbscan import HDBSCAN

from sklearn.feature_extraction.text import (
    CountVectorizer,
    ENGLISH_STOP_WORDS
)

from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score
)

from gensim.corpora import Dictionary
from gensim.models import CoherenceModel

# ==================================================
# 1. Analysis configuration
# ==================================================

RANDOM_STATE = 42

STABILITY_SEEDS = [
    42,
    123,
    2026
]

MODEL_IDS = [
    "E1",
    "E2",
    "E3"
]

UMAP_N_NEIGHBORS = 15
UMAP_N_COMPONENTS = 5
UMAP_MIN_DIST = 0.0
UMAP_METRIC = "cosine"

HDBSCAN_MIN_CLUSTER_SIZE = 300
HDBSCAN_MIN_SAMPLES = 10
HDBSCAN_METRIC = "euclidean"
HDBSCAN_SELECTION_METHOD = "eom"

TOP_N_WORDS = 10

VECTORIZER_MIN_DF = 5
VECTORIZER_MAX_DF = 0.95
VECTORIZER_NGRAM_RANGE = (1, 2)

SILHOUETTE_SAMPLE_SIZE = 5000

COHERENCE_WINDOW_SIZE = 110
COHERENCE_PROCESSES = 1

FORCE_RECOMPUTE_MODELS = False

RUN_STABILITY_ANALYSIS = True

# ==================================================
# 2. Random seed
# ==================================================

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

# ==================================================
# 3. Validate embedding candidates
# ==================================================

embedding_candidates = {
    "E1": embeddings_E1,
    "E2": embeddings_E2,
    "E3": embeddings_E3
}

embedding_strategy_names = {
    "E1": "MiniLM-256",
    "E2": "MiniLM-512",
    "E3": "MiniLM-Chunked"
}

n_topic_documents = len(docs)

assert len(doc_ids) == n_topic_documents
assert len(df_topic) == n_topic_documents

assert (
    df_topic["Document_ID"].astype(str).tolist()
    == doc_ids
)

print("=" * 75)
print("EMBEDDING STRATEGY EVALUATION")
print("=" * 75)

print(f"Documents: {n_topic_documents:,}")

for model_id, array in embedding_candidates.items():

    assert array.shape == (
        n_topic_documents,
        384
    )

    assert array.dtype == np.float32
    assert np.isfinite(array).all()

    assert np.allclose(
        np.linalg.norm(array, axis=1),
        1.0,
        atol=1e-4
    )

    print(
        f"{model_id}: "
        f"{embedding_strategy_names[model_id]} "
        f"{array.shape}"
    )

# ==================================================
# 4. Directory configuration
# ==================================================

EMBEDDING_EVALUATION_DIR = (
    MODEL_DIR / "Embedding_Evaluation"
)

EMBEDDING_EVALUATION_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TABLE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ==================================================
# 5. Stopword configuration
# ==================================================

# Apply exactly the same stopwords
# to all embedding candidates.

CORPUS_STOPWORDS = {
    "study",
    "studies",
    "result",
    "results",
    "method",
    "methods",
    "conclusion",
    "conclusions",
    "objective",
    "objectives",
    "background",
    "aim",
    "aims",
    "purpose",
    "investigate",
    "investigated",
    "evaluate",
    "evaluated",
    "evaluation",
    "determine",
    "determined",
    "show",
    "showed",
    "shown",
    "using",
    "used",
    "use",
    "based",
    "data",
    "analysis",
    "analyses",
    "significant",
    "significantly",
    "different",
    "difference",
    "differences",
    "group",
    "groups",
    "sample",
    "samples",
    "observed",
    "found",
    "compared",
    "comparison",
    "respectively",
    "present",
    "reported",
    "including",
    "associated",
    "effect",
    "effects",
    "level",
    "levels",
    "high",
    "higher",
    "low",
    "lower",
    "increase",
    "increased",
    "decrease",
    "decreased",
    "may",
    "could",
    "also",
    "however",
    "therefore",
    "thus",
    "copyright",
    "rights",
    "reserved",
    "elsevier",
    "springer",
    "wiley",
    "publisher"
}

CUSTOM_STOPWORDS = sorted(
    set(ENGLISH_STOP_WORDS)
    | CORPUS_STOPWORDS
)

print(
    f"\nTotal stopwords: "
    f"{len(CUSTOM_STOPWORDS)}"
)

with open(
    EMBEDDING_EVALUATION_DIR
    / "BERTopic_Stopwords.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        CUSTOM_STOPWORDS,
        f,
        indent=2,
        ensure_ascii=False
    )

# ==================================================
# 6. Shared model configuration
# ==================================================

model_config = {

    "umap_n_neighbors":
        UMAP_N_NEIGHBORS,

    "umap_n_components":
        UMAP_N_COMPONENTS,

    "umap_min_dist":
        UMAP_MIN_DIST,

    "umap_metric":
        UMAP_METRIC,

    "hdbscan_min_cluster_size":
        HDBSCAN_MIN_CLUSTER_SIZE,

    "hdbscan_min_samples":
        HDBSCAN_MIN_SAMPLES,

    "hdbscan_metric":
        HDBSCAN_METRIC,

    "hdbscan_selection_method":
        HDBSCAN_SELECTION_METHOD,

    "top_n_words":
        TOP_N_WORDS,

    "vectorizer_min_df":
        VECTORIZER_MIN_DF,

    "vectorizer_max_df":
        VECTORIZER_MAX_DF,

    "vectorizer_ngram_range":
        list(VECTORIZER_NGRAM_RANGE),

    "reduce_frequent_words":
        True,

    "stopwords":
        CUSTOM_STOPWORDS,

    "n_documents":
        n_topic_documents,

    "package_versions": {
        package: version(package)
        for package in [
            "bertopic",
            "umap-learn",
            "hdbscan",
            "scikit-learn",
            "numpy",
            "gensim"
        ]
    }
}

# ==================================================
# 7. Dataset and embedding fingerprints
# ==================================================

dataset_hasher = hashlib.sha256()

for document_id, text in zip(doc_ids, docs):

    for value in (document_id, text):

        encoded = value.encode("utf-8")

        dataset_hasher.update(
            len(encoded).to_bytes(8, "big")
        )

        dataset_hasher.update(encoded)

dataset_fingerprint = (
    dataset_hasher.hexdigest()
)

embedding_fingerprints = {}

for model_id, array in embedding_candidates.items():

    contiguous_array = np.ascontiguousarray(
        array
    )

    embedding_fingerprints[model_id] = (
        hashlib.sha256(
            memoryview(contiguous_array).cast("B")
        ).hexdigest()
    )

model_config["dataset_fingerprint"] = (
    dataset_fingerprint
)

# ==================================================
# 8. BERTopic model construction
# ==================================================

def create_bertopic_model(seed):

    umap_model = UMAP(

        n_neighbors=UMAP_N_NEIGHBORS,

        n_components=UMAP_N_COMPONENTS,

        min_dist=UMAP_MIN_DIST,

        metric=UMAP_METRIC,

        random_state=seed,

        low_memory=True,

        n_jobs=1
    )

    hdbscan_model = HDBSCAN(

        min_cluster_size=(
            HDBSCAN_MIN_CLUSTER_SIZE
        ),

        min_samples=HDBSCAN_MIN_SAMPLES,

        metric=HDBSCAN_METRIC,

        cluster_selection_method=(
            HDBSCAN_SELECTION_METHOD
        ),

        prediction_data=True,

        core_dist_n_jobs=-1
    )

    vectorizer_model = CountVectorizer(

        stop_words=CUSTOM_STOPWORDS,

        ngram_range=VECTORIZER_NGRAM_RANGE,

        min_df=VECTORIZER_MIN_DF,

        max_df=VECTORIZER_MAX_DF,

        lowercase=True
    )

    ctfidf_model = ClassTfidfTransformer(

        reduce_frequent_words=True
    )

    topic_model = BERTopic(

        embedding_model=None,

        umap_model=umap_model,

        hdbscan_model=hdbscan_model,

        vectorizer_model=vectorizer_model,

        ctfidf_model=ctfidf_model,

        top_n_words=TOP_N_WORDS,

        calculate_probabilities=False,

        nr_topics=None,

        verbose=True
    )

    return topic_model


# ==================================================
# 9. Model cache configuration
# ==================================================

def get_model_paths(model_id, seed):

    prefix = f"{model_id}_Seed_{seed}"

    return {

        "model":
            EMBEDDING_EVALUATION_DIR
            / f"{prefix}_Model.joblib",

        "labels":
            EMBEDDING_EVALUATION_DIR
            / f"{prefix}_Labels.npy",

        "metadata":
            EMBEDDING_EVALUATION_DIR
            / f"{prefix}_Metadata.json"
    }


def get_expected_metadata(model_id, seed):

    return {

        **model_config,

        "model_id":
            model_id,

        "embedding_strategy":
            embedding_strategy_names[model_id],

        "embedding_fingerprint":
            embedding_fingerprints[model_id],

        "random_state":
            seed
    }


# ==================================================
# 10. Fit or load BERTopic model
# ==================================================

def fit_or_load_bertopic(
    model_id,
    seed,
    retain_model=True
):

    paths = get_model_paths(
        model_id,
        seed
    )

    expected_metadata = (
        get_expected_metadata(
            model_id,
            seed
        )
    )

    cache_valid = False

    required_paths = [
        paths["labels"],
        paths["metadata"]
    ]

    if retain_model:

        required_paths.append(
            paths["model"]
        )

    if (
        not FORCE_RECOMPUTE_MODELS
        and all(
            path.exists()
            for path in required_paths
        )
    ):

        try:

            with open(
                paths["metadata"],
                "r",
                encoding="utf-8"
            ) as f:

                saved_metadata = json.load(f)

            cache_valid = (
                saved_metadata == expected_metadata
            )

            if cache_valid:

                labels = np.load(
                    paths["labels"],
                    allow_pickle=False
                )

                cache_valid = (
                    labels.shape
                    == (n_topic_documents,)
                    and np.issubdtype(
                        labels.dtype,
                        np.integer
                    )
                    and np.all(labels >= -1)
                )

        except (
            OSError,
            ValueError,
            KeyError,
            TypeError
        ):

            cache_valid = False

    if cache_valid:

        print(
            f"\nLoading cached model: "
            f"{model_id}, seed={seed}"
        )

        topic_model = None

        if retain_model:

            try:

                topic_model = joblib.load(
                    paths["model"]
                )

                assert np.array_equal(
                    np.asarray(topic_model.topics_),
                    labels
                )

            except Exception as error:

                print(
                    f"Model cache invalid: {error}"
                )

                cache_valid = False

        if cache_valid:

            return (
                topic_model,
                labels,
                "Cached",
                np.nan
            )

    print("\n" + "=" * 75)

    print(
        f"FITTING {model_id} — "
        f"{embedding_strategy_names[model_id]}"
    )

    print(f"Random seed: {seed}")

    print("=" * 75)

    start_time = time.perf_counter()

    random.seed(seed)
    np.random.seed(seed)

    topic_model = create_bertopic_model(
        seed
    )

    topics, _ = topic_model.fit_transform(

        docs,

        embeddings=(
            embedding_candidates[model_id]
        )
    )

    labels = np.asarray(
        topics,
        dtype=np.int32
    )

    assert len(labels) == n_topic_documents
    assert np.all(labels >= -1)

    elapsed_minutes = (
        time.perf_counter() - start_time
    ) / 60

    # Invalidate metadata before writing
    # a new cache.

    if paths["metadata"].exists():

        paths["metadata"].unlink()

    np.save(
        paths["labels"],
        labels,
        allow_pickle=False
    )

    if retain_model:

        joblib.dump(
            topic_model,
            paths["model"],
            compress=0
        )

    elif paths["model"].exists():

        paths["model"].unlink()

    with open(
        paths["metadata"],
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            expected_metadata,
            f,
            indent=2,
            ensure_ascii=False
        )

    print(
        f"\nModeling time: "
        f"{elapsed_minutes:.2f} min"
    )

    print(
        f"Topics: "
        f"{len(set(labels) - {-1})}"
    )

    print(
        f"Outlier ratio: "
        f"{np.mean(labels == -1) * 100:.2f}%"
    )

    if not retain_model:

        del topic_model
        topic_model = None

        gc.collect()

    return (
        topic_model,
        labels,
        "Generated",
        elapsed_minutes
    )


# ==================================================
# 11. Prepare shared coherence reference corpus
# ==================================================

# Use the same reference corpus for E1, E2, E3.
#
# Coherence is calculated using the original
# document texts, not topic-level concatenated
# documents.
#
# The analyzer generates the same unigrams
# and bigrams used in topic representations.

coherence_vectorizer = CountVectorizer(

    stop_words=CUSTOM_STOPWORDS,

    ngram_range=VECTORIZER_NGRAM_RANGE,

    lowercase=True
)

coherence_analyzer = (
    coherence_vectorizer.build_analyzer()
)

print("\nPreparing coherence reference corpus...")

coherence_texts = []

for document in tqdm(

    docs,

    desc="Tokenizing coherence corpus",

    total=n_topic_documents
):

    # Construct ordered unigram/bigram tokens.
    # This avoids placing all bigrams at the
    # end of each document.

    unigram_analyzer = (
        coherence_vectorizer.build_tokenizer()
    )

    preprocessor = (
        coherence_vectorizer.build_preprocessor()
    )

    tokens = [

        token

        for token in unigram_analyzer(
            preprocessor(document)
        )

        if token not in CUSTOM_STOPWORDS_SET
    ] if "CUSTOM_STOPWORDS_SET" in globals() else [

        token

        for token in unigram_analyzer(
            preprocessor(document)
        )

        if token not in CUSTOM_STOPWORDS
    ]

    ordered_tokens = []

    for i, token in enumerate(tokens):

        ordered_tokens.append(token)

        if i < len(tokens) - 1:

            ordered_tokens.append(
                token + " " + tokens[i + 1]
            )

    coherence_texts.append(
        ordered_tokens
    )

coherence_dictionary = Dictionary(
    coherence_texts
)

print(
    f"Coherence reference documents: "
    f"{len(coherence_texts):,}"
)

print(
    f"Coherence dictionary size: "
    f"{len(coherence_dictionary):,}"
)

# ==================================================
# 12. Common silhouette evaluation sample
# ==================================================

# Draw one common sample for all models.
# Exclude each model's outliers afterward.

rng = np.random.default_rng(
    RANDOM_STATE
)

silhouette_sample_indices = np.sort(

    rng.choice(

        n_topic_documents,

        size=min(
            SILHOUETTE_SAMPLE_SIZE,
            n_topic_documents
        ),

        replace=False
    )
)

print(
    f"\nCommon silhouette sample: "
    f"{len(silhouette_sample_indices):,}"
)

# ==================================================
# 13. Extract valid topics and representative words
# ==================================================

def extract_topic_words(topic_model):

    topic_word_lists = {}

    for topic_id in sorted(
        topic_model.get_topics()
    ):

        if topic_id == -1:
            continue

        topic_representation = (
            topic_model.get_topic(topic_id)
        )

        if not topic_representation:
            continue

        words = [

            word

            for word, score
            in topic_representation

            if word
            and word.strip()
            and score > 0
        ][:TOP_N_WORDS]

        if words:

            topic_word_lists[
                topic_id
            ] = words

    return topic_word_lists


# ==================================================
# 14. Topic coherence
# ==================================================

def calculate_topic_coherence(
    topic_word_lists
):

    valid_topics = []

    total_words = 0
    covered_words = 0

    for topic_id, words in (
        topic_word_lists.items()
    ):

        total_words += len(words)

        valid_words = [

            word

            for word in words

            if word in coherence_dictionary.token2id
        ]

        covered_words += len(
            valid_words
        )

        if len(valid_words) >= 2:

            valid_topics.append(
                valid_words
            )

    word_coverage = (

        covered_words
        / max(total_words, 1)
        * 100
    )

    if not valid_topics:

        return (
            np.nan,
            word_coverage,
            0
        )

    coherence_model = CoherenceModel(

        topics=valid_topics,

        texts=coherence_texts,

        dictionary=coherence_dictionary,

        coherence="c_v",

        window_size=COHERENCE_WINDOW_SIZE,

        processes=COHERENCE_PROCESSES
    )

    coherence_value = (
        coherence_model.get_coherence()
    )

    del coherence_model

    gc.collect()

    return (

        float(coherence_value),

        float(word_coverage),

        len(valid_topics)
    )


# ==================================================
# 15. Topic diversity
# ==================================================

def calculate_topic_diversity(
    topic_word_lists
):

    all_topic_words = [

        word

        for words in topic_word_lists.values()

        for word in words
    ]

    if not all_topic_words:

        return np.nan

    return (

        len(set(all_topic_words))

        / len(all_topic_words)
    )


# ==================================================
# 16. Silhouette score
# ==================================================

def calculate_embedding_silhouette(
    embedding_array,
    labels
):

    sampled_labels = labels[
        silhouette_sample_indices
    ]

    valid_mask = (
        sampled_labels != -1
    )

    valid_indices = (
        silhouette_sample_indices[
            valid_mask
        ]
    )

    valid_labels = labels[
        valid_indices
    ]

    n_valid_topics = len(
        np.unique(valid_labels)
    )

    if (

        n_valid_topics < 2

        or n_valid_topics >= len(valid_labels)
    ):

        return np.nan, len(valid_labels)

    score = silhouette_score(

        embedding_array[valid_indices],

        valid_labels,

        metric="cosine"
    )

    return (
        float(score),
        len(valid_labels)
    )


# ==================================================
# 17. Topic centroid similarity
# ==================================================

def calculate_intertopic_similarity(
    embedding_array,
    labels
):

    valid_topics = sorted(
        set(labels) - {-1}
    )

    if len(valid_topics) < 2:

        return (
            np.nan,
            np.nan,
            np.nan,
            None
        )

    centroids = []

    for topic_id in valid_topics:

        centroid = embedding_array[
            labels == topic_id
        ].mean(
            axis=0,
            dtype=np.float64
        )

        norm = np.linalg.norm(
            centroid
        )

        if norm == 0:

            raise ValueError(
                f"Zero-norm topic centroid: "
                f"{topic_id}"
            )

        centroid /= norm

        centroids.append(
            centroid
        )

    centroids = np.asarray(
        centroids
    )

    similarity_matrix = np.clip(

        centroids @ centroids.T,

        -1.0,

        1.0
    )

    upper_triangle = similarity_matrix[

        np.triu_indices(

            len(valid_topics),

            k=1
        )
    ]

    return (

        float(upper_triangle.mean()),

        float(np.median(upper_triangle)),

        float(upper_triangle.max()),

        similarity_matrix
    )


# ==================================================
# 18. Complete model evaluation
# ==================================================

def evaluate_topic_model(
    model_id,
    topic_model,
    labels,
    elapsed_minutes,
    source
):

    embedding_array = (
        embedding_candidates[model_id]
    )

    valid_topics = sorted(
        set(labels) - {-1}
    )

    n_topics = len(
        valid_topics
    )

    n_outliers = int(
        np.sum(labels == -1)
    )

    n_assigned = (
        len(labels) - n_outliers
    )

    topic_counts = np.asarray([

        np.sum(labels == topic_id)

        for topic_id in valid_topics

    ], dtype=float)

    if len(topic_counts) > 0:

        topic_size_cv = (

            topic_counts.std(ddof=0)

            / topic_counts.mean()
        )

    else:

        topic_size_cv = np.nan

    topic_word_lists = extract_topic_words(
        topic_model
    )

    # ----------------------------------------------
    # Topic coherence
    # ----------------------------------------------

    print("\nCalculating topic coherence...")

    coherence_cv, word_coverage, coherence_topics = (
        calculate_topic_coherence(
            topic_word_lists
        )
    )

    # ----------------------------------------------
    # Topic diversity
    # ----------------------------------------------

    topic_diversity = (
        calculate_topic_diversity(
            topic_word_lists
        )
    )

    # ----------------------------------------------
    # Silhouette score
    # ----------------------------------------------

    print("Calculating silhouette score...")

    silhouette, silhouette_n = (
        calculate_embedding_silhouette(

            embedding_array,

            labels
        )
    )

    # ----------------------------------------------
    # Inter-topic similarity
    # ----------------------------------------------

    print("Calculating inter-topic similarity...")

    (
        mean_similarity,
        median_similarity,
        max_similarity,
        similarity_matrix

    ) = calculate_intertopic_similarity(

        embedding_array,

        labels
    )

    # ----------------------------------------------
    # Save topic representations
    # ----------------------------------------------

    topic_records = []

    for topic_id in valid_topics:

        topic_records.append({

            "Topic":
                topic_id,

            "Documents":
                int(
                    np.sum(labels == topic_id)
                ),

            "Keywords":
                ", ".join(
                    topic_word_lists.get(
                        topic_id,
                        []
                    )
                )
        })

    df_topic_words = pd.DataFrame(
        topic_records
    )

    df_topic_words.to_csv(

        EMBEDDING_EVALUATION_DIR
        / f"{model_id}_Topic_Representations.csv",

        index=False,

        encoding="utf-8-sig"
    )

    if similarity_matrix is not None:

        pd.DataFrame(

            similarity_matrix,

            index=valid_topics,

            columns=valid_topics

        ).to_csv(

            EMBEDDING_EVALUATION_DIR
            / f"{model_id}_Topic_Similarity.csv",

            encoding="utf-8-sig"
        )

    return {

        "Model":
            model_id,

        "Strategy":
            embedding_strategy_names[model_id],

        "Documents":
            len(labels),

        "Number_of_topics":
            n_topics,

        "Assigned_documents":
            n_assigned,

        "Outlier_documents":
            n_outliers,

        "Outlier_ratio_percent":
            n_outliers / len(labels) * 100,

        "Topic_coherence_Cv":
            coherence_cv,

        "Coherence_word_coverage_percent":
            word_coverage,

        "Coherence_evaluated_topics":
            coherence_topics,

        "Topic_diversity":
            topic_diversity,

        "Silhouette_score":
            silhouette,

        "Silhouette_sample_documents":
            silhouette_n,

        "Topic_size_CV":
            topic_size_cv,

        "Mean_topic_size":
            topic_counts.mean()
            if len(topic_counts)
            else np.nan,

        "Median_topic_size":
            np.median(topic_counts)
            if len(topic_counts)
            else np.nan,

        "Minimum_topic_size":
            topic_counts.min()
            if len(topic_counts)
            else np.nan,

        "Maximum_topic_size":
            topic_counts.max()
            if len(topic_counts)
            else np.nan,

        "Mean_intertopic_similarity":
            mean_similarity,

        "Median_intertopic_similarity":
            median_similarity,

        "Maximum_intertopic_similarity":
            max_similarity,

        "Elapsed_minutes":
            elapsed_minutes,

        "Model_source":
            source
    }


# ==================================================
# 19. Fit and evaluate E1, E2, E3
# ==================================================

evaluation_records = []

embedding_topic_labels = {}

embedding_model_paths = {}

for model_id in MODEL_IDS:

    topic_model, labels, source, elapsed = (
        fit_or_load_bertopic(

            model_id,

            seed=RANDOM_STATE,

            retain_model=True
        )
    )

    evaluation_result = (
        evaluate_topic_model(

            model_id,

            topic_model,

            labels,

            elapsed,

            source
        )
    )

    evaluation_records.append(
        evaluation_result
    )

    embedding_topic_labels[model_id] = (
        labels.copy()
    )

    embedding_model_paths[model_id] = (

        get_model_paths(
            model_id,
            RANDOM_STATE
        )["model"]
    )

    # Save intermediate results
    pd.DataFrame(

        evaluation_records

    ).to_csv(

        TABLE_DIR
        / "Embedding_Evaluation_Intermediate.csv",

        index=False,

        encoding="utf-8-sig"
    )

    print(f"\n[{model_id} evaluation results]")

    display(

        pd.DataFrame(
            [evaluation_result]
        ).T
    )

    # Release model memory before next model
    del topic_model

    gc.collect()

df_embedding_evaluation = pd.DataFrame(
    evaluation_records
)

# ==================================================
# 20. Stability analysis
# ==================================================

stability_records = []

stability_summary_records = []

if RUN_STABILITY_ANALYSIS:

    for model_id in MODEL_IDS:

        print("\n" + "=" * 75)

        print(
            f"MODEL STABILITY ANALYSIS: "
            f"{model_id}"
        )

        print("=" * 75)

        seed_labels = {

            RANDOM_STATE:
                embedding_topic_labels[model_id]
        }

        for seed in STABILITY_SEEDS:

            if seed == RANDOM_STATE:
                continue

            _, labels, _, _ = (
                fit_or_load_bertopic(

                    model_id,

                    seed=seed,

                    retain_model=False
                )
            )

            seed_labels[seed] = (
                labels.copy()
            )

            gc.collect()

        # Compare all seed pairs
        model_ari_values = []
        model_assigned_ari_values = []
        model_common_coverage = []

        for seed_1, seed_2 in combinations(
            STABILITY_SEEDS,
            2
        ):

            labels_1 = seed_labels[
                seed_1
            ]

            labels_2 = seed_labels[
                seed_2
            ]

            # ARI including outlier labels
            ari_all = adjusted_rand_score(

                labels_1,

                labels_2
            )

            # ARI excluding documents assigned
            # to outliers by either model.

            common_assigned_mask = (

                (labels_1 != -1)

                & (labels_2 != -1)
            )

            common_assigned_n = int(
                common_assigned_mask.sum()
            )

            common_coverage = (

                common_assigned_n

                / n_topic_documents

                * 100
            )

            common_labels_1 = labels_1[
                common_assigned_mask
            ]

            common_labels_2 = labels_2[
                common_assigned_mask
            ]

            if (

                common_assigned_n > 1

                and len(
                    np.unique(common_labels_1)
                ) > 1

                and len(
                    np.unique(common_labels_2)
                ) > 1
            ):

                ari_assigned = (
                    adjusted_rand_score(

                        common_labels_1,

                        common_labels_2
                    )
                )

            else:

                ari_assigned = np.nan

            model_ari_values.append(
                ari_all
            )

            model_assigned_ari_values.append(
                ari_assigned
            )

            model_common_coverage.append(
                common_coverage
            )

            stability_records.append({

                "Model":
                    model_id,

                "Seed_1":
                    seed_1,

                "Seed_2":
                    seed_2,

                "ARI_all_documents":
                    ari_all,

                "ARI_common_assigned":
                    ari_assigned,

                "Common_assigned_documents":
                    common_assigned_n,

                "Common_assigned_percent":
                    common_coverage
            })

        stability_summary_records.append({

            "Model":
                model_id,

            "Stability_ARI_mean":
                np.mean(
                    model_ari_values
                ),

            "Stability_ARI_SD":
                np.std(
                    model_ari_values,
                    ddof=1
                ),

            "Stability_assigned_ARI_mean":
                np.nanmean(
                    model_assigned_ari_values
                ),

            "Stability_common_coverage_percent":
                np.mean(
                    model_common_coverage
                )
        })

        pd.DataFrame(

            stability_records

        ).to_csv(

            TABLE_DIR
            / "Embedding_Stability_Pairwise.csv",

            index=False,

            encoding="utf-8-sig"
        )

        del seed_labels

        gc.collect()

    df_embedding_stability = pd.DataFrame(
        stability_records
    )

    df_embedding_stability_summary = (
        pd.DataFrame(
            stability_summary_records
        )
    )

    df_embedding_evaluation = (
        df_embedding_evaluation.merge(

            df_embedding_stability_summary,

            on="Model",

            how="left",

            validate="one_to_one"
        )
    )

else:

    df_embedding_evaluation[
        "Stability_ARI_mean"
    ] = np.nan

    df_embedding_evaluation[
        "Stability_ARI_SD"
    ] = np.nan

    df_embedding_evaluation[
        "Stability_assigned_ARI_mean"
    ] = np.nan

    df_embedding_evaluation[
        "Stability_common_coverage_percent"
    ] = np.nan

# ==================================================
# 21. Add token coverage information
# ==================================================

df_token_coverage_comparison = pd.DataFrame({

    "Model": [
        "E1",
        "E2",
        "E3"
    ],

    "Token_coverage_percent": [

        E1_coverage.mean(),

        E2_coverage.mean(),

        E3_coverage.mean()
    ],

    "Truncated_documents_percent": [

        E1_truncation_ratio,

        E2_truncation_ratio,

        E3_truncation_ratio
    ]
})

df_embedding_evaluation = (
    df_embedding_evaluation.merge(

        df_token_coverage_comparison,

        on="Model",

        how="left",

        validate="one_to_one"
    )
)

# ==================================================
# 22. Compare topic assignments between strategies
# ==================================================

strategy_ari_records = []

for model_1, model_2 in combinations(
    MODEL_IDS,
    2
):

    labels_1 = embedding_topic_labels[
        model_1
    ]

    labels_2 = embedding_topic_labels[
        model_2
    ]

    ari_all = adjusted_rand_score(

        labels_1,

        labels_2
    )

    common_mask = (

        (labels_1 != -1)

        & (labels_2 != -1)
    )

    common_n = int(
        common_mask.sum()
    )

    if (

        common_n > 1

        and len(
            np.unique(labels_1[common_mask])
        ) > 1

        and len(
            np.unique(labels_2[common_mask])
        ) > 1
    ):

        ari_assigned = adjusted_rand_score(

            labels_1[common_mask],

            labels_2[common_mask]
        )

    else:

        ari_assigned = np.nan

    strategy_ari_records.append({

        "Comparison":
            f"{model_1} vs {model_2}",

        "ARI_all_documents":
            ari_all,

        "ARI_common_assigned":
            ari_assigned,

        "Common_assigned_documents":
            common_n,

        "Common_assigned_percent":
            common_n / n_topic_documents * 100
    })

df_embedding_strategy_ari = pd.DataFrame(
    strategy_ari_records
)

print("\n[Agreement between embedding strategies]")

display(
    df_embedding_strategy_ari.round(4)
)

# ==================================================
# 23. Pareto-based comparison
# ==================================================

# No arbitrary weighted composite score.
#
# A model is Pareto-dominated when another
# model is at least as good on all selected
# metrics and strictly better on at least one.

metric_directions = {

    "Topic_coherence_Cv":
        1,

    "Topic_diversity":
        1,

    "Silhouette_score":
        1,

    "Outlier_ratio_percent":
        -1,

    "Mean_intertopic_similarity":
        -1
}

if RUN_STABILITY_ANALYSIS:

    metric_directions[
        "Stability_ARI_mean"
    ] = 1

pareto_metrics = list(
    metric_directions
)

pareto_values = (
    df_embedding_evaluation[
        pareto_metrics
    ]
    .to_numpy(dtype=float)
)

directions = np.asarray([

    metric_directions[metric]

    for metric in pareto_metrics
])

pareto_values *= directions

pareto_status = []

for i in range(
    len(df_embedding_evaluation)
):

    if not np.isfinite(
        pareto_values[i]
    ).all():

        pareto_status.append(
            "Not evaluable"
        )

        continue

    dominated = False

    for j in range(
        len(df_embedding_evaluation)
    ):

        if i == j:
            continue

        if not np.isfinite(
            pareto_values[j]
        ).all():

            continue

        at_least_as_good = np.all(

            pareto_values[j]

            >= pareto_values[i]
        )

        strictly_better = np.any(

            pareto_values[j]

            > pareto_values[i]
        )

        if (
            at_least_as_good
            and strictly_better
        ):

            dominated = True
            break

    pareto_status.append(

        "Dominated"

        if dominated

        else "Non-dominated"
    )

df_embedding_evaluation[
    "Pareto_status"
] = pareto_status

# ==================================================
# 24. Metric-wise ranks
# ==================================================

for metric, direction in (
    metric_directions.items()
):

    df_embedding_evaluation[
        f"{metric}_rank"
    ] = (

        df_embedding_evaluation[metric]

        .rank(

            ascending=(
                direction == -1
            ),

            method="min"
        )
    )

# ==================================================
# 25. Final evaluation table
# ==================================================

evaluation_columns = [

    "Model",

    "Token_coverage_percent",

    "Number_of_topics",

    "Topic_coherence_Cv",

    "Topic_diversity",

    "Outlier_ratio_percent",

    "Silhouette_score",

    "Topic_size_CV",

    "Mean_intertopic_similarity",

    "Stability_ARI_mean",

    "Stability_assigned_ARI_mean",

    "Pareto_status"
]

df_embedding_evaluation_summary = (
    df_embedding_evaluation[
        evaluation_columns
    ].copy()
)

print("\n" + "=" * 75)
print("FINAL EMBEDDING STRATEGY EVALUATION")
print("=" * 75)

display(
    df_embedding_evaluation_summary.round(4)
)

print("\n[Coherence coverage diagnostics]")

display(

    df_embedding_evaluation[

        [
            "Model",
            "Number_of_topics",
            "Coherence_evaluated_topics",
            "Coherence_word_coverage_percent",
            "Silhouette_sample_documents"
        ]

    ].round(3)
)

# ==================================================
# 26. Figure S1 configuration
# ==================================================

plt.rcParams.update({

    "font.family":
        "Arial",

    "font.size":
        11,

    "axes.labelsize":
        14,

    "axes.labelweight":
        "bold",

    "axes.linewidth":
        1.0,

    "figure.dpi":
        150,

    "axes.unicode_minus":
        False
})

FIGSIZE = (5.5, 4)

strategy_colors = [

    "#B1B1B1",

    "#79A9D1",

    "#91BE8B"
]

plot_data = (

    df_embedding_evaluation

    .set_index("Model")

    .loc[MODEL_IDS]

    .reset_index()
)

# ==================================================
# 27. Figure S1 plotting function
# ==================================================

def plot_embedding_metric(

    metric,

    ylabel,

    ylim=None,

    decimals=3,

    error_metric=None
):

    values = plot_data[
        metric
    ].to_numpy(dtype=float)

    if not np.isfinite(values).any():

        print(
            f"Skipping unavailable metric: "
            f"{metric}"
        )

        return

    x = np.arange(
        len(MODEL_IDS)
    )

    fig, ax = plt.subplots(
        figsize=FIGSIZE
    )

    yerr = None

    if error_metric is not None:

        yerr = plot_data[
            error_metric
        ].to_numpy(dtype=float)

    bars = ax.bar(

        x,

        values,

        color=strategy_colors,

        edgecolor="black",

        linewidth=0.8,

        width=0.58,

        yerr=yerr,

        capsize=4 if yerr is not None else 0,

        error_kw={

            "elinewidth": 1.0,

            "capthick": 1.0,

            "ecolor": "black"
        }
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        MODEL_IDS
    )

    ax.set_ylabel(
        ylabel
    )

    if ylim is not None:

        ax.set_ylim(
            ylim
        )

    else:

        finite_values = values[
            np.isfinite(values)
        ]

        lower = min(
            0.0,
            finite_values.min()
        )

        upper = max(
            0.01,
            finite_values.max()
        )

        span = upper - lower

        ax.set_ylim(

            lower - span * 0.15
            if lower < 0
            else 0,

            upper + span * 0.20
        )

    y_min, y_max = ax.get_ylim()

    offset = (
        y_max - y_min
    ) * 0.025

    for i, (bar, value) in enumerate(
        zip(bars, values)
    ):

        if not np.isfinite(value):
            continue

        error_offset = (

            yerr[i]

            if yerr is not None
            and np.isfinite(yerr[i])

            else 0.0
        )

        label_y = (

            value + error_offset + offset

            if value >= 0

            else value - error_offset - offset
        )

        ax.text(

            bar.get_x()
            + bar.get_width() / 2,

            label_y,

            f"{value:.{decimals}f}",

            ha="center",

            va="bottom"
            if value >= 0
            else "top",

            fontsize=11
        )

    ax.tick_params(

        axis="both",

        labelsize=11,

        direction="out"
    )

    ax.grid(False)

    ax.minorticks_off()

    for spine in ax.spines.values():

        spine.set_visible(True)

        spine.set_linewidth(1.0)

    plt.tight_layout()

    # No figure saving
    plt.show()


# ==================================================
# 28. Fig. S1a — Token coverage
# ==================================================

plot_embedding_metric(

    metric="Token_coverage_percent",

    ylabel="Mean token coverage (%)",

    ylim=(0, 110),

    decimals=2
)

# ==================================================
# 29. Fig. S1b — Number of topics
# ==================================================

plot_embedding_metric(

    metric="Number_of_topics",

    ylabel="Number of topics",

    decimals=0
)

# ==================================================
# 30. Fig. S1c — Topic coherence
# ==================================================

plot_embedding_metric(

    metric="Topic_coherence_Cv",

    ylabel="Topic coherence ($C_v$)",

    ylim=(0, 1.1),

    decimals=3
)

# ==================================================
# 31. Fig. S1d — Topic diversity
# ==================================================

plot_embedding_metric(

    metric="Topic_diversity",

    ylabel="Topic diversity",

    ylim=(0, 1.1),

    decimals=3
)

# ==================================================
# 32. Fig. S1e — Outlier ratio
# ==================================================

plot_embedding_metric(

    metric="Outlier_ratio_percent",

    ylabel="Outlier ratio (%)",

    decimals=2
)

# ==================================================
# 33. Fig. S1f — Silhouette score
# ==================================================

plot_embedding_metric(

    metric="Silhouette_score",

    ylabel="Silhouette score",

    decimals=3
)

# ==================================================
# 34. Fig. S1g — Inter-topic similarity
# ==================================================

plot_embedding_metric(

    metric="Mean_intertopic_similarity",

    ylabel="Mean inter-topic cosine similarity",

    ylim=(-1, 1.1),

    decimals=3
)

# ==================================================
# 35. Fig. S1h — Model stability
# ==================================================

if RUN_STABILITY_ANALYSIS:

    plot_embedding_metric(

        metric="Stability_ARI_mean",

        ylabel="Model stability (ARI)",

        ylim=(-0.1, 1.1),

        decimals=3,

        error_metric="Stability_ARI_SD"
    )

# ==================================================
# 36. Additional diagnostic — Topic-size CV
# ==================================================

plot_embedding_metric(

    metric="Topic_size_CV",

    ylabel="Topic-size CV",

    decimals=3
)

# ==================================================
# 37. Save document-level topic assignments
# ==================================================

df_embedding_topic_assignments = pd.DataFrame({

    "Document_ID":
        doc_ids,

    "Year":
        years,

    "Journal":
        df_topic["Journal"].to_numpy(),

    "E1_Topic":
        embedding_topic_labels["E1"],

    "E2_Topic":
        embedding_topic_labels["E2"],

    "E3_Topic":
        embedding_topic_labels["E3"]
})

df_embedding_topic_assignments.to_csv(

    EMBEDDING_EVALUATION_DIR
    / "Embedding_Strategy_Topic_Assignments.csv",

    index=False,

    encoding="utf-8-sig"
)

# ==================================================
# 38. Export numerical results
# ==================================================

output_tables = {

    "Embedding_Evaluation_All_Metrics.csv":
        df_embedding_evaluation,

    "Embedding_Evaluation_Summary.csv":
        df_embedding_evaluation_summary,

    "Embedding_Strategy_ARI.csv":
        df_embedding_strategy_ari
}

if RUN_STABILITY_ANALYSIS:

    output_tables.update({

        "Embedding_Stability_Pairwise.csv":
            df_embedding_stability,

        "Embedding_Stability_Summary.csv":
            df_embedding_stability_summary
    })

for filename, table in (
    output_tables.items()
):

    table.to_csv(

        TABLE_DIR / filename,

        index=False,

        encoding="utf-8-sig"
    )

# ==================================================
# 39. Final validation
# ==================================================

assert len(
    df_embedding_evaluation
) == 3

assert set(
    df_embedding_evaluation["Model"]
) == set(MODEL_IDS)

assert (

    df_embedding_evaluation[
        "Assigned_documents"
    ]

    + df_embedding_evaluation[
        "Outlier_documents"
    ]

    == n_topic_documents

).all()

assert (

    df_embedding_evaluation[
        "Token_coverage_percent"
    ]

    .between(0, 100)

).all()

assert (

    df_embedding_evaluation[
        "Outlier_ratio_percent"
    ]

    .between(0, 100)

).all()

for model_id in MODEL_IDS:

    assert len(

        embedding_topic_labels[model_id]

    ) == n_topic_documents

# ==================================================
# 40. Report best-performing strategies
# ==================================================

print("\n" + "=" * 75)
print("METRIC-WISE BEST EMBEDDING STRATEGIES")
print("=" * 75)

for metric, direction in (
    metric_directions.items()
):

    valid_results = (
        df_embedding_evaluation.dropna(
            subset=[metric]
        )
    )

    if valid_results.empty:
        continue

    best_value = (

        valid_results[metric].max()

        if direction == 1

        else valid_results[metric].min()
    )

    best_models = valid_results.loc[

        np.isclose(

            valid_results[metric],

            best_value,

            rtol=1e-9,

            atol=1e-12
        ),

        "Model"

    ].tolist()

    print(

        f"{metric:<35}: "

        f"{', '.join(best_models)} "

        f"({best_value:.4f})"
    )

print("\n[Pareto non-dominated candidates]")

display(

    df_embedding_evaluation_summary.loc[

        df_embedding_evaluation_summary[
            "Pareto_status"
        ].eq("Non-dominated")

    ].round(4)
)

# ==================================================
# 41. Prepare variables for Cell 17
# ==================================================

# Do not automatically select a final embedding.
# The selection will be made after inspecting
# the quantitative evaluation results.

SELECTED_EMBEDDING_ID = None

print("\n" + "=" * 75)
print("EMBEDDING STRATEGY EVALUATION COMPLETED")
print("=" * 75)

print(f"Documents: {n_topic_documents:,}")

print("Embedding candidates: E1, E2, E3")

print(
    f"Stability analysis: "
    f"{RUN_STABILITY_ANALYSIS}"
)

print(
    f"Random seeds: "
    f"{STABILITY_SEEDS}"
)

print("\nAll validation checks passed.")

print("Models and numerical results saved.")

print("Figures displayed without saving.")

print("Ready for embedding strategy selection.")

gc.collect()

# %%
# ==================================================
# Cell 16-B-1. Embedding selection diagnostics
# ==================================================

print("=" * 75)
print("1. STABILITY ANALYSIS — PAIRWISE")
print("=" * 75)

display(
    df_embedding_stability.round(4)
)

print("\n" + "=" * 75)
print("2. STABILITY ANALYSIS — SUMMARY")
print("=" * 75)

display(
    df_embedding_stability_summary.round(4)
)

print("\n" + "=" * 75)
print("3. COHERENCE COVERAGE DIAGNOSTICS")
print("=" * 75)

display(
    df_embedding_evaluation[
        [
            "Model",
            "Number_of_topics",
            "Coherence_evaluated_topics",
            "Coherence_word_coverage_percent",
            "Silhouette_sample_documents"
        ]
    ].round(4)
)

print("\n" + "=" * 75)
print("4. AGREEMENT BETWEEN EMBEDDING STRATEGIES")
print("=" * 75)

display(
    df_embedding_strategy_ari.round(4)
)

print("\n" + "=" * 75)
print("5. TOPIC SIZE DISTRIBUTION")
print("=" * 75)

display(
    df_embedding_evaluation[
        [
            "Model",
            "Number_of_topics",
            "Assigned_documents",
            "Outlier_documents",
            "Mean_topic_size",
            "Median_topic_size",
            "Minimum_topic_size",
            "Maximum_topic_size",
            "Topic_size_CV"
        ]
    ].round(4)
)

print("\n" + "=" * 75)
print("6. TOP 10 TOPICS FOR EACH EMBEDDING STRATEGY")
print("=" * 75)

for model_id in ["E1", "E2", "E3"]:

    topic_table = pd.read_csv(
        EMBEDDING_EVALUATION_DIR
        / f"{model_id}_Topic_Representations.csv"
    )

    print(f"\n[{model_id}]")

    display(
        topic_table
        .sort_values(
            "Documents",
            ascending=False
        )
        .head(10)
        .reset_index(drop=True)
    )

# %% [markdown]
# ## 9. Stage II: eight BERTopic configurations
# 
# Construct M1–M8 from the shared dimensionality-reduction coordinates. M1–M8 denote configurations, not numbers of topics.

# %%
# ==================================================
# Cell 17. Construction of eight candidate
#          BERTopic models
# ==================================================

import os
import gc
import json
import time
import random
import hashlib
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from tqdm.auto import tqdm
from IPython.display import display
from collections import Counter
from importlib.metadata import version

from bertopic import BERTopic
from bertopic.vectorizers import ClassTfidfTransformer

from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer

# No import from bertopic.dimensionality

# ==================================================
# 1. Analysis configuration
# ==================================================

RANDOM_STATE = 42

SELECTED_EMBEDDING_ID = "E2"

SELECTED_EMBEDDING_NAME = "MiniLM-512"

MODEL_CONFIGS = {
    "M1": 100,
    "M2": 200,
    "M3": 300,
    "M4": 500,
    "M5": 750,
    "M6": 1000,
    "M7": 1500,
    "M8": 2000
}

HDBSCAN_MIN_SAMPLES = 10
HDBSCAN_METRIC = "euclidean"
HDBSCAN_SELECTION_METHOD = "eom"

TOP_N_WORDS = 10

VECTORIZER_MIN_DF = 5
VECTORIZER_MAX_DF = 0.95
VECTORIZER_NGRAM_RANGE = (1, 2)

FORCE_RECOMPUTE = False

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

print("=" * 75)
print("BERTOPIC CANDIDATE MODEL CONSTRUCTION")
print("=" * 75)

print("BERTopic version:", version("bertopic"))
print("UMAP version:", version("umap-learn"))
print("HDBSCAN version:", version("hdbscan"))

# ==================================================
# 2. Select E2 embeddings
# ==================================================

selected_embeddings = embeddings_E2

n_topic_documents = len(docs)

assert selected_embeddings.shape == (
    n_topic_documents,
    384
)

assert selected_embeddings.dtype == np.float32

assert np.isfinite(
    selected_embeddings
).all()

assert np.allclose(
    np.linalg.norm(
        selected_embeddings,
        axis=1
    ),
    1.0,
    atol=1e-4
)

assert len(doc_ids) == n_topic_documents

assert len(years) == n_topic_documents

assert (
    df_topic["Document_ID"]
    .astype(str)
    .tolist()
    == doc_ids
)

# Standard variable for subsequent analyses

embeddings = selected_embeddings

if "embedding_model" in globals():

    embedding_model.max_seq_length = 512

print("\n[Selected embedding]")

print("Embedding:", SELECTED_EMBEDDING_NAME)

print(
    f"Documents: "
    f"{n_topic_documents:,}"
)

print(
    "Embedding shape:",
    selected_embeddings.shape
)

print(
    "Candidate models:",
    len(MODEL_CONFIGS)
)

# ==================================================
# 3. Directory configuration
# ==================================================

CANDIDATE_MODEL_DIR = (
    MODEL_DIR / "BERTopic_Candidates"
)

CANDIDATE_MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TABLE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

HDBSCAN_CACHE_DIR = (
    CANDIDATE_MODEL_DIR / "HDBSCAN_Cache"
)

HDBSCAN_CACHE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

hdbscan_memory = joblib.Memory(
    location=str(HDBSCAN_CACHE_DIR),
    verbose=0
)

print("\n[Output directories]")

print("Models:", CANDIDATE_MODEL_DIR)
print("Tables:", TABLE_DIR)
print("HDBSCAN cache:", HDBSCAN_CACHE_DIR)

# ==================================================
# 4. Restore E2 baseline model
# ==================================================

E2_BASELINE_PATH = (
    EMBEDDING_EVALUATION_DIR
    / "E2_Seed_42_Model.joblib"
)

E2_BASELINE_LABEL_PATH = (
    EMBEDDING_EVALUATION_DIR
    / "E2_Seed_42_Labels.npy"
)

E2_BASELINE_METADATA_PATH = (
    EMBEDDING_EVALUATION_DIR
    / "E2_Seed_42_Metadata.json"
)

for path in [
    E2_BASELINE_PATH,
    E2_BASELINE_LABEL_PATH,
    E2_BASELINE_METADATA_PATH
]:

    if not path.exists():

        raise FileNotFoundError(
            f"Missing E2 baseline file:\n{path}"
        )

print("\nLoading E2 baseline model...")

baseline_model = joblib.load(
    E2_BASELINE_PATH
)

baseline_labels = np.load(
    E2_BASELINE_LABEL_PATH,
    allow_pickle=False
)

with open(
    E2_BASELINE_METADATA_PATH,
    "r",
    encoding="utf-8"
) as f:

    baseline_metadata = json.load(f)

assert np.array_equal(
    np.asarray(baseline_model.topics_),
    baseline_labels
)

assert len(baseline_labels) == n_topic_documents

assert baseline_metadata["model_id"] == "E2"

assert baseline_metadata["random_state"] == 42

assert (
    baseline_model.hdbscan_model.min_cluster_size
    == 300
)

assert (
    baseline_model.hdbscan_model.min_samples
    == 10
)

assert (
    baseline_model.hdbscan_model.metric
    == HDBSCAN_METRIC
)

assert (
    baseline_model.hdbscan_model.cluster_selection_method
    == HDBSCAN_SELECTION_METHOD
)

print("\n[E2 baseline model]")

print(
    "Number of topics:",
    len(set(baseline_labels) - {-1})
)

print(
    f"Outlier ratio: "
    f"{np.mean(baseline_labels == -1) * 100:.2f}%"
)

# ==================================================
# 5. Dataset and embedding fingerprints
# ==================================================

dataset_hasher = hashlib.sha256()

for document_id, text in tqdm(
    zip(doc_ids, docs),
    total=n_topic_documents,
    desc="Validating dataset fingerprint"
):

    for value in (document_id, text):

        encoded = value.encode("utf-8")

        dataset_hasher.update(
            len(encoded).to_bytes(8, "big")
        )

        dataset_hasher.update(encoded)

dataset_fingerprint = (
    dataset_hasher.hexdigest()
)

embedding_fingerprint = hashlib.sha256(

    memoryview(

        np.ascontiguousarray(
            selected_embeddings
        )

    ).cast("B")

).hexdigest()

assert (
    baseline_metadata["dataset_fingerprint"]
    == dataset_fingerprint
)

assert (
    baseline_metadata["embedding_fingerprint"]
    == embedding_fingerprint
)

print("\nDataset fingerprint validated.")
print("Embedding fingerprint validated.")

# ==================================================
# 6. Reuse original UMAP coordinates
# ==================================================

# Reuse the exact training coordinates.
# No UMAP fitting is performed in this cell.

shared_umap_model = (
    baseline_model.umap_model
)

shared_umap_embeddings = np.asarray(

    shared_umap_model.embedding_,

    dtype=np.float32
)

assert shared_umap_embeddings.shape == (
    n_topic_documents,
    5
)

assert np.isfinite(
    shared_umap_embeddings
).all()

assert shared_umap_model.n_neighbors == 15

assert shared_umap_model.n_components == 5

assert shared_umap_model.min_dist == 0.0

assert shared_umap_model.metric == "cosine"

assert shared_umap_model.random_state == 42

print("\n[Shared UMAP configuration]")

print(
    "Original embedding shape:",
    selected_embeddings.shape
)

print(
    "Reduced embedding shape:",
    shared_umap_embeddings.shape
)

print(
    "UMAP n_neighbors:",
    shared_umap_model.n_neighbors
)

print(
    "UMAP n_components:",
    shared_umap_model.n_components
)

print(
    "UMAP min_dist:",
    shared_umap_model.min_dist
)

print(
    "UMAP metric:",
    shared_umap_model.metric
)

print(
    "UMAP random state:",
    shared_umap_model.random_state
)

print("UMAP source: E2 baseline model")

# ==================================================
# 7. Save shared UMAP results
# ==================================================

SHARED_UMAP_PATH = (
    CANDIDATE_MODEL_DIR
    / "E2_Shared_UMAP_Embeddings.npy"
)

SHARED_UMAP_MODEL_PATH = (
    CANDIDATE_MODEL_DIR
    / "E2_Shared_UMAP_Model.joblib"
)

np.save(
    SHARED_UMAP_PATH,
    shared_umap_embeddings,
    allow_pickle=False
)

joblib.dump(
    shared_umap_model,
    SHARED_UMAP_MODEL_PATH,
    compress=0
)

umap_fingerprint = hashlib.sha256(

    memoryview(

        np.ascontiguousarray(
            shared_umap_embeddings
        )

    ).cast("B")

).hexdigest()

print("\nShared UMAP coordinates saved.")

# ==================================================
# 8. Restore identical stopwords
# ==================================================

STOPWORD_PATH = (
    EMBEDDING_EVALUATION_DIR
    / "BERTopic_Stopwords.json"
)

with open(
    STOPWORD_PATH,
    "r",
    encoding="utf-8"
) as f:

    CUSTOM_STOPWORDS = json.load(f)

CUSTOM_STOPWORDS_SET = set(
    CUSTOM_STOPWORDS
)

assert set(
    baseline_model.vectorizer_model.stop_words
) == CUSTOM_STOPWORDS_SET

assert (
    baseline_model.vectorizer_model.min_df
    == VECTORIZER_MIN_DF
)

assert (
    baseline_model.vectorizer_model.max_df
    == VECTORIZER_MAX_DF
)

assert (
    baseline_model.vectorizer_model.ngram_range
    == VECTORIZER_NGRAM_RANGE
)

print(
    f"\nShared stopwords: "
    f"{len(CUSTOM_STOPWORDS):,}"
)

# ==================================================
# 9. Version-independent fixed UMAP transformer
# ==================================================

# This class does not inherit from any internal
# BERTopic dimensionality-reduction class.
#
# It returns the exact UMAP coordinates obtained
# from the E2 baseline model.
#
# The original 384-dimensional embeddings remain
# available for topic centroid construction.

class FixedUMAPTransformer:

    def __init__(
        self,
        original_embeddings,
        reduced_embeddings
    ):

        self.original_embeddings = (
            original_embeddings
        )

        self.reduced_embeddings = np.asarray(
            reduced_embeddings,
            dtype=np.float32
        )

        self.embedding_ = (
            self.reduced_embeddings
        )

        self.n_features_in_ = (
            original_embeddings.shape[1]
        )

    def _validate_input(self, X):

        if X.shape != self.original_embeddings.shape:

            raise ValueError(
                "Input embedding shape mismatch."
            )

        if not np.array_equal(
            X,
            self.original_embeddings
        ):

            raise ValueError(
                "Input embeddings differ from "
                "the original E2 training embeddings."
            )

    def fit(self, X, y=None, **kwargs):

        self._validate_input(X)

        return self

    def transform(self, X):

        self._validate_input(X)

        return self.reduced_embeddings

    def fit_transform(
        self,
        X,
        y=None,
        **kwargs
    ):

        self.fit(X, y, **kwargs)

        return self.transform(X)


# Test the replacement transformer

fixed_umap_test = FixedUMAPTransformer(

    original_embeddings=selected_embeddings,

    reduced_embeddings=shared_umap_embeddings
)

test_reduced_embeddings = (
    fixed_umap_test.fit_transform(
        selected_embeddings
    )
)

assert np.array_equal(

    test_reduced_embeddings,

    shared_umap_embeddings
)

print("\nFixed UMAP transformer validation passed.")

print(
    "Test output shape:",
    test_reduced_embeddings.shape
)

del fixed_umap_test
del test_reduced_embeddings

# ==================================================
# 10. Candidate model constructor
# ==================================================

def create_candidate_model(
    min_cluster_size
):

    fixed_umap = FixedUMAPTransformer(

        original_embeddings=(
            selected_embeddings
        ),

        reduced_embeddings=(
            shared_umap_embeddings
        )
    )

    hdbscan_model = HDBSCAN(

        min_cluster_size=min_cluster_size,

        min_samples=HDBSCAN_MIN_SAMPLES,

        metric=HDBSCAN_METRIC,

        cluster_selection_method=(
            HDBSCAN_SELECTION_METHOD
        ),

        prediction_data=True,

        core_dist_n_jobs=-1,

        memory=hdbscan_memory
    )

    vectorizer_model = CountVectorizer(

        stop_words=CUSTOM_STOPWORDS,

        ngram_range=VECTORIZER_NGRAM_RANGE,

        min_df=VECTORIZER_MIN_DF,

        max_df=VECTORIZER_MAX_DF,

        lowercase=True
    )

    ctfidf_model = ClassTfidfTransformer(

        reduce_frequent_words=True
    )

    topic_model = BERTopic(

        embedding_model=None,

        umap_model=fixed_umap,

        hdbscan_model=hdbscan_model,

        vectorizer_model=vectorizer_model,

        ctfidf_model=ctfidf_model,

        top_n_words=TOP_N_WORDS,

        calculate_probabilities=False,

        nr_topics=None,

        verbose=True
    )

    return topic_model


# ==================================================
# 11. Candidate metadata
# ==================================================

def get_candidate_metadata(
    model_id,
    min_cluster_size
):

    return {

        "model_id":
            model_id,

        "embedding_id":
            SELECTED_EMBEDDING_ID,

        "embedding_name":
            SELECTED_EMBEDDING_NAME,

        "embedding_dimension":
            384,

        "dataset_fingerprint":
            dataset_fingerprint,

        "embedding_fingerprint":
            embedding_fingerprint,

        "umap_fingerprint":
            umap_fingerprint,

        "n_documents":
            n_topic_documents,

        "random_state":
            RANDOM_STATE,

        "umap_n_neighbors":
            15,

        "umap_n_components":
            5,

        "umap_min_dist":
            0.0,

        "umap_metric":
            "cosine",

        "hdbscan_min_cluster_size":
            min_cluster_size,

        "hdbscan_min_samples":
            HDBSCAN_MIN_SAMPLES,

        "hdbscan_metric":
            HDBSCAN_METRIC,

        "hdbscan_selection_method":
            HDBSCAN_SELECTION_METHOD,

        "vectorizer_min_df":
            VECTORIZER_MIN_DF,

        "vectorizer_max_df":
            VECTORIZER_MAX_DF,

        "vectorizer_ngram_range":
            list(VECTORIZER_NGRAM_RANGE),

        "top_n_words":
            TOP_N_WORDS,

        "reduce_frequent_words":
            True,

        "stopwords":
            CUSTOM_STOPWORDS,

        "package_versions": {

            package: version(package)

            for package in [
                "bertopic",
                "umap-learn",
                "hdbscan",
                "scikit-learn",
                "numpy",
                "gensim"
            ]
        },

        "umap_reuse_implementation":
            "fixed_training_coordinates_v2"
    }


# ==================================================
# 12. Candidate file paths
# ==================================================

def get_candidate_paths(model_id):

    return {

        "model":
            CANDIDATE_MODEL_DIR
            / f"{model_id}_Model.joblib",

        "labels":
            CANDIDATE_MODEL_DIR
            / f"{model_id}_Labels.npy",

        "metadata":
            CANDIDATE_MODEL_DIR
            / f"{model_id}_Metadata.json",

        "topics":
            CANDIDATE_MODEL_DIR
            / f"{model_id}_Topic_Representations.csv"
    }


# ==================================================
# 13. Candidate cache validation
# ==================================================

def load_candidate_cache(
    model_id,
    min_cluster_size
):

    if FORCE_RECOMPUTE:

        return None

    paths = get_candidate_paths(
        model_id
    )

    if not all(
        path.exists()
        for path in paths.values()
    ):

        return None

    try:

        with open(
            paths["metadata"],
            "r",
            encoding="utf-8"
        ) as f:

            saved_metadata = json.load(f)

        expected_metadata = (
            get_candidate_metadata(
                model_id,
                min_cluster_size
            )
        )

        if saved_metadata != expected_metadata:

            return None

        labels = np.load(
            paths["labels"],
            allow_pickle=False
        )

        assert labels.shape == (
            n_topic_documents,
        )

        assert np.issubdtype(
            labels.dtype,
            np.integer
        )

        assert np.all(labels >= -1)

        topic_model = joblib.load(
            paths["model"]
        )

        assert np.array_equal(

            np.asarray(topic_model.topics_),

            labels
        )

        assert (
            topic_model.hdbscan_model.min_cluster_size
            == min_cluster_size
        )

        assert (
            topic_model.hdbscan_model.min_samples
            == HDBSCAN_MIN_SAMPLES
        )

        assert np.array_equal(

            topic_model.umap_model.embedding_,

            shared_umap_embeddings
        )

        return topic_model, labels

    except Exception as error:

        print(
            f"{model_id} cache invalid: {error}"
        )

        return None


# ==================================================
# 14. Extract topic representations
# ==================================================

def extract_candidate_topics(
    topic_model,
    labels
):

    records = []

    topic_counts = Counter(
        labels.tolist()
    )

    for topic_id in sorted(topic_counts):

        representation = (
            topic_model.get_topic(
                topic_id
            )
        )

        if not representation:

            representation = []

        words = [

            word

            for word, score in representation

            if word
            and word.strip()
            and score > 0

        ][:TOP_N_WORDS]

        records.append({

            "Topic":
                int(topic_id),

            "Documents":
                int(topic_counts[topic_id]),

            "Percentage":
                topic_counts[topic_id]
                / n_topic_documents
                * 100,

            "Keywords":
                ", ".join(words),

            "Is_outlier":
                topic_id == -1
        })

    return pd.DataFrame(records)


# ==================================================
# 15. Save candidate model
# ==================================================

def save_candidate_model(
    model_id,
    min_cluster_size,
    topic_model,
    labels
):

    paths = get_candidate_paths(
        model_id
    )

    metadata = get_candidate_metadata(
        model_id,
        min_cluster_size
    )

    if paths["metadata"].exists():

        paths["metadata"].unlink()

    # Temporary files protect against
    # interrupted model saving.

    temporary_model_path = (
        paths["model"].with_suffix(
            ".tmp.joblib"
        )
    )

    temporary_label_path = (
        paths["labels"].with_suffix(
            ".tmp.npy"
        )
    )

    temporary_topic_path = (
        paths["topics"].with_suffix(
            ".tmp.csv"
        )
    )

    temporary_metadata_path = (
        paths["metadata"].with_suffix(
            ".tmp.json"
        )
    )

    joblib.dump(

        topic_model,

        temporary_model_path,

        compress=0
    )

    np.save(

        temporary_label_path,

        labels,

        allow_pickle=False
    )

    df_topics = extract_candidate_topics(

        topic_model,

        labels
    )

    df_topics.to_csv(

        temporary_topic_path,

        index=False,

        encoding="utf-8-sig"
    )

    with open(
        temporary_metadata_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(

            metadata,

            f,

            indent=2,

            ensure_ascii=False
        )

    os.replace(
        temporary_model_path,
        paths["model"]
    )

    os.replace(
        temporary_label_path,
        paths["labels"]
    )

    os.replace(
        temporary_topic_path,
        paths["topics"]
    )

    os.replace(
        temporary_metadata_path,
        paths["metadata"]
    )

    return df_topics


# ==================================================
# 16. Basic model statistics
# ==================================================

def summarize_candidate(
    model_id,
    min_cluster_size,
    labels,
    source,
    elapsed_minutes
):

    topic_counts = Counter(
        labels.tolist()
    )

    valid_topics = sorted(
        set(labels) - {-1}
    )

    topic_sizes = np.asarray([

        topic_counts[topic_id]

        for topic_id in valid_topics

    ], dtype=float)

    n_topics = len(valid_topics)

    n_outliers = int(
        topic_counts.get(-1, 0)
    )

    n_assigned = (
        n_topic_documents - n_outliers
    )

    topic_size_cv = (

        topic_sizes.std(ddof=0)
        / topic_sizes.mean()

        if n_topics > 0
        else np.nan
    )

    return {

        "Model":
            model_id,

        "Embedding":
            SELECTED_EMBEDDING_NAME,

        "Min_cluster_size":
            min_cluster_size,

        "Min_samples":
            HDBSCAN_MIN_SAMPLES,

        "Number_of_topics":
            n_topics,

        "Total_documents":
            n_topic_documents,

        "Assigned_documents":
            n_assigned,

        "Outlier_documents":
            n_outliers,

        "Outlier_ratio_percent":
            n_outliers
            / n_topic_documents
            * 100,

        "Mean_topic_size":
            topic_sizes.mean()
            if n_topics else np.nan,

        "Median_topic_size":
            np.median(topic_sizes)
            if n_topics else np.nan,

        "Minimum_topic_size":
            topic_sizes.min()
            if n_topics else np.nan,

        "Maximum_topic_size":
            topic_sizes.max()
            if n_topics else np.nan,

        "Topic_size_CV":
            topic_size_cv,

        "Largest_topic_share_percent":
            topic_sizes.max()
            / n_assigned
            * 100
            if n_assigned else np.nan,

        "Elapsed_minutes":
            elapsed_minutes,

        "Source":
            source
    }


# ==================================================
# 17. Fit or load eight candidate models
# ==================================================

candidate_records = []

candidate_topic_labels = {}

candidate_model_paths = {}

candidate_topic_tables = {}

total_start_time = time.perf_counter()

for model_id, min_cluster_size in (
    MODEL_CONFIGS.items()
):

    print("\n" + "=" * 75)

    print(
        f"CANDIDATE {model_id}"
    )

    print(
        f"Minimum cluster size: "
        f"{min_cluster_size}"
    )

    print("=" * 75)

    start_time = time.perf_counter()

    cached_result = load_candidate_cache(

        model_id,

        min_cluster_size
    )

    # ----------------------------------------------
    # Case 1. Existing valid candidate cache
    # ----------------------------------------------

    if cached_result is not None:

        topic_model, labels = cached_result

        source = "Cached"

        elapsed_minutes = np.nan

        df_topics = extract_candidate_topics(

            topic_model,

            labels
        )

    # ----------------------------------------------
    # Case 2. Reuse E2 baseline as M3
    # ----------------------------------------------

    elif model_id == "M3":

        topic_model = baseline_model

        labels = baseline_labels.copy()

        source = "E2 baseline reused"

        elapsed_minutes = np.nan

        df_topics = save_candidate_model(

            model_id,

            min_cluster_size,

            topic_model,

            labels
        )

    # ----------------------------------------------
    # Case 3. Fit new candidate
    # ----------------------------------------------

    else:

        random.seed(RANDOM_STATE)

        np.random.seed(RANDOM_STATE)

        topic_model = create_candidate_model(
            min_cluster_size
        )

        topics, _ = topic_model.fit_transform(

            docs,

            embeddings=selected_embeddings
        )

        labels = np.asarray(

            topics,

            dtype=np.int32
        )

        assert len(labels) == n_topic_documents

        assert np.all(labels >= -1)

        # Verify that clustering used the exact
        # previously calculated UMAP coordinates.

        assert np.array_equal(

            topic_model.umap_model.embedding_,

            shared_umap_embeddings
        )

        # Replace temporary transformer with
        # the original fitted UMAP model.
        #
        # This avoids saving the custom class
        # and supports future transformations.

        topic_model.umap_model = (
            shared_umap_model
        )

        elapsed_minutes = (

            time.perf_counter()
            - start_time

        ) / 60

        source = "Generated"

        df_topics = save_candidate_model(

            model_id,

            min_cluster_size,

            topic_model,

            labels
        )

    # ----------------------------------------------
    # Validate model results
    # ----------------------------------------------

    assert len(labels) == n_topic_documents

    assert (
        df_topics["Documents"].sum()
        == n_topic_documents
    )

    assert np.array_equal(

        np.asarray(topic_model.topics_),

        labels
    )

    if model_id == "M3":

        assert np.array_equal(

            labels,

            baseline_labels
        )

    # ----------------------------------------------
    # Store results
    # ----------------------------------------------

    candidate_topic_labels[model_id] = (
        labels.copy()
    )

    candidate_topic_tables[model_id] = (
        df_topics.copy()
    )

    candidate_model_paths[model_id] = (

        get_candidate_paths(
            model_id
        )["model"]
    )

    summary = summarize_candidate(

        model_id,

        min_cluster_size,

        labels,

        source,

        elapsed_minutes
    )

    candidate_records.append(
        summary
    )

    print(
        f"\nNumber of topics: "
        f"{summary['Number_of_topics']}"
    )

    print(
        f"Assigned documents: "
        f"{summary['Assigned_documents']:,}"
    )

    print(
        f"Outlier documents: "
        f"{summary['Outlier_documents']:,}"
    )

    print(
        f"Outlier ratio: "
        f"{summary['Outlier_ratio_percent']:.2f}%"
    )

    print(
        f"Topic-size CV: "
        f"{summary['Topic_size_CV']:.4f}"
    )

    print(
        f"Largest topic share: "
        f"{summary['Largest_topic_share_percent']:.2f}%"
    )

    print(
        f"Source: {source}"
    )

    if np.isfinite(elapsed_minutes):

        print(
            f"Modeling time: "
            f"{elapsed_minutes:.2f} min"
        )

    # Intermediate checkpoint

    pd.DataFrame(

        candidate_records

    ).to_csv(

        TABLE_DIR
        / "BERTopic_Candidates_Intermediate.csv",

        index=False,

        encoding="utf-8-sig"
    )

    del topic_model

    gc.collect()

total_elapsed_minutes = (

    time.perf_counter()
    - total_start_time

) / 60

# ==================================================
# 18. Candidate model summary
# ==================================================

df_candidate_summary = pd.DataFrame(
    candidate_records
)

summary_columns = [

    "Model",

    "Min_cluster_size",

    "Min_samples",

    "Number_of_topics",

    "Assigned_documents",

    "Outlier_documents",

    "Outlier_ratio_percent",

    "Topic_size_CV",

    "Largest_topic_share_percent",

    "Elapsed_minutes",

    "Source"
]

print("\n" + "=" * 75)
print("CANDIDATE MODEL SUMMARY")
print("=" * 75)

display(

    df_candidate_summary[
        summary_columns
    ].round(4)
)

# ==================================================
# 19. Topic size distribution
# ==================================================

topic_size_records = []

for model_id, df_topics in (
    candidate_topic_tables.items()
):

    valid_topic_table = (

        df_topics.loc[
            df_topics["Topic"] != -1
        ]

        .copy()
    )

    valid_topic_table.insert(

        0,

        "Model",

        model_id
    )

    topic_size_records.append(
        valid_topic_table
    )

df_candidate_topic_sizes = pd.concat(

    topic_size_records,

    ignore_index=True
)

# ==================================================
# 20. Document-level topic assignments
# ==================================================

df_candidate_assignments = pd.DataFrame({

    "Document_ID":
        doc_ids,

    "Year":
        years,

    "Journal":
        df_topic["Journal"].to_numpy()
})

for model_id in MODEL_CONFIGS:

    df_candidate_assignments[
        f"{model_id}_Topic"
    ] = candidate_topic_labels[model_id]

# ==================================================
# 21. Top five topics for each candidate
# ==================================================

print("\n" + "=" * 75)
print("TOP FIVE TOPICS BY CANDIDATE")
print("=" * 75)

for model_id in MODEL_CONFIGS:

    print(f"\n[{model_id}]")

    display(

        candidate_topic_tables[model_id]

        .loc[
            lambda x: x["Topic"] != -1
        ]

        .sort_values(
            "Documents",
            ascending=False
        )

        .head(5)

        .reset_index(drop=True)
    )

# ==================================================
# 22. Export numerical results
# ==================================================

output_tables = {

    "BERTopic_Candidate_Summary.csv":
        df_candidate_summary,

    "BERTopic_Candidate_Topic_Sizes.csv":
        df_candidate_topic_sizes
}

for filename, table in (
    output_tables.items()
):

    table.to_csv(

        TABLE_DIR / filename,

        index=False,

        encoding="utf-8-sig"
    )

df_candidate_assignments.to_csv(

    CANDIDATE_MODEL_DIR
    / "BERTopic_Candidate_Assignments.csv",

    index=False,

    encoding="utf-8-sig"
)

# ==================================================
# 23. Save selected embedding information
# ==================================================

selection_metadata = {

    "selected_embedding_id":
        SELECTED_EMBEDDING_ID,

    "selected_embedding_name":
        SELECTED_EMBEDDING_NAME,

    "maximum_sequence_length":
        512,

    "embedding_dimension":
        384,

    "n_documents":
        n_topic_documents,

    "dataset_fingerprint":
        dataset_fingerprint,

    "embedding_fingerprint":
        embedding_fingerprint,

    "umap_fingerprint":
        umap_fingerprint,

    "selection_basis":
        "Balance between token coverage "
        "and topic assignment stability",

    "candidate_models":
        MODEL_CONFIGS
}

with open(

    CANDIDATE_MODEL_DIR
    / "Selected_Embedding_Configuration.json",

    "w",

    encoding="utf-8"

) as f:

    json.dump(

        selection_metadata,

        f,

        indent=2,

        ensure_ascii=False
    )

# ==================================================
# 24. Final validation
# ==================================================

assert len(
    df_candidate_summary
) == len(MODEL_CONFIGS)

assert set(
    df_candidate_summary["Model"]
) == set(MODEL_CONFIGS)

assert (

    df_candidate_summary["Assigned_documents"]

    + df_candidate_summary["Outlier_documents"]

    == n_topic_documents

).all()

assert (

    df_candidate_summary["Outlier_ratio_percent"]

    .between(0, 100)

).all()

for model_id in MODEL_CONFIGS:

    assert len(

        candidate_topic_labels[model_id]

    ) == n_topic_documents

    assert candidate_model_paths[
        model_id
    ].exists()

    assert (

        candidate_topic_tables[model_id]
        ["Documents"].sum()

        == n_topic_documents
    )

# Verify baseline reproducibility

assert np.array_equal(

    candidate_topic_labels["M3"],

    baseline_labels
)

if "embedding_topic_labels" in globals():

    assert np.array_equal(

        candidate_topic_labels["M3"],

        embedding_topic_labels["E2"]
    )

# ==================================================
# 25. Final report
# ==================================================

print("\n" + "=" * 75)
print("BERTOPIC CANDIDATE CONSTRUCTION COMPLETED")
print("=" * 75)

print(
    f"Selected embedding: "
    f"{SELECTED_EMBEDDING_NAME}"
)

print(
    f"Documents: "
    f"{n_topic_documents:,}"
)

print(
    f"Candidate models: "
    f"{len(MODEL_CONFIGS)}"
)

print(
    f"Minimum number of topics: "
    f"{df_candidate_summary['Number_of_topics'].min()}"
)

print(
    f"Maximum number of topics: "
    f"{df_candidate_summary['Number_of_topics'].max()}"
)

print(
    f"Minimum outlier ratio: "
    f"{df_candidate_summary['Outlier_ratio_percent'].min():.2f}%"
)

print(
    f"Maximum outlier ratio: "
    f"{df_candidate_summary['Outlier_ratio_percent'].max():.2f}%"
)

print(
    f"Total elapsed time: "
    f"{total_elapsed_minutes:.2f} min"
)

print("\nShared UMAP coordinates reused.")
print("M3 baseline model preserved.")
print("Candidate models saved.")
print("Document-level assignments saved.")
print("All validation checks passed.")

print("\nReady for Cell 18.")
print("Cell 17 completed successfully.")

gc.collect()

# %%
display(
    df_candidate_summary[
        [
            "Model",
            "Min_cluster_size",
            "Number_of_topics",
            "Assigned_documents",
            "Outlier_documents",
            "Outlier_ratio_percent",
            "Topic_size_CV",
            "Largest_topic_share_percent"
        ]
    ].round(4)
)

# %% [markdown]
# ## 10. Model evaluation and Fig. 5
# 
# Keep all eight configurations in evaluation. The following redraw cell controls the final fixed-canvas visualization.

# %%
# ==================================================
# Cell 18. Quantitative evaluation of eight
#          candidate BERTopic models
# ==================================================

import os
import gc
import json
import time
import random
import hashlib
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from itertools import combinations
from collections import Counter
from importlib.metadata import version

from tqdm.auto import tqdm
from IPython.display import display

from umap import UMAP
from hdbscan import HDBSCAN

from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score
)

from sklearn.feature_extraction.text import (
    CountVectorizer
)

from gensim.corpora import Dictionary
from gensim.models import CoherenceModel

# ==================================================
# 1. Analysis configuration
# ==================================================

RANDOM_STATE = 42

STABILITY_SEEDS = [
    42,
    123,
    2026
]

MODEL_CONFIGS = {
    "M1": 100,
    "M2": 200,
    "M3": 300,
    "M4": 500,
    "M5": 750,
    "M6": 1000,
    "M7": 1500,
    "M8": 2000
}

MODEL_IDS = list(
    MODEL_CONFIGS.keys()
)

SELECTED_EMBEDDING_ID = "E2"

TOP_N_WORDS = 10

SILHOUETTE_SAMPLE_SIZE = 5000

COHERENCE_WINDOW_SIZE = 110
COHERENCE_PROCESSES = 1

RUN_STABILITY_ANALYSIS = True

FORCE_RECOMPUTE_METRICS = False

FORCE_RECOMPUTE_STABILITY = False

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

# ==================================================
# 2. Validate previous analysis
# ==================================================

selected_embeddings = embeddings_E2

n_topic_documents = len(docs)

assert selected_embeddings.shape == (
    n_topic_documents,
    384
)

assert selected_embeddings.dtype == np.float32

assert np.isfinite(
    selected_embeddings
).all()

assert np.allclose(
    np.linalg.norm(
        selected_embeddings,
        axis=1
    ),
    1.0,
    atol=1e-4
)

assert len(doc_ids) == n_topic_documents

assert (
    df_topic["Document_ID"]
    .astype(str)
    .tolist()
    == doc_ids
)

assert set(
    df_candidate_summary["Model"]
) == set(MODEL_IDS)

for model_id in MODEL_IDS:

    assert candidate_model_paths[
        model_id
    ].exists()

    assert len(
        candidate_topic_labels[model_id]
    ) == n_topic_documents

print("=" * 75)
print("BERTOPIC CANDIDATE MODEL EVALUATION")
print("=" * 75)

print("Embedding: MiniLM-512")

print(
    f"Documents: "
    f"{n_topic_documents:,}"
)

print(
    f"Candidate models: "
    f"{len(MODEL_IDS)}"
)

# ==================================================
# 3. Directory configuration
# ==================================================

CANDIDATE_EVALUATION_DIR = (
    CANDIDATE_MODEL_DIR
    / "Evaluation"
)

STABILITY_DIR = (
    CANDIDATE_EVALUATION_DIR
    / "Stability"
)

for directory in [
    CANDIDATE_EVALUATION_DIR,
    STABILITY_DIR,
    TABLE_DIR
]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

# ==================================================
# 4. Dataset and embedding fingerprints
# ==================================================

dataset_hasher = hashlib.sha256()

for document_id, text in zip(
    doc_ids,
    docs
):

    for value in (
        document_id,
        text
    ):

        encoded = value.encode(
            "utf-8"
        )

        dataset_hasher.update(
            len(encoded).to_bytes(
                8,
                "big"
            )
        )

        dataset_hasher.update(
            encoded
        )

dataset_fingerprint = (
    dataset_hasher.hexdigest()
)

embedding_fingerprint = hashlib.sha256(

    memoryview(

        np.ascontiguousarray(
            selected_embeddings
        )

    ).cast("B")

).hexdigest()

# ==================================================
# 5. Restore common stopwords
# ==================================================

STOPWORD_PATH = (
    EMBEDDING_EVALUATION_DIR
    / "BERTopic_Stopwords.json"
)

with open(
    STOPWORD_PATH,
    "r",
    encoding="utf-8"
) as f:

    CUSTOM_STOPWORDS = json.load(f)

CUSTOM_STOPWORDS_SET = set(
    CUSTOM_STOPWORDS
)

print(
    f"\nStopwords: "
    f"{len(CUSTOM_STOPWORDS):,}"
)

# ==================================================
# 6. Restore coherence reference corpus
# ==================================================

# Reuse the exact reference corpus from Cell 16-B.
# If unavailable, reconstruct it using the same
# unigram/bigram ordering.

if (
    "coherence_texts" not in globals()
    or "coherence_dictionary" not in globals()
    or len(coherence_texts) != n_topic_documents
):

    print(
        "\nReconstructing coherence reference corpus..."
    )

    coherence_vectorizer = CountVectorizer(

        stop_words=CUSTOM_STOPWORDS,

        ngram_range=(1, 2),

        lowercase=True
    )

    unigram_analyzer = (
        coherence_vectorizer.build_tokenizer()
    )

    preprocessor = (
        coherence_vectorizer.build_preprocessor()
    )

    coherence_texts = []

    for document in tqdm(

        docs,

        desc="Tokenizing coherence corpus",

        total=n_topic_documents
    ):

        tokens = [

            token

            for token in unigram_analyzer(
                preprocessor(document)
            )

            if token not in CUSTOM_STOPWORDS_SET
        ]

        ordered_tokens = []

        for i, token in enumerate(tokens):

            ordered_tokens.append(
                token
            )

            if i < len(tokens) - 1:

                ordered_tokens.append(
                    token + " " + tokens[i + 1]
                )

        coherence_texts.append(
            ordered_tokens
        )

    coherence_dictionary = Dictionary(
        coherence_texts
    )

else:

    print(
        "\nReusing coherence corpus from Cell 16-B."
    )

assert len(
    coherence_texts
) == n_topic_documents

print(
    f"Reference documents: "
    f"{len(coherence_texts):,}"
)

print(
    f"Dictionary size: "
    f"{len(coherence_dictionary):,}"
)

# ==================================================
# 7. Common silhouette sample
# ==================================================

rng = np.random.default_rng(
    RANDOM_STATE
)

silhouette_sample_indices = np.sort(

    rng.choice(

        n_topic_documents,

        size=min(
            SILHOUETTE_SAMPLE_SIZE,
            n_topic_documents
        ),

        replace=False
    )
)

print(
    f"\nSilhouette reference sample: "
    f"{len(silhouette_sample_indices):,}"
)

# ==================================================
# 8. Topic representation extraction
# ==================================================

def extract_topic_words(topic_model):

    topic_word_lists = {}

    for topic_id in sorted(
        topic_model.get_topics()
    ):

        if topic_id == -1:
            continue

        representation = (
            topic_model.get_topic(
                topic_id
            )
        )

        if not representation:
            continue

        words = [

            word

            for word, score in representation

            if word
            and word.strip()
            and score > 0

        ][:TOP_N_WORDS]

        if words:

            topic_word_lists[
                int(topic_id)
            ] = words

    return topic_word_lists


# ==================================================
# 9. Topic coherence
# ==================================================

def calculate_topic_coherence(
    topic_word_lists
):

    valid_topics = []

    total_words = 0
    covered_words = 0

    for words in topic_word_lists.values():

        total_words += len(words)

        valid_words = [

            word

            for word in words

            if word in coherence_dictionary.token2id
        ]

        covered_words += len(
            valid_words
        )

        if len(valid_words) >= 2:

            valid_topics.append(
                valid_words
            )

    word_coverage = (

        covered_words

        / max(total_words, 1)

        * 100
    )

    if not valid_topics:

        return (
            np.nan,
            word_coverage,
            0
        )

    coherence_model = CoherenceModel(

        topics=valid_topics,

        texts=coherence_texts,

        dictionary=coherence_dictionary,

        coherence="c_v",

        window_size=COHERENCE_WINDOW_SIZE,

        processes=COHERENCE_PROCESSES
    )

    coherence_value = (
        coherence_model.get_coherence()
    )

    del coherence_model

    gc.collect()

    return (

        float(coherence_value),

        float(word_coverage),

        len(valid_topics)
    )


# ==================================================
# 10. Topic diversity
# ==================================================

def calculate_topic_diversity(
    topic_word_lists
):

    all_words = [

        word

        for words in topic_word_lists.values()

        for word in words
    ]

    if not all_words:

        return np.nan

    return (

        len(set(all_words))

        / len(all_words)
    )


# ==================================================
# 11. Silhouette score
# ==================================================

def calculate_candidate_silhouette(
    labels,
    sample_indices
):

    sampled_labels = labels[
        sample_indices
    ]

    valid_indices = sample_indices[
        sampled_labels != -1
    ]

    valid_labels = labels[
        valid_indices
    ]

    n_valid_topics = len(
        np.unique(valid_labels)
    )

    if (

        n_valid_topics < 2

        or n_valid_topics >= len(valid_labels)
    ):

        return (
            np.nan,
            len(valid_indices)
        )

    score = silhouette_score(

        selected_embeddings[
            valid_indices
        ],

        valid_labels,

        metric="cosine"
    )

    return (

        float(score),

        len(valid_indices)
    )


# ==================================================
# 12. Topic centroid similarity
# ==================================================

def calculate_topic_centroids(
    labels
):

    valid_topics = sorted(
        set(labels) - {-1}
    )

    centroids = []

    for topic_id in valid_topics:

        centroid = selected_embeddings[

            labels == topic_id

        ].mean(

            axis=0,

            dtype=np.float64
        )

        norm = np.linalg.norm(
            centroid
        )

        if norm == 0:

            raise ValueError(
                f"Zero-norm centroid: {topic_id}"
            )

        centroids.append(
            centroid / norm
        )

    return (

        valid_topics,

        np.asarray(centroids)
    )


def calculate_intertopic_similarity(
    labels
):

    valid_topics, centroids = (
        calculate_topic_centroids(
            labels
        )
    )

    if len(valid_topics) < 2:

        return (
            np.nan,
            np.nan,
            np.nan,
            None,
            valid_topics
        )

    similarity_matrix = np.clip(

        centroids @ centroids.T,

        -1.0,

        1.0
    )

    upper_triangle = similarity_matrix[

        np.triu_indices(

            len(valid_topics),

            k=1
        )
    ]

    return (

        float(upper_triangle.mean()),

        float(np.median(upper_triangle)),

        float(upper_triangle.max()),

        similarity_matrix,

        valid_topics
    )


# ==================================================
# 13. Metric cache configuration
# ==================================================

metric_configuration = {

    "dataset_fingerprint":
        dataset_fingerprint,

    "embedding_fingerprint":
        embedding_fingerprint,

    "top_n_words":
        TOP_N_WORDS,

    "coherence":
        "c_v",

    "coherence_window_size":
        COHERENCE_WINDOW_SIZE,

    "coherence_reference":
        "ordered_unigrams_bigrams_v1",

    "silhouette_metric":
        "cosine",

    "silhouette_sample_size":
        SILHOUETTE_SAMPLE_SIZE,

    "silhouette_random_state":
        RANDOM_STATE,

    "stopwords":
        CUSTOM_STOPWORDS,

    "package_versions": {

        package: version(package)

        for package in [

            "bertopic",

            "gensim",

            "scikit-learn",

            "numpy"
        ]
    }
}


def get_metric_metadata(
    model_id,
    labels,
    topic_word_lists
):

    label_fingerprint = hashlib.sha256(

        np.ascontiguousarray(
            labels,
            dtype=np.int32
        ).tobytes()

    ).hexdigest()

    word_fingerprint = hashlib.sha256(

        json.dumps(

            topic_word_lists,

            sort_keys=True,

            ensure_ascii=False

        ).encode("utf-8")

    ).hexdigest()

    return {

        **metric_configuration,

        "model_id":
            model_id,

        "min_cluster_size":
            MODEL_CONFIGS[model_id],

        "label_fingerprint":
            label_fingerprint,

        "topic_word_fingerprint":
            word_fingerprint
    }


# ==================================================
# 14. Evaluate eight candidate models
# ==================================================

evaluation_records = []

total_start_time = time.perf_counter()

for model_id in MODEL_IDS:

    print("\n" + "=" * 75)

    print(
        f"EVALUATING {model_id}"
    )

    print("=" * 75)

    start_time = time.perf_counter()

    labels = np.asarray(

        candidate_topic_labels[model_id],

        dtype=np.int32
    )

    topic_model = joblib.load(

        candidate_model_paths[model_id]
    )

    assert np.array_equal(

        np.asarray(topic_model.topics_),

        labels
    )

    topic_word_lists = extract_topic_words(
        topic_model
    )

    metric_metadata = get_metric_metadata(

        model_id,

        labels,

        topic_word_lists
    )

    metric_cache_path = (

        CANDIDATE_EVALUATION_DIR

        / f"{model_id}_Metrics.json"
    )

    cached_metrics = None

    if (

        not FORCE_RECOMPUTE_METRICS

        and metric_cache_path.exists()
    ):

        try:

            with open(

                metric_cache_path,

                "r",

                encoding="utf-8"

            ) as f:

                cached_data = json.load(f)

            if (

                cached_data["metadata"]

                == metric_metadata
            ):

                cached_metrics = (
                    cached_data["metrics"]
                )

        except (
            OSError,
            ValueError,
            KeyError,
            TypeError
        ):

            cached_metrics = None

    if cached_metrics is not None:

        metrics = cached_metrics

        print("Valid metric cache loaded.")

    else:

        # ------------------------------------------
        # Topic coherence
        # ------------------------------------------

        print(
            "Calculating topic coherence..."
        )

        (
            coherence_cv,
            word_coverage,
            coherence_topics

        ) = calculate_topic_coherence(
            topic_word_lists
        )

        # ------------------------------------------
        # Topic diversity
        # ------------------------------------------

        topic_diversity = (
            calculate_topic_diversity(
                topic_word_lists
            )
        )

        # ------------------------------------------
        # Silhouette score
        # ------------------------------------------

        print(
            "Calculating silhouette score..."
        )

        (
            silhouette,
            silhouette_n

        ) = calculate_candidate_silhouette(

            labels,

            silhouette_sample_indices
        )

        # ------------------------------------------
        # Inter-topic similarity
        # ------------------------------------------

        print(
            "Calculating inter-topic similarity..."
        )

        (
            mean_similarity,
            median_similarity,
            max_similarity,
            similarity_matrix,
            valid_topics

        ) = calculate_intertopic_similarity(
            labels
        )

        if similarity_matrix is not None:

            pd.DataFrame(

                similarity_matrix,

                index=valid_topics,

                columns=valid_topics

            ).to_csv(

                CANDIDATE_EVALUATION_DIR

                / f"{model_id}_Topic_Similarity.csv",

                encoding="utf-8-sig"
            )

        metrics = {

            "Model":
                model_id,

            "Topic_coherence_Cv":
                coherence_cv,

            "Coherence_word_coverage_percent":
                word_coverage,

            "Coherence_evaluated_topics":
                coherence_topics,

            "Topic_diversity":
                topic_diversity,

            "Silhouette_score":
                silhouette,

            "Silhouette_sample_documents":
                silhouette_n,

            "Mean_intertopic_similarity":
                mean_similarity,

            "Median_intertopic_similarity":
                median_similarity,

            "Maximum_intertopic_similarity":
                max_similarity,

            "Evaluation_minutes":
                (
                    time.perf_counter()
                    - start_time
                ) / 60
        }

        temporary_path = (
            metric_cache_path.with_suffix(
                ".tmp.json"
            )
        )

        with open(

            temporary_path,

            "w",

            encoding="utf-8"

        ) as f:

            json.dump(

                {
                    "metadata":
                        metric_metadata,

                    "metrics":
                        metrics
                },

                f,

                indent=2,

                ensure_ascii=False
            )

        os.replace(

            temporary_path,

            metric_cache_path
        )

    evaluation_records.append(
        metrics
    )

    display(

        pd.DataFrame(
            [metrics]
        ).round(4)
    )

    pd.DataFrame(

        evaluation_records

    ).to_csv(

        TABLE_DIR

        / "BERTopic_Evaluation_Intermediate.csv",

        index=False,

        encoding="utf-8-sig"
    )

    del topic_model

    gc.collect()

df_candidate_metrics = pd.DataFrame(
    evaluation_records
)

# ==================================================
# 15. Merge candidate statistics
# ==================================================

df_candidate_evaluation = (

    df_candidate_summary.merge(

        df_candidate_metrics,

        on="Model",

        how="left",

        validate="one_to_one"
    )
)

print("\n[Initial quantitative evaluation]")

display(

    df_candidate_evaluation[

        [
            "Model",
            "Number_of_topics",
            "Topic_coherence_Cv",
            "Topic_diversity",
            "Outlier_ratio_percent",
            "Silhouette_score",
            "Topic_size_CV",
            "Mean_intertopic_similarity",
            "Largest_topic_share_percent"
        ]

    ].round(4)
)

# ==================================================
# 16. Shared UMAP for stability analysis
# ==================================================

# Cell 16-B retained the full model for seed 42,
# but only topic labels for seeds 123 and 2026.
#
# Therefore, UMAP coordinates for the additional
# seeds must be reconstructed once per seed.
#
# No SentenceTransformer embedding recalculation.

def get_seed_umap_embeddings(seed):

    if seed == RANDOM_STATE:

        return shared_umap_embeddings

    umap_path = (

        STABILITY_DIR

        / f"E2_UMAP_Seed_{seed}.npy"
    )

    metadata_path = (

        STABILITY_DIR

        / f"E2_UMAP_Seed_{seed}_Metadata.json"
    )

    expected_metadata = {

        "seed":
            seed,

        "dataset_fingerprint":
            dataset_fingerprint,

        "embedding_fingerprint":
            embedding_fingerprint,

        "n_neighbors":
            15,

        "n_components":
            5,

        "min_dist":
            0.0,

        "metric":
            "cosine",

        "n_jobs":
            1,

        "low_memory":
            True,

        "umap_version":
            version("umap-learn"),

        "numpy_version":
            version("numpy")
    }

    if (

        not FORCE_RECOMPUTE_STABILITY

        and umap_path.exists()

        and metadata_path.exists()
    ):

        try:

            with open(

                metadata_path,

                "r",

                encoding="utf-8"

            ) as f:

                saved_metadata = json.load(f)

            if saved_metadata == expected_metadata:

                reduced = np.load(

                    umap_path,

                    allow_pickle=False
                )

                if (

                    reduced.shape
                    == (n_topic_documents, 5)

                    and reduced.dtype
                    == np.float32

                    and np.isfinite(reduced).all()
                ):

                    print(
                        f"Loading cached UMAP: seed={seed}"
                    )

                    return reduced

        except (
            OSError,
            ValueError,
            KeyError,
            TypeError
        ):

            pass

    print("\n" + "=" * 75)

    print(
        f"GENERATING SHARED UMAP — SEED {seed}"
    )

    print("=" * 75)

    random.seed(seed)
    np.random.seed(seed)

    umap_model = UMAP(

        n_neighbors=15,

        n_components=5,

        min_dist=0.0,

        metric="cosine",

        random_state=seed,

        low_memory=True,

        n_jobs=1,

        verbose=True
    )

    reduced = np.asarray(

        umap_model.fit_transform(
            selected_embeddings
        ),

        dtype=np.float32
    )

    assert reduced.shape == (

        n_topic_documents,

        5
    )

    assert np.isfinite(
        reduced
    ).all()

    temporary_array_path = (
        umap_path.with_suffix(".tmp.npy")
    )

    temporary_metadata_path = (
        metadata_path.with_suffix(".tmp.json")
    )

    np.save(

        temporary_array_path,

        reduced,

        allow_pickle=False
    )

    with open(

        temporary_metadata_path,

        "w",

        encoding="utf-8"

    ) as f:

        json.dump(

            expected_metadata,

            f,

            indent=2
        )

    if metadata_path.exists():

        metadata_path.unlink()

    os.replace(

        temporary_array_path,

        umap_path
    )

    os.replace(

        temporary_metadata_path,

        metadata_path
    )

    del umap_model

    gc.collect()

    return reduced


# ==================================================
# 17. HDBSCAN stability model
# ==================================================

# Only cluster labels are required for ARI.
#
# Topic ID numbering may differ from BERTopic,
# but ARI is invariant to cluster-label permutation.

def get_stability_labels(

    model_id,

    seed,

    reduced_embeddings,

    hdbscan_memory
):

    if seed == RANDOM_STATE:

        return np.asarray(

            candidate_topic_labels[model_id],

            dtype=np.int32
        )

    min_cluster_size = MODEL_CONFIGS[
        model_id
    ]

    label_path = (

        STABILITY_DIR

        / f"{model_id}_Seed_{seed}_Labels.npy"
    )

    metadata_path = (

        STABILITY_DIR

        / f"{model_id}_Seed_{seed}_Metadata.json"
    )

    umap_hash = hashlib.sha256(

        memoryview(

            np.ascontiguousarray(
                reduced_embeddings
            )

        ).cast("B")

    ).hexdigest()

    expected_metadata = {

        "model":
            model_id,

        "seed":
            seed,

        "dataset_fingerprint":
            dataset_fingerprint,

        "embedding_fingerprint":
            embedding_fingerprint,

        "umap_fingerprint":
            umap_hash,

        "min_cluster_size":
            min_cluster_size,

        "min_samples":
            10,

        "metric":
            "euclidean",

        "cluster_selection_method":
            "eom",

        "hdbscan_version":
            version("hdbscan")
    }

    if (

        not FORCE_RECOMPUTE_STABILITY

        and label_path.exists()

        and metadata_path.exists()
    ):

        try:

            with open(

                metadata_path,

                "r",

                encoding="utf-8"

            ) as f:

                saved_metadata = json.load(f)

            if saved_metadata == expected_metadata:

                labels = np.load(

                    label_path,

                    allow_pickle=False
                )

                if (

                    labels.shape
                    == (n_topic_documents,)

                    and np.issubdtype(
                        labels.dtype,
                        np.integer
                    )

                    and np.all(labels >= -1)
                ):

                    print(
                        f"{model_id}, seed={seed}: cached"
                    )

                    return labels

        except (
            OSError,
            ValueError,
            KeyError,
            TypeError
        ):

            pass

    hdbscan_model = HDBSCAN(

        min_cluster_size=min_cluster_size,

        min_samples=10,

        metric="euclidean",

        cluster_selection_method="eom",

        prediction_data=False,

        core_dist_n_jobs=-1,

        memory=hdbscan_memory
    )

    labels = np.asarray(

        hdbscan_model.fit_predict(
            reduced_embeddings
        ),

        dtype=np.int32
    )

    assert labels.shape == (
        n_topic_documents,
    )

    assert np.all(labels >= -1)

    temporary_label_path = (
        label_path.with_suffix(".tmp.npy")
    )

    temporary_metadata_path = (
        metadata_path.with_suffix(".tmp.json")
    )

    np.save(

        temporary_label_path,

        labels,

        allow_pickle=False
    )

    with open(

        temporary_metadata_path,

        "w",

        encoding="utf-8"

    ) as f:

        json.dump(

            expected_metadata,

            f,

            indent=2
        )

    if metadata_path.exists():

        metadata_path.unlink()

    os.replace(

        temporary_label_path,

        label_path
    )

    os.replace(

        temporary_metadata_path,

        metadata_path
    )

    print(

        f"{model_id}, seed={seed}: "

        f"{len(set(labels) - {-1})} topics, "

        f"{np.mean(labels == -1) * 100:.2f}% outliers"
    )

    del hdbscan_model

    gc.collect()

    return labels


# ==================================================
# 18. Generate stability labels
# ==================================================

candidate_seed_labels = {

    model_id: {

        RANDOM_STATE:

            np.asarray(

                candidate_topic_labels[model_id],

                dtype=np.int32
            )
    }

    for model_id in MODEL_IDS
}

stability_run_records = []

if RUN_STABILITY_ANALYSIS:

    for seed in STABILITY_SEEDS:

        print("\n" + "=" * 75)

        print(
            f"STABILITY ANALYSIS — SEED {seed}"
        )

        print("=" * 75)

        reduced_embeddings = (
            get_seed_umap_embeddings(
                seed
            )
        )

        seed_cache_dir = (

            STABILITY_DIR

            / f"HDBSCAN_Cache_Seed_{seed}"
        )

        seed_cache_dir.mkdir(

            parents=True,

            exist_ok=True
        )

        seed_hdbscan_memory = joblib.Memory(

            location=str(seed_cache_dir),

            verbose=0
        )

        for model_id in MODEL_IDS:

            labels = get_stability_labels(

                model_id,

                seed,

                reduced_embeddings,

                seed_hdbscan_memory
            )

            candidate_seed_labels[
                model_id
            ][seed] = labels

            stability_run_records.append({

                "Model":
                    model_id,

                "Seed":
                    seed,

                "Number_of_topics":
                    len(set(labels) - {-1}),

                "Assigned_documents":
                    int(np.sum(labels != -1)),

                "Outlier_documents":
                    int(np.sum(labels == -1)),

                "Outlier_ratio_percent":
                    np.mean(labels == -1) * 100
            })

        del reduced_embeddings

        gc.collect()

    df_candidate_stability_runs = pd.DataFrame(
        stability_run_records
    )

    print("\n[Seed-wise clustering results]")

    display(

        df_candidate_stability_runs.round(4)
    )

# ==================================================
# 19. Validate M3 stability against Cell 16-B
# ==================================================

# M3 has exactly the same configuration as E2.
# Reconstructed clustering should agree with
# the previous E2 runs.
#
# Compare using ARI because raw cluster IDs
# and BERTopic topic IDs may differ.

m3_reproducibility_records = []

if RUN_STABILITY_ANALYSIS:

    for seed in STABILITY_SEEDS:

        original_label_path = (

            EMBEDDING_EVALUATION_DIR

            / f"E2_Seed_{seed}_Labels.npy"
        )

        original_metadata_path = (

            EMBEDDING_EVALUATION_DIR

            / f"E2_Seed_{seed}_Metadata.json"
        )

        if not (

            original_label_path.exists()

            and original_metadata_path.exists()
        ):

            continue

        with open(

            original_metadata_path,

            "r",

            encoding="utf-8"

        ) as f:

            original_metadata = json.load(f)

        if (

            original_metadata.get(
                "dataset_fingerprint"
            ) != dataset_fingerprint

            or original_metadata.get(
                "embedding_fingerprint"
            ) != embedding_fingerprint
        ):

            print(
                f"Skipping incompatible E2 cache: {seed}"
            )

            continue

        original_labels = np.load(

            original_label_path,

            allow_pickle=False
        )

        reconstructed_labels = (

            candidate_seed_labels["M3"][seed]
        )

        ari = adjusted_rand_score(

            original_labels,

            reconstructed_labels
        )

        outlier_agreement = np.mean(

            (original_labels == -1)

            ==

            (reconstructed_labels == -1)
        )

        m3_reproducibility_records.append({

            "Seed":
                seed,

            "ARI_original_vs_reconstructed":
                ari,

            "Outlier_agreement_percent":
                outlier_agreement * 100
        })

    df_m3_reproducibility = pd.DataFrame(
        m3_reproducibility_records
    )

    print("\n[M3 reproducibility diagnostics]")

    display(

        df_m3_reproducibility.round(6)
    )

    if not df_m3_reproducibility.empty:

        if not np.allclose(

            df_m3_reproducibility[
                "ARI_original_vs_reconstructed"
            ],

            1.0,

            atol=1e-6
        ):

            print(

                "\nWARNING: Reconstructed M3 "

                "does not exactly reproduce all "

                "previous E2 assignments. "

                "Inspect before final model selection."
            )

# ==================================================
# 20. Pairwise stability analysis
# ==================================================

stability_records = []

stability_summary_records = []

if RUN_STABILITY_ANALYSIS:

    for model_id in MODEL_IDS:

        all_ari_values = []

        assigned_ari_values = []

        common_coverage_values = []

        for seed_1, seed_2 in combinations(

            STABILITY_SEEDS,

            2
        ):

            labels_1 = (

                candidate_seed_labels[
                    model_id
                ][seed_1]
            )

            labels_2 = (

                candidate_seed_labels[
                    model_id
                ][seed_2]
            )

            ari_all = adjusted_rand_score(

                labels_1,

                labels_2
            )

            common_mask = (

                (labels_1 != -1)

                &

                (labels_2 != -1)
            )

            common_n = int(
                common_mask.sum()
            )

            common_percent = (

                common_n

                / n_topic_documents

                * 100
            )

            if (

                common_n > 1

                and len(
                    np.unique(
                        labels_1[common_mask]
                    )
                ) > 1

                and len(
                    np.unique(
                        labels_2[common_mask]
                    )
                ) > 1
            ):

                ari_assigned = adjusted_rand_score(

                    labels_1[common_mask],

                    labels_2[common_mask]
                )

            else:

                ari_assigned = np.nan

            all_ari_values.append(
                ari_all
            )

            assigned_ari_values.append(
                ari_assigned
            )

            common_coverage_values.append(
                common_percent
            )

            stability_records.append({

                "Model":
                    model_id,

                "Seed_1":
                    seed_1,

                "Seed_2":
                    seed_2,

                "ARI_all_documents":
                    ari_all,

                "ARI_common_assigned":
                    ari_assigned,

                "Common_assigned_documents":
                    common_n,

                "Common_assigned_percent":
                    common_percent
            })

        stability_summary_records.append({

            "Model":
                model_id,

            "Stability_ARI_mean":
                np.mean(all_ari_values),

            "Stability_ARI_SD":
                np.std(
                    all_ari_values,
                    ddof=1
                ),

            "Stability_ARI_min":
                np.min(all_ari_values),

            "Stability_assigned_ARI_mean":
                np.nanmean(
                    assigned_ari_values
                ),

            "Stability_assigned_ARI_SD":
                np.nanstd(
                    assigned_ari_values,
                    ddof=1
                ),

            "Stability_assigned_ARI_min":
                np.nanmin(
                    assigned_ari_values
                ),

            "Stability_common_coverage_percent":
                np.mean(
                    common_coverage_values
                )
        })

    df_candidate_stability = pd.DataFrame(
        stability_records
    )

    df_candidate_stability_summary = pd.DataFrame(
        stability_summary_records
    )

    df_candidate_evaluation = (

        df_candidate_evaluation.merge(

            df_candidate_stability_summary,

            on="Model",

            how="left",

            validate="one_to_one"
        )
    )

else:

    for column in [

        "Stability_ARI_mean",

        "Stability_ARI_SD",

        "Stability_ARI_min",

        "Stability_assigned_ARI_mean",

        "Stability_assigned_ARI_SD",

        "Stability_assigned_ARI_min",

        "Stability_common_coverage_percent"
    ]:

        df_candidate_evaluation[
            column
        ] = np.nan

# ==================================================
# 21. Common assigned-document sensitivity analysis
# ==================================================

# The primary silhouette score excludes each
# model's outliers independently.
#
# As a sensitivity analysis, evaluate all models
# on the same documents assigned by every model.

common_assigned_mask = np.ones(

    n_topic_documents,

    dtype=bool
)

for model_id in MODEL_IDS:

    common_assigned_mask &= (

        candidate_topic_labels[model_id]

        != -1
    )

common_assigned_indices = np.flatnonzero(
    common_assigned_mask
)

common_rng = np.random.default_rng(
    RANDOM_STATE
)

common_sample_indices = np.sort(

    common_rng.choice(

        common_assigned_indices,

        size=min(

            SILHOUETTE_SAMPLE_SIZE,

            len(common_assigned_indices)
        ),

        replace=False
    )
)

common_silhouette_records = []

for model_id in MODEL_IDS:

    score, sample_n = (
        calculate_candidate_silhouette(

            candidate_topic_labels[model_id],

            common_sample_indices
        )
    )

    common_silhouette_records.append({

        "Model":
            model_id,

        "Common_sample_silhouette":
            score,

        "Common_sample_documents":
            sample_n,

        "All_model_common_assigned_percent":
            common_assigned_mask.mean() * 100
    })

df_common_silhouette = pd.DataFrame(
    common_silhouette_records
)

df_candidate_evaluation = (

    df_candidate_evaluation.merge(

        df_common_silhouette,

        on="Model",

        how="left",

        validate="one_to_one"
    )
)

print("\n[Common-document silhouette sensitivity]")

display(
    df_common_silhouette.round(4)
)

# ==================================================
# 22. Pareto-based model evaluation
# ==================================================

# No arbitrary weighted composite score.
#
# Number of topics, topic-size CV and largest
# topic share are treated as structural
# diagnostics rather than universal objectives.

metric_directions = {

    "Topic_coherence_Cv":
        1,

    "Topic_diversity":
        1,

    "Silhouette_score":
        1,

    "Outlier_ratio_percent":
        -1,

    "Mean_intertopic_similarity":
        -1
}

if RUN_STABILITY_ANALYSIS:

    metric_directions[
        "Stability_ARI_mean"
    ] = 1

pareto_metrics = list(
    metric_directions.keys()
)

pareto_values = (

    df_candidate_evaluation[
        pareto_metrics
    ]

    .to_numpy(
        dtype=float,
        copy=True
    )
)

directions = np.asarray([

    metric_directions[metric]

    for metric in pareto_metrics
])

pareto_values *= directions

pareto_status = []

dominating_models = []

for i in range(
    len(df_candidate_evaluation)
):

    if not np.isfinite(
        pareto_values[i]
    ).all():

        pareto_status.append(
            "Not evaluable"
        )

        dominating_models.append("")

        continue

    dominated_by = []

    for j in range(
        len(df_candidate_evaluation)
    ):

        if i == j:
            continue

        if not np.isfinite(
            pareto_values[j]
        ).all():

            continue

        at_least_as_good = np.all(

            pareto_values[j]

            >= pareto_values[i]
        )

        strictly_better = np.any(

            pareto_values[j]

            > pareto_values[i]
        )

        if (

            at_least_as_good

            and strictly_better
        ):

            dominated_by.append(

                df_candidate_evaluation.iloc[j][
                    "Model"
                ]
            )

    pareto_status.append(

        "Dominated"

        if dominated_by

        else "Non-dominated"
    )

    dominating_models.append(

        ", ".join(dominated_by)
    )

df_candidate_evaluation[
    "Pareto_status"
] = pareto_status

df_candidate_evaluation[
    "Dominated_by"
] = dominating_models

# ==================================================
# 23. Metric-wise ranks
# ==================================================

for metric, direction in (
    metric_directions.items()
):

    df_candidate_evaluation[

        f"{metric}_rank"

    ] = (

        df_candidate_evaluation[metric]

        .rank(

            ascending=(
                direction == -1
            ),

            method="min"
        )
    )

# ==================================================
# 24. Final quantitative evaluation table
# ==================================================

evaluation_columns = [

    "Model",

    "Min_cluster_size",

    "Number_of_topics",

    "Topic_coherence_Cv",

    "Topic_diversity",

    "Outlier_ratio_percent",

    "Silhouette_score",

    "Topic_size_CV",

    "Mean_intertopic_similarity",

    "Stability_ARI_mean",

    "Stability_assigned_ARI_mean",

    "Largest_topic_share_percent",

    "Pareto_status"
]

df_candidate_evaluation_summary = (

    df_candidate_evaluation[
        evaluation_columns
    ]

    .copy()
)

print("\n" + "=" * 75)

print(
    "FINAL BERTOPIC CANDIDATE EVALUATION"
)

print("=" * 75)

display(

    df_candidate_evaluation_summary.round(4)
)

# ==================================================
# 25. Quality-control diagnostics
# ==================================================

print("\n[Coherence and silhouette diagnostics]")

display(

    df_candidate_evaluation[

        [
            "Model",

            "Number_of_topics",

            "Coherence_evaluated_topics",

            "Coherence_word_coverage_percent",

            "Silhouette_sample_documents",

            "Common_sample_silhouette",

            "Common_sample_documents"
        ]

    ].round(4)
)

if RUN_STABILITY_ANALYSIS:

    print("\n[Model stability summary]")

    display(

        df_candidate_stability_summary.round(4)
    )

# ==================================================
# 26. Figure 5 configuration
# ==================================================

plt.rcParams.update({

    "font.family":
        "Arial",

    "font.size":
        11,

    "axes.labelsize":
        14,

    "axes.labelweight":
        "bold",

    "axes.linewidth":
        1.0,

    "figure.dpi":
        150,

    "axes.unicode_minus":
        False
})

FIGSIZE = (
    5.5,
    4
)

plot_data = (

    df_candidate_evaluation

    .set_index("Model")

    .loc[MODEL_IDS]

    .reset_index()
)

# Use one color per evaluation metric.
# Do not highlight a selected model yet.

FIGURE_COLORS = {

    "Number_of_topics":
        "#B1B1B1",

    "Topic_coherence_Cv":
        "#79A9D1",

    "Topic_diversity":
        "#91BE8B",

    "Outlier_ratio_percent":
        "#D989A6",

    "Silhouette_score":
        "#A99ACB",

    "Topic_size_CV":
        "#E5B879",

    "Mean_intertopic_similarity":
        "#7BBEBB",

    "Stability_ARI_mean":
        "#79A9D1",

    "Largest_topic_share_percent":
        "#C45A54"
}

# ==================================================
# 27. Figure 5 plotting function
# ==================================================

def plot_candidate_metric(

    metric,

    ylabel,

    ylim=None,

    yticks=None,

    decimals=3,

    error_metric=None,

    color=None
):

    values = plot_data[
        metric
    ].to_numpy(dtype=float)

    if not np.isfinite(values).any():

        print(
            f"Metric unavailable: {metric}"
        )

        return

    x = np.arange(
        len(MODEL_IDS)
    )

    fig, ax = plt.subplots(
        figsize=FIGSIZE
    )

    yerr = None

    if error_metric is not None:

        yerr = plot_data[
            error_metric
        ].to_numpy(dtype=float)

    if color is None:

        color = FIGURE_COLORS.get(

            metric,

            "#B1B1B1"
        )

    bars = ax.bar(

        x,

        values,

        color=color,

        edgecolor="black",

        linewidth=0.8,

        width=0.65,

        yerr=yerr,

        capsize=3 if yerr is not None else 0,

        error_kw={

            "elinewidth":
                1.0,

            "capthick":
                1.0,

            "ecolor":
                "black"
        }
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        MODEL_IDS
    )

    ax.set_ylabel(
        ylabel
    )

    ax.set_xlabel(
        "BERTopic model"
    )

    if ylim is not None:

        ax.set_ylim(ylim)

    else:

        finite_values = values[
            np.isfinite(values)
        ]

        lower = min(

            0.0,

            finite_values.min()
        )

        upper = max(

            0.01,

            finite_values.max()
        )

        span = upper - lower

        ax.set_ylim(

            lower - span * 0.15
            if lower < 0
            else 0,

            upper + span * 0.20
        )

    if yticks is not None:

        ax.set_yticks(
            yticks
        )

    y_min, y_max = ax.get_ylim()

    offset = (

        y_max - y_min

    ) * 0.025

    for i, (bar, value) in enumerate(

        zip(bars, values)
    ):

        if not np.isfinite(value):
            continue

        error_offset = (

            yerr[i]

            if yerr is not None
            and np.isfinite(yerr[i])

            else 0.0
        )

        label_y = (

            value + error_offset + offset

            if value >= 0

            else value - error_offset - offset
        )

        ax.text(

            bar.get_x()
            + bar.get_width() / 2,

            label_y,

            f"{value:.{decimals}f}",

            ha="center",

            va="bottom"
            if value >= 0
            else "top",

            fontsize=9
        )

    ax.tick_params(

        axis="both",

        labelsize=11,

        direction="out",

        width=1.0
    )

    ax.grid(False)

    ax.minorticks_off()

    for spine in ax.spines.values():

        spine.set_visible(True)

        spine.set_linewidth(1.0)

    plt.tight_layout()

    # No title, panel label or figure saving.
    plt.show()


# ==================================================
# 28. Fig. 5a — Number of topics
# ==================================================

plot_candidate_metric(

    metric="Number_of_topics",

    ylabel="Number of topics",

    ylim=(0, 210),

    yticks=np.arange(0, 201, 40),

    decimals=0
)

# ==================================================
# 29. Fig. 5b — Topic coherence
# ==================================================

plot_candidate_metric(

    metric="Topic_coherence_Cv",

    ylabel="Topic coherence ($C_v$)",

    ylim=(0, 1.1),

    yticks=np.arange(0, 1.01, 0.2),

    decimals=3
)

# ==================================================
# 30. Fig. 5c — Topic diversity
# ==================================================

plot_candidate_metric(

    metric="Topic_diversity",

    ylabel="Topic diversity",

    ylim=(0, 1.1),

    yticks=np.arange(0, 1.01, 0.2),

    decimals=3
)

# ==================================================
# 31. Fig. 5d — Outlier ratio
# ==================================================

plot_candidate_metric(

    metric="Outlier_ratio_percent",

    ylabel="Outlier ratio (%)",

    ylim=(0, 35),

    yticks=np.arange(0, 36, 7),

    decimals=2
)

# ==================================================
# 32. Fig. 5e — Silhouette score
# ==================================================

plot_candidate_metric(

    metric="Silhouette_score",

    ylabel="Silhouette score",

    decimals=3
)

# ==================================================
# 33. Fig. 5f — Topic-size CV
# ==================================================

plot_candidate_metric(

    metric="Topic_size_CV",

    ylabel="Topic-size CV",

    ylim=(0, 2.5),

    yticks=np.arange(0, 2.51, 0.5),

    decimals=3
)

# ==================================================
# 34. Fig. 5g — Inter-topic similarity
# ==================================================

plot_candidate_metric(

    metric="Mean_intertopic_similarity",

    ylabel="Mean inter-topic cosine similarity",

    ylim=(-1, 1.1),

    yticks=np.arange(-1, 1.01, 0.4),

    decimals=3
)

# ==================================================
# 35. Fig. 5h — Model stability
# ==================================================

if RUN_STABILITY_ANALYSIS:

    stability_means = plot_data[
        "Stability_ARI_mean"
    ].to_numpy(dtype=float)

    stability_sd = plot_data[
        "Stability_ARI_SD"
    ].to_numpy(dtype=float)

    stability_lower = min(

        -0.1,

        np.nanmin(
            stability_means - stability_sd
        ) - 0.05
    )

    stability_upper = max(

        1.1,

        np.nanmax(
            stability_means + stability_sd
        ) + 0.08
    )

    plot_candidate_metric(

        metric="Stability_ARI_mean",

        ylabel="Model stability (ARI)",

        ylim=(
            stability_lower,
            stability_upper
        ),

        decimals=3,

        error_metric="Stability_ARI_SD"
    )

# ==================================================
# 36. Fig. 5i — Largest topic share
# ==================================================

plot_candidate_metric(

    metric="Largest_topic_share_percent",

    ylabel="Largest topic share (%)",

    ylim=(0, 70),

    yticks=np.arange(0, 71, 14),

    decimals=2
)

# ==================================================
# 37. Additional stability visualization
# ==================================================

# Supplementary diagnostic:
# pairwise ARI across random seeds.

if RUN_STABILITY_ANALYSIS:

    fig, ax = plt.subplots(
        figsize=(6.5, 4)
    )

    seed_pairs = list(

        combinations(
            STABILITY_SEEDS,
            2
        )
    )

    x = np.arange(
        len(MODEL_IDS)
    )

    width = 0.23

    seed_colors = [

        "#B1B1B1",

        "#79A9D1",

        "#91BE8B"
    ]

    for j, (seed_1, seed_2) in enumerate(
        seed_pairs
    ):

        pair_data = (

            df_candidate_stability.loc[

                (
                    df_candidate_stability["Seed_1"]
                    == seed_1
                )

                &

                (
                    df_candidate_stability["Seed_2"]
                    == seed_2
                )
            ]

            .set_index("Model")

            .loc[MODEL_IDS]
        )

        ax.bar(

            x + (j - 1) * width,

            pair_data[
                "ARI_common_assigned"
            ],

            width=width,

            color=seed_colors[j],

            edgecolor="black",

            linewidth=0.6,

            label=f"{seed_1}–{seed_2}"
        )

    ax.set_xticks(x)

    ax.set_xticklabels(
        MODEL_IDS
    )

    ax.set_xlabel(
        "BERTopic model"
    )

    ax.set_ylabel(
        "Assigned-document ARI"
    )

    ax.set_ylim(-0.1, 1.1)

    ax.legend(

        loc="upper center",

        bbox_to_anchor=(0.5, 1.14),

        ncol=3,

        frameon=False,

        fontsize=10
    )

    ax.grid(False)

    ax.minorticks_off()

    ax.tick_params(

        axis="both",

        direction="out",

        labelsize=11
    )

    for spine in ax.spines.values():

        spine.set_visible(True)

        spine.set_linewidth(1.0)

    plt.tight_layout()

    plt.show()

# ==================================================
# 38. Metric-wise best models
# ==================================================

print("\n" + "=" * 75)

print(
    "METRIC-WISE BEST CANDIDATE MODELS"
)

print("=" * 75)

best_metric_records = []

for metric, direction in (
    metric_directions.items()
):

    valid_results = (

        df_candidate_evaluation.dropna(

            subset=[metric]
        )
    )

    if valid_results.empty:
        continue

    best_value = (

        valid_results[metric].max()

        if direction == 1

        else valid_results[metric].min()
    )

    best_models = valid_results.loc[

        np.isclose(

            valid_results[metric],

            best_value,

            rtol=1e-9,

            atol=1e-12
        ),

        "Model"

    ].tolist()

    best_metric_records.append({

        "Metric":
            metric,

        "Preferred_direction":
            "Higher"
            if direction == 1
            else "Lower",

        "Best_model":
            ", ".join(best_models),

        "Best_value":
            best_value
    })

    print(

        f"{metric:<35}: "

        f"{', '.join(best_models)} "

        f"({best_value:.4f})"
    )

df_best_candidate_metrics = pd.DataFrame(
    best_metric_records
)

# ==================================================
# 39. Pareto non-dominated candidates
# ==================================================

df_pareto_candidates = (

    df_candidate_evaluation_summary.loc[

        df_candidate_evaluation_summary[
            "Pareto_status"
        ].eq("Non-dominated")
    ]

    .copy()
)

print("\n[Pareto non-dominated candidates]")

display(

    df_pareto_candidates.round(4)
)

# ==================================================
# 40. Topic concentration diagnostics
# ==================================================

# Inspect concentration without imposing
# an arbitrary exclusion threshold.

concentration_records = []

for model_id in MODEL_IDS:

    labels = np.asarray(

        candidate_topic_labels[model_id]
    )

    valid_labels = labels[
        labels != -1
    ]

    counts = np.asarray(

        list(
            Counter(
                valid_labels.tolist()
            ).values()
        ),

        dtype=float
    )

    if len(counts) == 0:

        concentration_records.append({

            "Model":
                model_id,

            "Largest_topic_share_percent":
                np.nan,

            "Top_3_topic_share_percent":
                np.nan,

            "HHI":
                np.nan,

            "Effective_number_of_topics":
                np.nan
        })

        continue

    shares = counts / counts.sum()

    sorted_shares = np.sort(
        shares
    )[::-1]

    hhi = np.sum(
        shares ** 2
    )

    effective_topics = (
        1.0 / hhi
    )

    concentration_records.append({

        "Model":
            model_id,

        "Largest_topic_share_percent":
            sorted_shares[0] * 100,

        "Top_3_topic_share_percent":
            sorted_shares[:3].sum() * 100,

        "HHI":
            hhi,

        "Effective_number_of_topics":
            effective_topics
    })

df_topic_concentration = pd.DataFrame(
    concentration_records
)

print("\n[Topic concentration diagnostics]")

display(

    df_topic_concentration.round(4)
)

# ==================================================
# 41. Export numerical results
# ==================================================

output_tables = {

    "BERTopic_Evaluation_All_Metrics.csv":
        df_candidate_evaluation,

    "BERTopic_Evaluation_Summary.csv":
        df_candidate_evaluation_summary,

    "BERTopic_Best_Metric_Models.csv":
        df_best_candidate_metrics,

    "BERTopic_Pareto_Candidates.csv":
        df_pareto_candidates,

    "BERTopic_Topic_Concentration.csv":
        df_topic_concentration,

    "BERTopic_Common_Silhouette.csv":
        df_common_silhouette
}

if RUN_STABILITY_ANALYSIS:

    output_tables.update({

        "BERTopic_Stability_Runs.csv":
            df_candidate_stability_runs,

        "BERTopic_Stability_Pairwise.csv":
            df_candidate_stability,

        "BERTopic_Stability_Summary.csv":
            df_candidate_stability_summary,

        "BERTopic_M3_Reproducibility.csv":
            df_m3_reproducibility
    })

for filename, table in (
    output_tables.items()
):

    table.to_csv(

        TABLE_DIR / filename,

        index=False,

        encoding="utf-8-sig"
    )

# ==================================================
# 42. Final validation
# ==================================================

assert len(

    df_candidate_evaluation

) == len(MODEL_IDS)

assert set(

    df_candidate_evaluation["Model"]

) == set(MODEL_IDS)

assert (

    df_candidate_evaluation[
        "Assigned_documents"
    ]

    +

    df_candidate_evaluation[
        "Outlier_documents"
    ]

    == n_topic_documents

).all()

assert (

    df_candidate_evaluation[
        "Outlier_ratio_percent"
    ]

    .between(0, 100)

).all()

assert (

    df_candidate_evaluation[
        "Largest_topic_share_percent"
    ]

    .dropna()

    .between(0, 100)

).all()

if RUN_STABILITY_ANALYSIS:

    assert len(

        df_candidate_stability

    ) == (

        len(MODEL_IDS)

        * len(
            list(
                combinations(
                    STABILITY_SEEDS,
                    2
                )
            )
        )
    )

# ==================================================
# 43. Prepare for final model selection
# ==================================================

# No automatic selection based on an
# arbitrary weighted score.

SELECTED_MODEL_ID = None

total_elapsed_minutes = (

    time.perf_counter()

    - total_start_time

) / 60

print("\n" + "=" * 75)

print(
    "BERTOPIC QUANTITATIVE EVALUATION COMPLETED"
)

print("=" * 75)

print(
    f"Documents: "
    f"{n_topic_documents:,}"
)

print(
    f"Candidate models: "
    f"{len(MODEL_IDS)}"
)

print(
    f"Embedding: "
    f"MiniLM-512"
)

print(
    f"Stability analysis: "
    f"{RUN_STABILITY_ANALYSIS}"
)

print(
    f"Random seeds: "
    f"{STABILITY_SEEDS}"
)

print(
    f"Pareto non-dominated models: "
    f"{len(df_pareto_candidates)}"
)

print(
    f"Elapsed time: "
    f"{total_elapsed_minutes:.2f} min"
)

print("\nFigure 5 panels displayed.")

print("Numerical results saved.")

print("No figures saved.")

print("Ready for Cell 19.")

print("Cell 18 completed successfully.")

gc.collect()

# %%
# ==================================================
# Cell 18-A. Publication-quality figures
#            with fixed dimensions
# ==================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.ticker import FormatStrFormatter
from matplotlib_inline.backend_inline import set_matplotlib_formats
from IPython.display import display

# ==================================================
# 1. Disable automatic image cropping
# ==================================================

_run_notebook_magic('matplotlib', 'inline')

_run_notebook_magic('config', "InlineBackend.print_figure_kwargs = {'bbox_inches': None}")

set_matplotlib_formats(
    "png",
    bbox_inches=None
)

plt.rcParams.update({

    "savefig.bbox": None,

    "savefig.pad_inches": 0,

    "figure.autolayout": False,

    "figure.constrained_layout.use": False
})

# ==================================================
# 2. Load existing evaluation results
# ==================================================

MODEL_IDS = [
    "M1", "M2", "M3", "M4",
    "M5", "M6", "M7", "M8"
]

if "df_candidate_evaluation" in globals():

    plot_data = df_candidate_evaluation.copy()

else:

    plot_data = pd.read_csv(
        TABLE_DIR
        / "BERTopic_Evaluation_All_Metrics.csv"
    )

assert plot_data["Model"].is_unique

plot_data = (
    plot_data
    .set_index("Model")
    .loc[MODEL_IDS]
    .reset_index()
)

# ==================================================
# 3. Nature-inspired color palette
# ==================================================

MODEL_COLORS = {

    "M1": "#4DBBD5",

    "M2": "#00A087",

    "M3": "#3C5488",

    "M4": "#E64B35",

    "M5": "#F39B7F",

    "M6": "#8491B4",

    "M7": "#91D1C2",

    "M8": "#B09C85"
}

bar_colors = [
    MODEL_COLORS[model_id]
    for model_id in MODEL_IDS
]

# ==================================================
# 4. Global figure configuration
# ==================================================

plt.rcParams.update({

    "font.family": "Arial",

    "font.size": 11,

    "font.weight": "normal",

    "axes.labelsize": 14,

    "axes.labelweight": "bold",

    "axes.linewidth": 1.0,

    "axes.edgecolor": "black",

    "axes.facecolor": "white",

    "figure.facecolor": "white",

    "figure.dpi": 200,

    "axes.unicode_minus": False,

    "xtick.labelsize": 11,

    "ytick.labelsize": 11,

    "xtick.direction": "out",

    "ytick.direction": "out",

    "xtick.major.width": 1.0,

    "ytick.major.width": 1.0,

    "xtick.major.size": 4.0,

    "ytick.major.size": 4.0,

    "mathtext.fontset": "custom",

    "mathtext.rm": "Arial",

    "mathtext.it": "Arial:italic",

    "mathtext.bf": "Arial:bold"
})

# ==================================================
# 5. Fixed canvas and axis dimensions
# ==================================================

FIGSIZE = (4, 3)

DPI = 200

# Fixed axes position:
# [left, bottom, width, height]

AX_POSITION = [
    0.17,  # Left margin
    0.18,  # Bottom margin
    0.79,  # Axes width
    0.77   # Axes height
]

# Fixed axis label positions

Y_LABEL_POSITION = -0.13

X_LABEL_POSITION = -0.15

BAR_WIDTH = 0.65

BAR_EDGE_WIDTH = 0.6

SHOW_X_LABEL = True

SHOW_BAR_VALUES = False

EXPECTED_WIDTH = int(
    FIGSIZE[0] * DPI
)

EXPECTED_HEIGHT = int(
    FIGSIZE[1] * DPI
)

print("=" * 75)
print("PUBLICATION-QUALITY FIGURE GENERATION")
print("=" * 75)

print(
    f"Fixed image size: "
    f"{EXPECTED_WIDTH} × {EXPECTED_HEIGHT} pixels"
)

print("No model recalculation.")

# ==================================================
# 6. Fixed-size plotting function
# ==================================================

def plot_fixed_metric(

    metric,

    ylabel,

    ymax,

    tick_decimals=0,

    value_decimals=3,

    error_metric=None
):

    values = plot_data[
        metric
    ].to_numpy(dtype=float)

    if not np.isfinite(values).all():

        raise ValueError(
            f"Invalid values: {metric}"
        )

    if np.any(values < 0):

        raise ValueError(
            f"{metric} contains negative values. "
            "A zero-based axis would hide them."
        )

    x = np.arange(
        len(MODEL_IDS)
    )

    # ----------------------------------------------
    # Error bars
    # ----------------------------------------------

    yerr = None

    if error_metric is not None:

        yerr = plot_data[
            error_metric
        ].to_numpy(dtype=float)

        if not np.isfinite(yerr).all():

            raise ValueError(
                f"Invalid error values: {error_metric}"
            )

        if np.any(yerr < 0):

            raise ValueError(
                f"Negative error values: {error_metric}"
            )

        if np.any(values - yerr < 0):

            raise ValueError(
                f"{metric}: error bars extend below zero."
            )

    upper_values = (

        values + yerr

        if yerr is not None

        else values
    )

    # Expand upper limit when necessary

    if upper_values.max() > ymax:

        original_step = ymax / 5

        ymax = (

            np.ceil(
                upper_values.max()
                / original_step
            )

            * original_step
        )

    # ----------------------------------------------
    # Fixed canvas
    # ----------------------------------------------

    fig = plt.figure(

        figsize=FIGSIZE,

        dpi=DPI,

        facecolor="white",

        layout=None
    )

    # Fixed axes position
    # No automatic layout adjustment

    ax = fig.add_axes(
        AX_POSITION
    )

    # ----------------------------------------------
    # Bar plot
    # ----------------------------------------------

    bars = ax.bar(

        x,

        values,

        width=BAR_WIDTH,

        color=bar_colors,

        edgecolor="black",

        linewidth=BAR_EDGE_WIDTH,

        yerr=yerr,

        capsize=3.5
        if yerr is not None
        else 0,

        error_kw={

            "elinewidth": 1.0,

            "capthick": 1.0,

            "ecolor": "black"
        },

        zorder=3
    )

    # ----------------------------------------------
    # X-axis
    # ----------------------------------------------

    ax.set_xlim(

        -0.6,

        len(MODEL_IDS) - 0.4
    )

    ax.set_xticks(x)

    ax.set_xticklabels(

        MODEL_IDS,

        fontsize=11,

        fontweight="normal"
    )

    if SHOW_X_LABEL:

        ax.set_xlabel(

            "BERTopic model",

            fontsize=14,

            fontweight="bold"
        )

    ax.xaxis.set_label_coords(

        0.5,

        X_LABEL_POSITION
    )

    # ----------------------------------------------
    # Y-axis
    # ----------------------------------------------

    ax.set_ylabel(

        ylabel,

        fontsize=14,

        fontweight="bold"
    )

    # Fixed y-axis label position
    # Reduced distance from axis

    ax.yaxis.set_label_coords(

        Y_LABEL_POSITION,

        0.5
    )

    # All y-axes start at zero

    ax.set_ylim(

        0,

        ymax
    )

    # Exactly six y-axis ticks

    ax.set_yticks(

        np.linspace(

            0,

            ymax,

            6
        )
    )

    ax.yaxis.set_major_formatter(

        FormatStrFormatter(

            f"%.{tick_decimals}f"
        )
    )

    # ----------------------------------------------
    # Optional numerical bar labels
    # ----------------------------------------------

    if SHOW_BAR_VALUES:

        offset = ymax * 0.025

        for i, (bar, value) in enumerate(

            zip(bars, values)
        ):

            error_offset = (

                yerr[i]

                if yerr is not None

                else 0.0
            )

            ax.text(

                bar.get_x()
                + bar.get_width() / 2,

                value
                + error_offset
                + offset,

                f"{value:.{value_decimals}f}",

                ha="center",

                va="bottom",

                fontsize=9,

                fontweight="normal",

                color="black"
            )

    # ----------------------------------------------
    # Tick styling
    # ----------------------------------------------

    ax.tick_params(

        axis="both",

        which="major",

        direction="out",

        length=4,

        width=1.0,

        labelsize=11,

        pad=4,

        top=False,

        right=False
    )

    for label in (

        ax.get_xticklabels()

        + ax.get_yticklabels()
    ):

        label.set_fontweight(
            "normal"
        )

        label.set_fontfamily(
            "Arial"
        )

    # ----------------------------------------------
    # Full box frame
    # ----------------------------------------------

    for spine in ax.spines.values():

        spine.set_visible(True)

        spine.set_color("black")

        spine.set_linewidth(1.0)

    ax.grid(False)

    ax.minorticks_off()

    # ----------------------------------------------
    # Validate fixed image dimensions
    # ----------------------------------------------

    fig.canvas.draw()

    actual_width, actual_height = (

        fig.canvas.get_width_height()
    )

    assert actual_width == EXPECTED_WIDTH

    assert actual_height == EXPECTED_HEIGHT

    assert np.allclose(

        ax.get_position().bounds,

        AX_POSITION
    )

    # ----------------------------------------------
    # Check label clipping and overlap
    # ----------------------------------------------

    renderer = fig.canvas.get_renderer()

    ylabel_bbox = (
        ax.yaxis.label.get_window_extent(
            renderer
        )
    )

    tick_bboxes = [

        label.get_window_extent(renderer)

        for label in ax.get_yticklabels()

        if label.get_visible()
    ]

    if ylabel_bbox.x0 < 0:

        print(
            f"Warning: {metric} — "
            "Y-axis label extends beyond canvas."
        )

    if any(

        ylabel_bbox.overlaps(bbox)

        for bbox in tick_bboxes
    ):

        print(
            f"Warning: {metric} — "
            "Y-axis label overlaps tick labels."
        )

    # No tight_layout()
    # No constrained_layout()
    # No automatic cropping
    # No figure saving

    plt.show()

    plt.close(fig)


# ==================================================
# 7. Fig. 5a — Number of topics
# ==================================================

plot_fixed_metric(

    metric="Number_of_topics",

    ylabel="Number of topics",

    ymax=200,

    tick_decimals=0
)

# ==================================================
# 8. Fig. 5b — Topic coherence
# ==================================================

plot_fixed_metric(

    metric="Topic_coherence_Cv",

    ylabel=r"Topic coherence ($C_v$)",

    ymax=1.0,

    tick_decimals=1
)

# ==================================================
# 9. Fig. 5c — Topic diversity
# ==================================================

plot_fixed_metric(

    metric="Topic_diversity",

    ylabel="Topic diversity",

    ymax=1.0,

    tick_decimals=1
)

# ==================================================
# 10. Fig. 5d — Outlier ratio
# ==================================================

plot_fixed_metric(

    metric="Outlier_ratio_percent",

    ylabel="Outlier ratio (%)",

    ymax=35,

    tick_decimals=0
)

# ==================================================
# 11. Fig. 5e — Silhouette score
# ==================================================

plot_fixed_metric(

    metric="Silhouette_score",

    ylabel="Silhouette score",

    ymax=0.10,

    tick_decimals=2
)

# ==================================================
# 12. Fig. 5f — Topic-size CV
# ==================================================

plot_fixed_metric(

    metric="Topic_size_CV",

    ylabel="Topic-size CV",

    ymax=2.5,

    tick_decimals=1
)

# ==================================================
# 13. Fig. 5g — Inter-topic similarity
# ==================================================

plot_fixed_metric(

    metric="Mean_intertopic_similarity",

    ylabel="Mean inter-topic similarity",

    ymax=1.0,

    tick_decimals=1
)

# ==================================================
# 14. Fig. 5h — Model stability
# ==================================================

plot_fixed_metric(

    metric="Stability_ARI_mean",

    ylabel="Model stability (ARI)",

    ymax=1.0,

    tick_decimals=1,

    error_metric="Stability_ARI_SD"
)

# ==================================================
# 15. Fig. 5i — Largest topic share
# ==================================================

plot_fixed_metric(

    metric="Largest_topic_share_percent",

    ylabel="Largest topic share (%)",

    ymax=75,

    tick_decimals=0
)

# ==================================================
# 16. Supplementary — Assigned-document ARI
# ==================================================

plot_fixed_metric(

    metric="Stability_assigned_ARI_mean",

    ylabel="Assigned-document ARI",

    ymax=1.0,

    tick_decimals=1,

    error_metric="Stability_assigned_ARI_SD"
)

# ==================================================
# 17. Final report
# ==================================================

print("\n" + "=" * 75)
print("FIXED-SIZE FIGURE GENERATION COMPLETED")
print("=" * 75)

print("Main figure panels: 9")
print("Supplementary panels: 1")

print("Figure size:", FIGSIZE)

print("DPI:", DPI)

print(
    f"Image dimensions: "
    f"{EXPECTED_WIDTH} × {EXPECTED_HEIGHT} pixels"
)

print("Axes position:", AX_POSITION)

print("Left margin: 17%")

print("Right margin: 4%")

print("Y-axis label position:", Y_LABEL_POSITION)

print("Automatic cropping: Disabled")

print("Automatic layout: Disabled")

print("Fixed axis dimensions: True")

print("Y-axis minimum: 0")

print("Y-axis ticks: 6")

print("Figure saving: False")

print("\nCell 18-A completed successfully.")

# %% [markdown]
# ## 11. Final model selection
# 
# The study selects M3 and preserves its original assignments, including outlier label -1. No outlier reassignment is introduced.

# %%
# ==================================================
# Cell 19. Selection and validation of the
#          optimal BERTopic model
# ==================================================

import gc
import json
import hashlib
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from collections import Counter
from IPython.display import display

# ==================================================
# 1. Final model configuration
# ==================================================

SELECTED_EMBEDDING_ID = "E2"

SELECTED_EMBEDDING_NAME = "MiniLM-512"

SELECTED_MODEL_ID = "M3"

SELECTED_MIN_CLUSTER_SIZE = 300

SELECTED_MIN_SAMPLES = 10

RANDOM_STATE = 42

TOP_N_WORDS = 10

# Preserve original HDBSCAN assignments.
# Do not perform outlier reassignment.

REDUCE_OUTLIERS = False

print("=" * 75)
print("FINAL BERTOPIC MODEL SELECTION")
print("=" * 75)

# ==================================================
# 2. Directory configuration
# ==================================================

FINAL_MODEL_DIR = MODEL_DIR / "Final_BERTopic"

FINAL_MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TABLE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ==================================================
# 3. Restore quantitative evaluation results
# ==================================================

if "df_candidate_evaluation" not in globals():

    df_candidate_evaluation = pd.read_csv(
        TABLE_DIR
        / "BERTopic_Evaluation_All_Metrics.csv"
    )

assert df_candidate_evaluation["Model"].is_unique

assert set(
    df_candidate_evaluation["Model"]
) == {
    "M1", "M2", "M3", "M4",
    "M5", "M6", "M7", "M8"
}

selected_metrics = (
    df_candidate_evaluation
    .loc[
        df_candidate_evaluation["Model"]
        == SELECTED_MODEL_ID
    ]
    .iloc[0]
    .copy()
)

print("\n[Selected model performance]")

display(
    selected_metrics.to_frame(
        name="Selected model"
    )
)

# ==================================================
# 4. Restore selected embeddings
# ==================================================

selected_embeddings = embeddings_E2

embeddings = selected_embeddings

n_topic_documents = len(docs)

assert selected_embeddings.shape == (
    n_topic_documents,
    384
)

assert np.isfinite(
    selected_embeddings
).all()

assert np.allclose(
    np.linalg.norm(
        selected_embeddings,
        axis=1
    ),
    1.0,
    atol=1e-4
)

assert len(doc_ids) == n_topic_documents

assert (
    df_topic["Document_ID"]
    .astype(str)
    .tolist()
    == doc_ids
)

if "embedding_model" in globals():

    embedding_model.max_seq_length = 512

# ==================================================
# 5. Restore selected BERTopic model
# ==================================================

SELECTED_MODEL_PATH = (
    CANDIDATE_MODEL_DIR
    / f"{SELECTED_MODEL_ID}_Model.joblib"
)

SELECTED_LABEL_PATH = (
    CANDIDATE_MODEL_DIR
    / f"{SELECTED_MODEL_ID}_Labels.npy"
)

SELECTED_METADATA_PATH = (
    CANDIDATE_MODEL_DIR
    / f"{SELECTED_MODEL_ID}_Metadata.json"
)

for path in [

    SELECTED_MODEL_PATH,

    SELECTED_LABEL_PATH,

    SELECTED_METADATA_PATH

]:

    if not path.exists():

        raise FileNotFoundError(path)

print("\nLoading selected BERTopic model...")

topic_model = joblib.load(
    SELECTED_MODEL_PATH
)

topics = np.load(

    SELECTED_LABEL_PATH,

    allow_pickle=False

).astype(np.int32)

with open(

    SELECTED_METADATA_PATH,

    "r",

    encoding="utf-8"

) as f:

    selected_model_metadata = json.load(f)

# ==================================================
# 6. Validate model configuration
# ==================================================

assert len(topics) == n_topic_documents

assert np.array_equal(

    np.asarray(topic_model.topics_),

    topics
)

assert (
    topic_model.hdbscan_model.min_cluster_size
    == SELECTED_MIN_CLUSTER_SIZE
)

assert (
    topic_model.hdbscan_model.min_samples
    == SELECTED_MIN_SAMPLES
)

assert topic_model.umap_model.n_neighbors == 15

assert topic_model.umap_model.n_components == 5

assert topic_model.umap_model.min_dist == 0.0

assert topic_model.umap_model.metric == "cosine"

assert topic_model.umap_model.random_state == 42

assert (
    selected_model_metadata["embedding_id"]
    == SELECTED_EMBEDDING_ID
)

assert (
    selected_model_metadata["model_id"]
    == SELECTED_MODEL_ID
)

# ==================================================
# 7. Dataset fingerprint validation
# ==================================================

dataset_hasher = hashlib.sha256()

for document_id, text in zip(
    doc_ids,
    docs
):

    for value in (document_id, text):

        encoded = value.encode("utf-8")

        dataset_hasher.update(
            len(encoded).to_bytes(8, "big")
        )

        dataset_hasher.update(encoded)

dataset_fingerprint = (
    dataset_hasher.hexdigest()
)

embedding_fingerprint = hashlib.sha256(

    memoryview(

        np.ascontiguousarray(
            selected_embeddings
        )

    ).cast("B")

).hexdigest()

assert (

    selected_model_metadata[
        "dataset_fingerprint"
    ]

    == dataset_fingerprint
)

assert (

    selected_model_metadata[
        "embedding_fingerprint"
    ]

    == embedding_fingerprint
)

print("\nDataset fingerprint validated.")

print("Embedding fingerprint validated.")

# ==================================================
# 8. Validate M3 reproducibility
# ==================================================

if SELECTED_MODEL_ID == "M3":

    e2_baseline_labels = np.load(

        EMBEDDING_EVALUATION_DIR
        / "E2_Seed_42_Labels.npy",

        allow_pickle=False
    )

    assert np.array_equal(

        topics,

        e2_baseline_labels
    )

    print(
        "M3 assignments exactly match "
        "the original E2 baseline."
    )

    # Check stability reconstruction if available

    reproducibility_path = (
        TABLE_DIR
        / "BERTopic_M3_Reproducibility.csv"
    )

    if reproducibility_path.exists():

        df_m3_check = pd.read_csv(
            reproducibility_path
        )

        print("\n[M3 stability reproducibility]")

        display(df_m3_check.round(6))

        if not np.allclose(

            df_m3_check[
                "ARI_original_vs_reconstructed"
            ],

            1.0,

            atol=1e-6
        ):

            raise ValueError(
                "M3 stability reconstruction differs "
                "from the original E2 runs. "
                "Inspect before finalizing selection."
            )

# ==================================================
# 9. Topic assignment statistics
# ==================================================

topic_counts = Counter(
    topics.tolist()
)

valid_topic_ids = sorted(
    set(topics) - {-1}
)

n_valid_topics = len(
    valid_topic_ids
)

n_outlier_documents = int(
    topic_counts.get(-1, 0)
)

n_assigned_documents = (
    n_topic_documents
    - n_outlier_documents
)

outlier_ratio = (

    n_outlier_documents

    / n_topic_documents

    * 100
)

assignment_ratio = (

    n_assigned_documents

    / n_topic_documents

    * 100
)

assert n_valid_topics == int(
    selected_metrics["Number_of_topics"]
)

assert n_assigned_documents == int(
    selected_metrics["Assigned_documents"]
)

assert n_outlier_documents == int(
    selected_metrics["Outlier_documents"]
)

print("\n[Final topic assignment]")

print(
    f"Total documents: "
    f"{n_topic_documents:,}"
)

print(
    f"Valid topics: "
    f"{n_valid_topics}"
)

print(
    f"Assigned documents: "
    f"{n_assigned_documents:,}"
)

print(
    f"Outlier documents: "
    f"{n_outlier_documents:,}"
)

print(
    f"Assignment ratio: "
    f"{assignment_ratio:.4f}%"
)

print(
    f"Outlier ratio: "
    f"{outlier_ratio:.4f}%"
)

# ==================================================
# 10. Construct final document-level dataset
# ==================================================

df_topic_final = (
    df_topic.copy()
    .reset_index(drop=True)
)

df_topic_final["Topic"] = topics

df_topic_final["Is_outlier"] = (
    df_topic_final["Topic"] == -1
)

df_topic_final["Topic_status"] = np.where(

    df_topic_final["Is_outlier"],

    "Outlier",

    "Assigned"
)

df_topic_final["Topic_model"] = (
    SELECTED_MODEL_ID
)

df_topic_final["Embedding_strategy"] = (
    SELECTED_EMBEDDING_NAME
)

# ==================================================
# 11. Assigned and outlier subsets
# ==================================================

df_topic_assigned = (

    df_topic_final.loc[

        df_topic_final["Topic"] != -1
    ]

    .copy()

    .reset_index(drop=True)
)

df_topic_outliers = (

    df_topic_final.loc[

        df_topic_final["Topic"] == -1
    ]

    .copy()

    .reset_index(drop=True)
)

assert len(df_topic_assigned) == (
    n_assigned_documents
)

assert len(df_topic_outliers) == (
    n_outlier_documents
)

assert (

    len(df_topic_assigned)

    + len(df_topic_outliers)

    == n_topic_documents
)

# ==================================================
# 12. Topic representation extraction
# ==================================================

topic_records = []

for topic_id in sorted(topic_counts):

    representation = (
        topic_model.get_topic(topic_id)
    )

    if not representation:

        representation = []

    valid_representation = [

        (word, float(score))

        for word, score in representation

        if word
        and word.strip()
        and score > 0

    ][:TOP_N_WORDS]

    words = [

        word

        for word, score
        in valid_representation
    ]

    count = int(
        topic_counts[topic_id]
    )

    record = {

        "Topic":
            int(topic_id),

        "Documents":
            count,

        "Share_all_documents_percent":
            count / n_topic_documents * 100,

        "Share_assigned_documents_percent":
            count / n_assigned_documents * 100
            if topic_id != -1
            else np.nan,

        "Keywords":
            ", ".join(words),

        "Is_outlier":
            topic_id == -1
    }

    for i in range(TOP_N_WORDS):

        if i < len(valid_representation):

            word, score = valid_representation[i]

        else:

            word, score = "", np.nan

        record[f"Keyword_{i + 1}"] = word

        record[f"Weight_{i + 1}"] = score

    topic_records.append(record)

df_final_topic_summary = pd.DataFrame(
    topic_records
)

df_valid_topic_summary = (

    df_final_topic_summary.loc[

        df_final_topic_summary["Topic"] != -1
    ]

    .sort_values(

        "Documents",

        ascending=False
    )

    .reset_index(drop=True)
)

df_valid_topic_summary.insert(

    0,

    "Rank",

    np.arange(
        1,
        len(df_valid_topic_summary) + 1
    )
)

print("\n[Top 20 topics]")

display(

    df_valid_topic_summary[

        [
            "Rank",
            "Topic",
            "Documents",
            "Share_all_documents_percent",
            "Share_assigned_documents_percent",
            "Keywords"
        ]

    ].head(20).round(4)
)

# ==================================================
# 13. Annual topic assignment coverage
# ==================================================

df_topic_coverage_annual = (

    df_topic_final

    .groupby(
        "Year",
        dropna=False
    )

    .agg(

        Total_documents=(
            "Document_ID",
            "size"
        ),

        Outlier_documents=(
            "Is_outlier",
            "sum"
        )
    )

    .reset_index()
)

df_topic_coverage_annual[
    "Assigned_documents"
] = (

    df_topic_coverage_annual[
        "Total_documents"
    ]

    - df_topic_coverage_annual[
        "Outlier_documents"
    ]
)

df_topic_coverage_annual[
    "Outlier_ratio_percent"
] = (

    df_topic_coverage_annual[
        "Outlier_documents"
    ]

    / df_topic_coverage_annual[
        "Total_documents"
    ]

    * 100
)

df_topic_coverage_annual[
    "Assignment_ratio_percent"
] = (

    100

    - df_topic_coverage_annual[
        "Outlier_ratio_percent"
    ]
)

print("\n[Annual topic assignment coverage]")

display(
    df_topic_coverage_annual.round(4)
)

# ==================================================
# 14. Journal-level topic assignment coverage
# ==================================================

df_topic_coverage_journal = (

    df_topic_final

    .groupby(
        "Journal",
        dropna=False
    )

    .agg(

        Total_documents=(
            "Document_ID",
            "size"
        ),

        Outlier_documents=(
            "Is_outlier",
            "sum"
        )
    )

    .reset_index()
)

df_topic_coverage_journal[
    "Assigned_documents"
] = (

    df_topic_coverage_journal[
        "Total_documents"
    ]

    - df_topic_coverage_journal[
        "Outlier_documents"
    ]
)

df_topic_coverage_journal[
    "Outlier_ratio_percent"
] = (

    df_topic_coverage_journal[
        "Outlier_documents"
    ]

    / df_topic_coverage_journal[
        "Total_documents"
    ]

    * 100
)

df_topic_coverage_journal[
    "Assignment_ratio_percent"
] = (

    100

    - df_topic_coverage_journal[
        "Outlier_ratio_percent"
    ]
)

df_topic_coverage_journal = (

    df_topic_coverage_journal

    .sort_values(

        "Total_documents",

        ascending=False
    )

    .reset_index(drop=True)
)

print("\n[Journal-level assignment coverage]")

display(
    df_topic_coverage_journal.round(4)
)

# ==================================================
# 15. Calculate normalized topic centroids
# ==================================================

# Centroids are calculated in the original
# 384-dimensional E2 semantic space.

topic_centroids = []

for topic_id in valid_topic_ids:

    centroid = selected_embeddings[

        topics == topic_id

    ].mean(

        axis=0,

        dtype=np.float64
    )

    centroid_norm = np.linalg.norm(
        centroid
    )

    if centroid_norm == 0:

        raise ValueError(
            f"Zero-norm centroid: {topic_id}"
        )

    centroid = (
        centroid / centroid_norm
    )

    topic_centroids.append(
        centroid
    )

topic_centroids = np.asarray(

    topic_centroids,

    dtype=np.float32
)

assert topic_centroids.shape == (

    n_valid_topics,

    384
)

assert np.allclose(

    np.linalg.norm(
        topic_centroids,
        axis=1
    ),

    1.0,

    atol=1e-5
)

# ==================================================
# 16. Topic similarity matrix
# ==================================================

topic_similarity_matrix = np.clip(

    topic_centroids
    @ topic_centroids.T,

    -1.0,

    1.0
)

df_topic_similarity = pd.DataFrame(

    topic_similarity_matrix,

    index=valid_topic_ids,

    columns=valid_topic_ids
)

df_topic_similarity.index.name = "Topic"

assert np.allclose(

    topic_similarity_matrix,

    topic_similarity_matrix.T,

    atol=1e-6
)

assert np.allclose(

    np.diag(topic_similarity_matrix),

    1.0,

    atol=1e-5
)

upper_triangle = topic_similarity_matrix[

    np.triu_indices(

        n_valid_topics,

        k=1
    )
]

mean_intertopic_similarity = (
    upper_triangle.mean()
)

assert np.isclose(

    mean_intertopic_similarity,

    selected_metrics[
        "Mean_intertopic_similarity"
    ],

    atol=1e-5
)

print("\n[Topic similarity diagnostics]")

print(
    f"Similarity matrix shape: "
    f"{topic_similarity_matrix.shape}"
)

print(
    f"Mean inter-topic similarity: "
    f"{mean_intertopic_similarity:.4f}"
)

# ==================================================
# 17. Final model selection summary
# ==================================================

df_final_model_selection = pd.DataFrame([{

    "Selected_model":
        SELECTED_MODEL_ID,

    "Embedding":
        SELECTED_EMBEDDING_NAME,

    "Maximum_sequence_length":
        512,

    "Embedding_dimension":
        384,

    "UMAP_n_neighbors":
        15,

    "UMAP_n_components":
        5,

    "UMAP_min_dist":
        0.0,

    "UMAP_metric":
        "cosine",

    "HDBSCAN_min_cluster_size":
        SELECTED_MIN_CLUSTER_SIZE,

    "HDBSCAN_min_samples":
        SELECTED_MIN_SAMPLES,

    "HDBSCAN_metric":
        "euclidean",

    "HDBSCAN_cluster_selection":
        "eom",

    "Random_state":
        RANDOM_STATE,

    "Total_documents":
        n_topic_documents,

    "Number_of_topics":
        n_valid_topics,

    "Assigned_documents":
        n_assigned_documents,

    "Outlier_documents":
        n_outlier_documents,

    "Assignment_ratio_percent":
        assignment_ratio,

    "Outlier_ratio_percent":
        outlier_ratio,

    "Topic_coherence_Cv":
        selected_metrics["Topic_coherence_Cv"],

    "Topic_diversity":
        selected_metrics["Topic_diversity"],

    "Silhouette_score":
        selected_metrics["Silhouette_score"],

    "Topic_size_CV":
        selected_metrics["Topic_size_CV"],

    "Mean_intertopic_similarity":
        mean_intertopic_similarity,

    "Stability_ARI_mean":
        selected_metrics["Stability_ARI_mean"],

    "Stability_assigned_ARI_mean":
        selected_metrics[
            "Stability_assigned_ARI_mean"
        ],

    "Largest_topic_share_percent":
        selected_metrics[
            "Largest_topic_share_percent"
        ],

    "Outlier_reassignment":
        REDUCE_OUTLIERS,

    "Selection_basis":
        "Balance between semantic separation, "
        "topic coherence, diversity, stability, "
        "and thematic granularity"
}])

print("\n" + "=" * 75)
print("FINAL MODEL CONFIGURATION")
print("=" * 75)

display(
    df_final_model_selection.T
)

# ==================================================
# 18. Save final BERTopic model
# ==================================================

FINAL_MODEL_PATH = (

    FINAL_MODEL_DIR

    / "Veterinary_Final_BERTopic_Model.joblib"
)

joblib.dump(

    topic_model,

    FINAL_MODEL_PATH,

    compress=0
)

np.save(

    FINAL_MODEL_DIR
    / "Veterinary_Final_Topic_Labels.npy",

    topics,

    allow_pickle=False
)

np.save(

    FINAL_MODEL_DIR
    / "Veterinary_Final_Topic_Centroids.npy",

    topic_centroids,

    allow_pickle=False
)

np.save(

    FINAL_MODEL_DIR
    / "Veterinary_Final_Topic_IDs.npy",

    np.asarray(
        valid_topic_ids,
        dtype=np.int32
    ),

    allow_pickle=False
)

np.save(

    FINAL_MODEL_DIR
    / "Veterinary_Final_Topic_Similarity.npy",

    topic_similarity_matrix,

    allow_pickle=False
)

# ==================================================
# 19. Save final document datasets
# ==================================================

dataset_outputs = {

    "Veterinary_Final_Topic_Dataset":
        df_topic_final,

    "Veterinary_Assigned_Topic_Dataset":
        df_topic_assigned,

    "Veterinary_Outlier_Dataset":
        df_topic_outliers
}

for filename, dataframe in (
    dataset_outputs.items()
):

    dataframe.to_csv(

        FINAL_MODEL_DIR
        / f"{filename}.csv",

        index=False,

        encoding="utf-8-sig"
    )

    try:

        dataframe.to_parquet(

            FINAL_MODEL_DIR
            / f"{filename}.parquet",

            index=False
        )

    except (
        ImportError,
        ValueError,
        TypeError
    ) as error:

        print(
            f"Parquet export skipped: "
            f"{filename} — {error}"
        )

# ==================================================
# 20. Export numerical tables
# ==================================================

output_tables = {

    "Final_BERTopic_Model_Selection.csv":
        df_final_model_selection,

    "Final_Topic_Summary_All.csv":
        df_final_topic_summary,

    "Final_Topic_Summary_Valid.csv":
        df_valid_topic_summary,

    "Final_Topic_Coverage_Annual.csv":
        df_topic_coverage_annual,

    "Final_Topic_Coverage_Journal.csv":
        df_topic_coverage_journal
}

for filename, dataframe in (
    output_tables.items()
):

    dataframe.to_csv(

        TABLE_DIR / filename,

        index=False,

        encoding="utf-8-sig"
    )

df_topic_similarity.to_csv(

    TABLE_DIR
    / "Final_Topic_Similarity_Matrix.csv",

    encoding="utf-8-sig"
)

# ==================================================
# 21. Save final model metadata
# ==================================================

final_metadata = {

    **selected_model_metadata,

    "selected_model":
        SELECTED_MODEL_ID,

    "selected_embedding":
        SELECTED_EMBEDDING_NAME,

    "number_of_topics":
        n_valid_topics,

    "total_documents":
        n_topic_documents,

    "assigned_documents":
        n_assigned_documents,

    "outlier_documents":
        n_outlier_documents,

    "outlier_ratio_percent":
        float(outlier_ratio),

    "outlier_reassignment":
        False,

    "valid_topic_ids": [

        int(topic_id)

        for topic_id in valid_topic_ids
    ],

    "selection_basis":
        "Semantic separation, coherence, diversity, "
        "stability, and thematic granularity",

    "topic_centroid_method":
        "L2-normalized mean of original "
        "384-dimensional E2 document embeddings"
}

with open(

    FINAL_MODEL_DIR
    / "Veterinary_Final_Model_Metadata.json",

    "w",

    encoding="utf-8"

) as f:

    json.dump(

        final_metadata,

        f,

        indent=2,

        ensure_ascii=False
    )

# ==================================================
# 22. Prepare standard variables
# ==================================================

# Variables for subsequent cells

final_topic_model = topic_model

final_topics = topics.copy()

final_embeddings = selected_embeddings

final_topic_ids = valid_topic_ids.copy()

final_topic_centroids = topic_centroids.copy()

final_topic_similarity = (
    topic_similarity_matrix.copy()
)

# Standard BERTopic topic information

df_topic_info = (
    final_topic_model.get_topic_info()
)

# ==================================================
# 23. Final validation
# ==================================================

assert df_topic_final[
    "Document_ID"
].is_unique

assert len(df_topic_final) == (
    n_topic_documents
)

assert len(df_valid_topic_summary) == (
    n_valid_topics
)

assert df_final_topic_summary[
    "Documents"
].sum() == n_topic_documents

assert df_valid_topic_summary[
    "Documents"
].sum() == n_assigned_documents

assert np.isclose(

    df_final_topic_summary[
        "Share_all_documents_percent"
    ].sum(),

    100.0
)

assert np.isclose(

    df_valid_topic_summary[
        "Share_assigned_documents_percent"
    ].sum(),

    100.0
)

assert df_topic_coverage_annual[
    "Total_documents"
].sum() == n_topic_documents

assert df_topic_coverage_journal[
    "Total_documents"
].sum() == n_topic_documents

assert np.array_equal(

    final_topics,

    np.asarray(
        final_topic_model.topics_
    )
)

# ==================================================
# 24. Final report
# ==================================================

print("\n" + "=" * 75)
print("FINAL BERTOPIC MODEL SELECTION COMPLETED")
print("=" * 75)

print(
    f"Selected embedding: "
    f"{SELECTED_EMBEDDING_NAME}"
)

print(
    f"Selected model: "
    f"{SELECTED_MODEL_ID}"
)

print(
    f"Minimum cluster size: "
    f"{SELECTED_MIN_CLUSTER_SIZE}"
)

print(
    f"Total documents: "
    f"{n_topic_documents:,}"
)

print(
    f"Valid topics: "
    f"{n_valid_topics}"
)

print(
    f"Assigned documents: "
    f"{n_assigned_documents:,}"
)

print(
    f"Outlier documents: "
    f"{n_outlier_documents:,}"
)

print(
    f"Assignment ratio: "
    f"{assignment_ratio:.4f}%"
)

print(
    f"Outlier ratio: "
    f"{outlier_ratio:.4f}%"
)

print(
    f"Topic coherence: "
    f"{selected_metrics['Topic_coherence_Cv']:.4f}"
)

print(
    f"Topic diversity: "
    f"{selected_metrics['Topic_diversity']:.4f}"
)

print(
    f"Silhouette score: "
    f"{selected_metrics['Silhouette_score']:.4f}"
)

print(
    f"Stability ARI: "
    f"{selected_metrics['Stability_ARI_mean']:.4f}"
)

print(
    f"Assigned-document ARI: "
    f"{selected_metrics['Stability_assigned_ARI_mean']:.4f}"
)

print("\nOriginal topic assignments preserved.")

print("Final model saved.")

print("Final document datasets saved.")

print("Topic centroids and similarity matrix saved.")

print("All validation checks passed.")

print("No figures generated or saved.")

print("\nReady for Cell 20.")

gc.collect()

# %% [markdown]
# ## 12. Topic characterization and semantic labels
# 
# The labeling cell contains the study-specific mapping for 77 topics and guarded reference counts. Review the labels if the corpus or fitted clustering changes. The source records domain-expert verification as pending.

# %%
# ==================================================
# Cell 20-A. Topic characterization and
#            representative document extraction
# ==================================================

import gc
import numpy as np
import pandas as pd

from tqdm.auto import tqdm
from IPython.display import display

# ==================================================
# 1. Configuration
# ==================================================

TOP_N_KEYWORDS = 10

N_REPRESENTATIVE_DOCS = 5

TOPIC_CHARACTERIZATION_DIR = (
    FINAL_MODEL_DIR / "Topic_Characterization"
)

TOPIC_CHARACTERIZATION_DIR.mkdir(
    parents=True,
    exist_ok=True
)

pd.set_option("display.max_colwidth", None)
pd.set_option("display.max_rows", 100)
pd.set_option("display.max_columns", None)

# ==================================================
# 2. Validate final model
# ==================================================

assert len(final_topics) == len(df_topic_final)

assert len(final_embeddings) == len(df_topic_final)

assert len(final_topic_ids) == len(
    final_topic_centroids
)

assert np.array_equal(
    df_topic_final["Topic"].to_numpy(),
    final_topics
)

assert np.array_equal(
    df_topic_final["Document_ID"].astype(str).to_numpy(),
    np.asarray(doc_ids).astype(str)
)

assert np.allclose(
    np.linalg.norm(final_topic_centroids, axis=1),
    1.0,
    atol=1e-5
)

print("=" * 75)
print("TOPIC CHARACTERIZATION")
print("=" * 75)

print(f"Selected model: {SELECTED_MODEL_ID}")
print(f"Valid topics: {len(final_topic_ids)}")
print(f"Representative documents per topic: {N_REPRESENTATIVE_DOCS}")

# ==================================================
# 3. Extract representative keywords and documents
# ==================================================

topic_characterization_records = []

representative_document_records = []

for centroid_index, topic_id in enumerate(
    tqdm(
        final_topic_ids,
        desc="Characterizing topics"
    )
):

    # ----------------------------------------------
    # Topic-specific document indices
    # ----------------------------------------------

    topic_indices = np.flatnonzero(
        final_topics == topic_id
    )

    n_documents = len(topic_indices)

    # ----------------------------------------------
    # Top c-TF-IDF keywords
    # ----------------------------------------------

    representation = (
        final_topic_model.get_topic(topic_id)
    )

    if not representation:
        representation = []

    representation = [

        (word, float(weight))

        for word, weight in representation

        if word
        and word.strip()
        and weight > 0

    ][:TOP_N_KEYWORDS]

    keywords = [
        word
        for word, weight in representation
    ]

    # ----------------------------------------------
    # Topic centroid
    # ----------------------------------------------

    centroid = final_topic_centroids[
        centroid_index
    ]

    # ----------------------------------------------
    # Document-to-centroid cosine similarity
    # ----------------------------------------------

    similarities = np.clip(

        final_embeddings[topic_indices]
        @ centroid,

        -1.0,

        1.0
    )

    # Sort by descending similarity.
    # Use document index to resolve exact ties.

    ranked_positions = np.lexsort(
        (
            topic_indices,
            -similarities
        )
    )

    representative_positions = (
        ranked_positions[:N_REPRESENTATIVE_DOCS]
    )

    representative_indices = (
        topic_indices[representative_positions]
    )

    representative_titles = []

    # ----------------------------------------------
    # Extract representative documents
    # ----------------------------------------------

    for rank, (local_position, global_index) in enumerate(

        zip(
            representative_positions,
            representative_indices
        ),

        start=1
    ):

        document = df_topic_final.iloc[
            global_index
        ]

        title = document.get(
            "Title_clean",
            document.get("Title", "")
        )

        abstract = document.get(
            "Abstract_clean",
            document.get("Abstract", "")
        )

        representative_titles.append(
            str(title)
        )

        representative_document_records.append({

            "Topic":
                int(topic_id),

            "Topic_ID":
                f"T{topic_id}",

            "Representative_rank":
                rank,

            "Document_ID":
                document["Document_ID"],

            "Title":
                title,

            "Abstract":
                abstract,

            "Year":
                document["Year"],

            "Journal":
                document["Journal"],

            "DOI":
                document.get("DOI", ""),

            "Cited_by":
                document.get("Cited by", np.nan),

            "Centroid_cosine_similarity":
                float(similarities[local_position])
        })

    # ----------------------------------------------
    # Topic-level characterization
    # ----------------------------------------------

    record = {

        "Topic":
            int(topic_id),

        "Topic_ID":
            f"T{topic_id}",

        "Documents":
            n_documents,

        "Share_all_documents_percent":
            n_documents / len(final_topics) * 100,

        "Share_assigned_documents_percent":
            n_documents
            / np.sum(final_topics != -1)
            * 100,

        "Keywords":
            ", ".join(keywords),

        "Mean_centroid_similarity":
            float(similarities.mean()),

        "Median_centroid_similarity":
            float(np.median(similarities)),

        "SD_centroid_similarity":
            float(similarities.std(ddof=0)),

        "Topic_label":
            ""
    }

    for i in range(TOP_N_KEYWORDS):

        if i < len(representation):

            word, weight = representation[i]

        else:

            word, weight = "", np.nan

        record[f"Keyword_{i + 1}"] = word
        record[f"Weight_{i + 1}"] = weight

    for i in range(N_REPRESENTATIVE_DOCS):

        record[f"Representative_title_{i + 1}"] = (

            representative_titles[i]

            if i < len(representative_titles)

            else ""
        )

    topic_characterization_records.append(
        record
    )

# ==================================================
# 4. Construct characterization tables
# ==================================================

df_topic_characterization = (

    pd.DataFrame(
        topic_characterization_records
    )

    .sort_values("Topic")

    .reset_index(drop=True)
)

df_representative_documents = (

    pd.DataFrame(
        representative_document_records
    )

    .sort_values(
        ["Topic", "Representative_rank"]
    )

    .reset_index(drop=True)
)

# ==================================================
# 5. Journal composition of each topic
# ==================================================

df_topic_journal_composition = (

    df_topic_final.loc[
        df_topic_final["Topic"] != -1
    ]

    .groupby(
        ["Topic", "Journal"]
    )

    .size()

    .reset_index(name="Documents")
)

df_topic_journal_composition[
    "Journal_share_within_topic_percent"
] = (

    df_topic_journal_composition["Documents"]

    / df_topic_journal_composition
    .groupby("Topic")["Documents"]
    .transform("sum")

    * 100
)

df_topic_journal_composition = (

    df_topic_journal_composition

    .sort_values(

        ["Topic", "Documents"],

        ascending=[True, False]
    )

    .reset_index(drop=True)
)

# ==================================================
# 6. Extract dominant journals
# ==================================================

dominant_journal_records = []

for topic_id, group in (
    df_topic_journal_composition.groupby("Topic")
):

    top_journals = group.head(3)

    journal_summary = "; ".join(

        f"{row.Journal} "
        f"({row.Journal_share_within_topic_percent:.1f}%)"

        for row in top_journals.itertuples()
    )

    dominant_journal_records.append({

        "Topic":
            topic_id,

        "Dominant_journals":
            journal_summary
    })

df_dominant_journals = pd.DataFrame(
    dominant_journal_records
)

df_topic_characterization = (

    df_topic_characterization.merge(

        df_dominant_journals,

        on="Topic",

        how="left",

        validate="one_to_one"
    )
)

# ==================================================
# 7. Topic labeling reference table
# ==================================================

labeling_columns = [

    "Topic_ID",

    "Documents",

    "Keywords",

    "Representative_title_1",

    "Representative_title_2",

    "Representative_title_3",

    "Representative_title_4",

    "Representative_title_5",

    "Dominant_journals",

    "Topic_label"
]

df_topic_labeling_reference = (

    df_topic_characterization[
        labeling_columns
    ].copy()
)

# ==================================================
# 8. Preliminary Table 4
# ==================================================

df_table4_preliminary = (

    df_topic_characterization[

        [
            "Topic_ID",
            "Topic_label",
            "Documents",
            "Share_assigned_documents_percent",
            "Keywords"
        ]
    ]

    .copy()

    .rename(columns={

        "Topic_ID":
            "Topic",

        "Topic_label":
            "Research theme",

        "Documents":
            "Number of documents",

        "Share_assigned_documents_percent":
            "Proportion (%)",

        "Keywords":
            "Representative keywords"
    })
)

# ==================================================
# 9. Display all 77 topics
# ==================================================

print("\n" + "=" * 75)
print("ALL TOPIC REPRESENTATIONS")
print("=" * 75)

display(

    df_topic_characterization[

        [
            "Topic_ID",
            "Documents",
            "Keywords",
            "Mean_centroid_similarity",
            "Dominant_journals"
        ]

    ].round(4)
)

# ==================================================
# 10. Display topic labeling reference
# ==================================================

print("\n" + "=" * 75)
print("TOPIC LABELING REFERENCE")
print("=" * 75)

display(
    df_topic_labeling_reference
)

# ==================================================
# 11. Generate text reference for semantic labeling
# ==================================================

labeling_text_blocks = []

for _, row in (
    df_topic_labeling_reference.iterrows()
):

    lines = [

        "=" * 75,

        f"Topic: {row['Topic_ID']}",

        f"Documents: {row['Documents']:,}",

        f"Keywords: {row['Keywords']}",

        f"Dominant journals: {row['Dominant_journals']}",

        "Representative article titles:"
    ]

    for i in range(
        1,
        N_REPRESENTATIVE_DOCS + 1
    ):

        lines.append(

            f"{i}. "
            f"{row[f'Representative_title_{i}']}"
        )

    labeling_text_blocks.append(
        "\n".join(lines)
    )

labeling_text = "\n\n".join(
    labeling_text_blocks
)

# ==================================================
# 12. Export characterization results
# ==================================================

output_tables = {

    "Topic_Characterization_All.csv":
        df_topic_characterization,

    "Topic_Representative_Documents.csv":
        df_representative_documents,

    "Topic_Journal_Composition.csv":
        df_topic_journal_composition,

    "Topic_Labeling_Reference.csv":
        df_topic_labeling_reference
}

for filename, dataframe in (
    output_tables.items()
):

    dataframe.to_csv(

        TOPIC_CHARACTERIZATION_DIR / filename,

        index=False,

        encoding="utf-8-sig"
    )

# Text reference for manual or LLM-assisted labeling

LABELING_REFERENCE_PATH = (

    TOPIC_CHARACTERIZATION_DIR

    / "Topic_Labeling_Reference.txt"
)

with open(

    LABELING_REFERENCE_PATH,

    "w",

    encoding="utf-8"

) as f:

    f.write(labeling_text)

# Preliminary Table 4

df_table4_preliminary.to_csv(

    TABLE_DIR / "Table_4_Preliminary.csv",

    index=False,

    encoding="utf-8-sig"
)

# ==================================================
# 13. Final validation
# ==================================================

assert len(
    df_topic_characterization
) == len(final_topic_ids)

assert df_topic_characterization[
    "Topic"
].is_unique

assert df_topic_characterization[
    "Documents"
].sum() == np.sum(final_topics != -1)

assert np.isclose(

    df_topic_characterization[
        "Share_assigned_documents_percent"
    ].sum(),

    100.0
)

assert df_representative_documents[
    "Centroid_cosine_similarity"
].between(-1, 1).all()

assert (

    df_representative_documents
    .groupby("Topic")
    .size()

    == N_REPRESENTATIVE_DOCS

).all()

assert (

    df_topic_journal_composition[
        "Documents"
    ].sum()

    == np.sum(final_topics != -1)
)

# ==================================================
# 14. Final report
# ==================================================

print("\n" + "=" * 75)
print("TOPIC CHARACTERIZATION COMPLETED")
print("=" * 75)

print(
    f"Valid topics: "
    f"{len(df_topic_characterization)}"
)

print(
    f"Assigned documents: "
    f"{df_topic_characterization['Documents'].sum():,}"
)

print(
    f"Representative documents: "
    f"{len(df_representative_documents):,}"
)

print(
    f"Representative documents per topic: "
    f"{N_REPRESENTATIVE_DOCS}"
)

print("\nLabeling reference file:")

print(LABELING_REFERENCE_PATH)

print("\nAll validation checks passed.")

print("No model retraining.")

print("No figures generated or saved.")

print("Ready for Cell 20-B: Semantic labeling.")

gc.collect()

# %%
# ==================================================
# Cell 20-B. Semantic labeling of research topics
# ==================================================

import gc
import json
import numpy as np
import pandas as pd

from IPython.display import display

# ==================================================
# 1. Semantic topic labels
# ==================================================

TOPIC_LABELS = {

    0: "Aquatic Animal Immunology and Health",
    1: "Poultry Nutrition and Performance",
    2: "Semen Quality and Cryopreservation",
    3: "Rumen Fermentation and Methane Emissions",
    4: "Wildlife Conservation and Captive Animal Welfare",
    5: "Medical Mycology and Antifungal Susceptibility",
    6: "Pig Nutrition and Gut Health",
    7: "Tick-borne Pathogens and Diseases",
    8: "Bacterial Respiratory Diseases in Livestock",
    9: "Veterinary Oncology",

    10: "Porcine Respiratory and Enteric Viruses",
    11: "Gastrointestinal Nematodes and Anthelmintic Resistance",
    12: "Animal Genomics and Genetic Improvement",
    13: "Bovine Mastitis",
    14: "Companion Animal Viral Diseases",
    15: "Oocyte Maturation and Embryo Development",
    16: "Salmonella Infection and Food Safety",
    17: "Companion Animal Behavior and Shelter Welfare",
    18: "Swine Fever Epidemiology and Biosecurity",
    19: "Avian Influenza Virology",

    20: "Escherichia coli and Antimicrobial Resistance",
    21: "Cryptosporidiosis and Giardiasis",
    22: "Canine Neurological Disorders",
    23: "Pig Behavior and Welfare",
    24: "Ruminant Viral Diseases",
    25: "Avian Viral Diseases",
    26: "Toxoplasmosis and Neosporosis",
    27: "Bovine Tuberculosis",
    28: "Dairy Cattle Behavior and Welfare",
    29: "Canine Orthopedics and Joint Disorders",

    30: "Poultry Behavior and Welfare",
    31: "Veterinary Education and Professional Practice",
    32: "Estrous Synchronization and Artificial Insemination",
    33: "Equine Viral Diseases and Surveillance",
    34: "Dairy Cattle Metabolism and Energy Balance",
    35: "Renal and Urinary Disorders",
    36: "Equine Locomotion and Biomechanics",
    37: "Veterinary Anesthesia and Sedation",
    38: "Veterinary Cardiology and Echocardiography",
    39: "Fish Reproductive Physiology",

    40: "Equine Metabolic and Respiratory Disorders",
    41: "Companion Animal Obesity and Endocrine Disorders",
    42: "Methicillin-resistant Staphylococci",
    43: "Hemostasis and Gastrointestinal Disorders",
    44: "Equine Behavior and Welfare",
    45: "Antimicrobial Use and Stewardship",
    46: "Animal Welfare Assessment and Ethics",
    47: "Equine Reproductive Physiology",
    48: "Foot-and-Mouth Disease",
    49: "Perioperative Analgesia",

    50: "Brucellosis",
    51: "Muscle and Adipose Tissue Development",
    52: "Canine Leishmaniosis",
    53: "Q Fever and Chlamydial Infections",
    54: "Ovarian Follicular Development",
    55: "Paratuberculosis",
    56: "Peste des Petits Ruminants and Lumpy Skin Disease",
    57: "Deep Learning and Precision Livestock Farming",
    58: "Sow Nutrition and Reproductive Performance",
    59: "Porcine Circovirus Infections",

    60: "Animal Mitogenomics and Phylogenetics",
    61: "Mesenchymal Stem Cells and Regenerative Medicine",
    62: "Quantitative Genetics and Cattle Breeding",
    63: "Avian Coccidiosis",
    64: "Echinococcosis and Cysticercosis",
    65: "Ectoparasite Control and Acaricides",
    66: "Reproductive Endocrinology and Hormonal Regulation",
    67: "Livestock Pain Assessment and Management",
    68: "Rabies Epidemiology and Control",
    69: "Swine Fever Virology and Diagnostics",

    70: "Waterfowl Viral Diseases",
    71: "Leptospirosis",
    72: "Canine Atopic Dermatitis",
    73: "Veterinary Pharmacokinetics and Pharmacodynamics",
    74: "Veterinary Dentistry and Periodontal Disease",
    75: "Avian Influenza Epidemiology and Biosecurity",
    76: "Fasciolosis"
}

# ==================================================
# 2. Short topic labels for visualization
# ==================================================

# Compact labels for Figures 6–11.

TOPIC_SHORT_LABELS = {

    0: "Aquatic Immunology",
    1: "Poultry Nutrition",
    2: "Semen Cryopreservation",
    3: "Rumen Fermentation",
    4: "Wildlife and Zoo Welfare",
    5: "Medical Mycology",
    6: "Pig Gut Health",
    7: "Tick-borne Diseases",
    8: "Livestock Respiratory Diseases",
    9: "Veterinary Oncology",

    10: "Porcine Respiratory and Enteric Viruses",
    11: "Anthelmintic Resistance",
    12: "Animal Genomics",
    13: "Bovine Mastitis",
    14: "Companion Animal Viruses",
    15: "Oocyte and Embryo Development",
    16: "Salmonella",
    17: "Companion Animal Welfare",
    18: "Swine Fever Epidemiology",
    19: "Avian Influenza Virology",

    20: "E. coli Resistance",
    21: "Cryptosporidium and Giardia",
    22: "Canine Neurology",
    23: "Pig Welfare",
    24: "Ruminant Viruses",
    25: "Avian Viruses",
    26: "Toxoplasmosis and Neosporosis",
    27: "Bovine Tuberculosis",
    28: "Dairy Cattle Welfare",
    29: "Canine Orthopedics",

    30: "Poultry Welfare",
    31: "Veterinary Education and Practice",
    32: "Estrous Synchronization",
    33: "Equine Viruses",
    34: "Dairy Cattle Metabolism",
    35: "Renal and Urinary Disorders",
    36: "Equine Biomechanics",
    37: "Anesthesia and Sedation",
    38: "Veterinary Cardiology",
    39: "Fish Reproduction",

    40: "Equine Internal Medicine",
    41: "Obesity and Endocrinology",
    42: "Methicillin-resistant Staphylococci",
    43: "Hemostasis and Gastroenterology",
    44: "Equine Welfare",
    45: "Antimicrobial Stewardship",
    46: "Animal Welfare and Ethics",
    47: "Equine Reproduction",
    48: "Foot-and-Mouth Disease",
    49: "Perioperative Analgesia",

    50: "Brucellosis",
    51: "Muscle and Adipose Development",
    52: "Canine Leishmaniosis",
    53: "Q Fever and Chlamydiosis",
    54: "Ovarian Follicles",
    55: "Paratuberculosis",
    56: "PPR and Lumpy Skin Disease",
    57: "AI and Precision Livestock Farming",
    58: "Sow Nutrition",
    59: "Porcine Circoviruses",

    60: "Mitogenomics and Phylogenetics",
    61: "Stem Cells and Regeneration",
    62: "Quantitative Genetics",
    63: "Avian Coccidiosis",
    64: "Echinococcosis and Cysticercosis",
    65: "Ectoparasite Control",
    66: "Reproductive Endocrinology",
    67: "Livestock Pain Management",
    68: "Rabies Control",
    69: "Swine Fever Virology",

    70: "Waterfowl Viruses",
    71: "Leptospirosis",
    72: "Canine Atopic Dermatitis",
    73: "Veterinary Pharmacokinetics",
    74: "Veterinary Dentistry",
    75: "Avian Influenza Epidemiology",
    76: "Fasciolosis"
}

# ==================================================
# 3. Validate topic labels
# ==================================================

assert set(TOPIC_LABELS) == set(final_topic_ids)

assert set(TOPIC_SHORT_LABELS) == set(final_topic_ids)

assert len(TOPIC_LABELS) == 77

assert len(set(TOPIC_LABELS.values())) == 77

assert len(set(TOPIC_SHORT_LABELS.values())) == 77

assert all(
    label.strip()
    for label in TOPIC_LABELS.values()
)

print("=" * 75)
print("SEMANTIC TOPIC LABELING")
print("=" * 75)

print(f"Valid topics: {len(TOPIC_LABELS)}")

# ==================================================
# 4. Include outlier label
# ==================================================

TOPIC_LABELS_ALL = {
    -1: "Unassigned Documents",
    **TOPIC_LABELS
}

TOPIC_SHORT_LABELS_ALL = {
    -1: "Outliers",
    **TOPIC_SHORT_LABELS
}

# ==================================================
# 5. Construct topic label mapping
# ==================================================

df_topic_labels = pd.DataFrame([

    {
        "Topic": topic_id,

        "Topic_ID": f"T{topic_id}",

        "Topic_label": TOPIC_LABELS[topic_id],

        "Topic_short_label": TOPIC_SHORT_LABELS[topic_id],

        "Topic_display_label": (
            f"T{topic_id}: "
            f"{TOPIC_SHORT_LABELS[topic_id]}"
        )
    }

    for topic_id in sorted(TOPIC_LABELS)

])

# ==================================================
# 6. Apply semantic labels to topic tables
# ==================================================

df_topic_characterization["Topic_label"] = (
    df_topic_characterization["Topic"]
    .map(TOPIC_LABELS)
)

df_topic_characterization["Topic_short_label"] = (
    df_topic_characterization["Topic"]
    .map(TOPIC_SHORT_LABELS)
)

df_topic_characterization["Topic_display_label"] = (

    df_topic_characterization["Topic_ID"]

    + ": "

    + df_topic_characterization["Topic_short_label"]
)

df_valid_topic_summary["Topic_label"] = (
    df_valid_topic_summary["Topic"]
    .map(TOPIC_LABELS)
)

df_valid_topic_summary["Topic_short_label"] = (
    df_valid_topic_summary["Topic"]
    .map(TOPIC_SHORT_LABELS)
)

df_final_topic_summary["Topic_label"] = (
    df_final_topic_summary["Topic"]
    .map(TOPIC_LABELS_ALL)
)

df_final_topic_summary["Topic_short_label"] = (
    df_final_topic_summary["Topic"]
    .map(TOPIC_SHORT_LABELS_ALL)
)

# ==================================================
# 7. Apply labels to document-level dataset
# ==================================================

df_topic_final["Topic_ID"] = (
    df_topic_final["Topic"]
    .map(
        lambda x: f"T{x}"
        if x != -1
        else "Outlier"
    )
)

df_topic_final["Topic_label"] = (
    df_topic_final["Topic"]
    .map(TOPIC_LABELS_ALL)
)

df_topic_final["Topic_short_label"] = (
    df_topic_final["Topic"]
    .map(TOPIC_SHORT_LABELS_ALL)
)

df_topic_final["Topic_display_label"] = np.where(

    df_topic_final["Topic"] == -1,

    "Outliers",

    df_topic_final["Topic_ID"]
    + ": "
    + df_topic_final["Topic_short_label"]
)

# Update assigned and outlier datasets

df_topic_assigned = (

    df_topic_final.loc[
        df_topic_final["Topic"] != -1
    ]

    .copy()

    .reset_index(drop=True)
)

df_topic_outliers = (

    df_topic_final.loc[
        df_topic_final["Topic"] == -1
    ]

    .copy()

    .reset_index(drop=True)
)

# ==================================================
# 8. Label representative documents
# ==================================================

df_representative_documents["Topic_label"] = (
    df_representative_documents["Topic"]
    .map(TOPIC_LABELS)
)

df_representative_documents["Topic_short_label"] = (
    df_representative_documents["Topic"]
    .map(TOPIC_SHORT_LABELS)
)

df_topic_journal_composition["Topic_label"] = (
    df_topic_journal_composition["Topic"]
    .map(TOPIC_LABELS)
)

# ==================================================
# 9. Update labeling reference
# ==================================================

df_topic_labeling_reference["Topic_label"] = (

    df_topic_labeling_reference["Topic_ID"]

    .map(
        {
            f"T{k}": v
            for k, v in TOPIC_LABELS.items()
        }
    )
)

# ==================================================
# 10. Apply custom labels to BERTopic model
# ==================================================

original_model_topics = np.asarray(
    final_topic_model.topics_
).copy()

final_topic_model.set_topic_labels(
    TOPIC_LABELS_ALL
)

df_topic_info = (
    final_topic_model.get_topic_info()
)

assert np.array_equal(

    original_model_topics,

    np.asarray(final_topic_model.topics_)
)

# ==================================================
# 11. Construct Table 4
# ==================================================

# Preserve the original c-TF-IDF keywords.
# No manual modification of keyword rankings.

df_table4 = (

    df_topic_characterization[

        [
            "Topic_ID",
            "Topic_label",
            "Documents",
            "Share_assigned_documents_percent",
            "Keywords"
        ]
    ]

    .copy()

    .rename(columns={

        "Topic_ID":
            "Topic",

        "Topic_label":
            "Research theme",

        "Documents":
            "Documents (n)",

        "Share_assigned_documents_percent":
            "Proportion (%)",

        "Keywords":
            "Representative keywords"
    })
)

# Full numerical precision is retained in df_table4.

# ==================================================
# 12. Publication-ready Table 4
# ==================================================

df_table4_display = df_table4.copy()

df_table4_display["Documents (n)"] = (

    df_table4_display["Documents (n)"]

    .map(lambda x: f"{x:,}")
)

df_table4_display["Proportion (%)"] = (

    df_table4_display["Proportion (%)"]

    .map(lambda x: f"{x:.2f}")
)

pd.set_option("display.max_rows", 100)

pd.set_option("display.max_colwidth", None)

pd.set_option("display.max_columns", None)

print("\n" + "=" * 75)
print("TABLE 4. IDENTIFIED RESEARCH THEMES")
print("=" * 75)

display(df_table4_display)

# ==================================================
# 13. Compact Table 4 for main manuscript
# ==================================================

# Optional: retain only the top five keywords.

df_table4_compact = df_table4.copy()

df_table4_compact["Representative keywords"] = (

    df_topic_characterization[

        [
            "Keyword_1",
            "Keyword_2",
            "Keyword_3",
            "Keyword_4",
            "Keyword_5"
        ]
    ]

    .apply(

        lambda row: ", ".join(

            str(word)

            for word in row

            if pd.notna(word)
            and str(word).strip()
        ),

        axis=1
    )
)

# Optional top 20 topics for main manuscript

df_table4_top20 = (

    df_table4_compact

    .sort_values(
        "Documents (n)",
        ascending=False
    )

    .head(20)

    .reset_index(drop=True)
)

print("\n[Compact Table 4 — Top 20 topics]")

display(
    df_table4_top20.round(2)
)

# ==================================================
# 14. Topic labeling review flags
# ==================================================

# These topics contain relatively broad or mixed
# research themes and warrant additional review.

REVIEW_NOTES = {

    0: (
        "Large topic spanning aquatic immunology, "
        "infection and health."
    ),

    4: (
        "Broad topic covering wildlife conservation, "
        "captivity and animal behavior."
    ),

    5: (
        "Predominantly Medical Mycology; includes "
        "human clinical research and publisher-related "
        "terms in the original representation."
    ),

    31: (
        "Veterinary education, professional skills "
        "and clinical practice."
    ),

    40: (
        "Mixed equine metabolic, respiratory "
        "and other clinical research."
    ),

    43: (
        "Mixed hemostasis, transfusion and "
        "gastrointestinal clinical research."
    ),

    53: (
        "Q fever dominates representative documents, "
        "but Chlamydia-related terms are also present."
    ),

    56: (
        "PPR dominates representative documents, "
        "while lumpy skin disease appears in keywords."
    ),

    64: (
        "Echinococcosis dominates representative "
        "documents, with cysticercosis-related keywords."
    )
}

df_topic_label_review = (

    df_topic_characterization[

        [
            "Topic",
            "Topic_ID",
            "Topic_label",
            "Documents",
            "Mean_centroid_similarity"
        ]
    ]

    .copy()
)

df_topic_label_review["Review_required"] = (

    df_topic_label_review["Topic"]

    .isin(REVIEW_NOTES)
)

df_topic_label_review["Review_note"] = (

    df_topic_label_review["Topic"]

    .map(REVIEW_NOTES)

    .fillna("")
)

print("\n[Topics requiring additional semantic review]")

display(

    df_topic_label_review.loc[

        df_topic_label_review["Review_required"]

    ].round(4)
)

# ==================================================
# 15. Export topic labeling results
# ==================================================

output_tables = {

    "Topic_Labels.csv":
        df_topic_labels,

    "Topic_Characterization_Labeled.csv":
        df_topic_characterization,

    "Topic_Representative_Documents_Labeled.csv":
        df_representative_documents,

    "Topic_Journal_Composition_Labeled.csv":
        df_topic_journal_composition,

    "Topic_Labeling_Reference_Labeled.csv":
        df_topic_labeling_reference,

    "Topic_Label_Review.csv":
        df_topic_label_review
}

for filename, dataframe in output_tables.items():

    dataframe.to_csv(

        TOPIC_CHARACTERIZATION_DIR / filename,

        index=False,

        encoding="utf-8-sig"
    )

# ==================================================
# 16. Export Table 4
# ==================================================

table4_outputs = {

    "Table_4_All_77_Topics.csv":
        df_table4,

    "Table_4_Publication_Ready.csv":
        df_table4_display,

    "Table_4_Compact.csv":
        df_table4_compact,

    "Table_4_Top20.csv":
        df_table4_top20
}

for filename, dataframe in table4_outputs.items():

    dataframe.to_csv(

        TABLE_DIR / filename,

        index=False,

        encoding="utf-8-sig"
    )

# ==================================================
# 17. Export labeled document-level datasets
# ==================================================

dataset_outputs = {

    "Veterinary_Final_Topic_Dataset_Labeled":
        df_topic_final,

    "Veterinary_Assigned_Topic_Dataset_Labeled":
        df_topic_assigned,

    "Veterinary_Outlier_Dataset_Labeled":
        df_topic_outliers
}

for filename, dataframe in dataset_outputs.items():

    dataframe.to_csv(

        FINAL_MODEL_DIR / f"{filename}.csv",

        index=False,

        encoding="utf-8-sig"
    )

# ==================================================
# 18. Save labeled BERTopic model
# ==================================================

import joblib

LABELED_MODEL_PATH = (

    FINAL_MODEL_DIR

    / "Veterinary_Final_BERTopic_Model_Labeled.joblib"
)

joblib.dump(

    final_topic_model,

    LABELED_MODEL_PATH,

    compress=0
)

# ==================================================
# 19. Save topic label metadata
# ==================================================

labeling_metadata = {

    "selected_model":
        SELECTED_MODEL_ID,

    "number_of_topics":
        len(TOPIC_LABELS),

    "labeling_method":
        "LLM-assisted semantic labeling",

    "labeling_reference": [

        "Top 10 c-TF-IDF keywords",

        "Five centroid-nearest representative article titles",

        "Dominant journals"
    ],

    "topic_labels":
        TOPIC_LABELS,

    "short_topic_labels":
        TOPIC_SHORT_LABELS,

    "review_notes":
        REVIEW_NOTES,

    "human_review_status":
        "Pending domain-expert verification",

    "topic_assignments_modified":
        False,

    "topic_keywords_modified":
        False
}

with open(

    FINAL_MODEL_DIR / "Topic_Labeling_Metadata.json",

    "w",

    encoding="utf-8"

) as f:

    json.dump(

        labeling_metadata,

        f,

        indent=2,

        ensure_ascii=False
    )

# ==================================================
# 20. Final validation
# ==================================================

assert len(df_topic_labels) == 77

assert len(df_table4) == 77

assert df_table4["Research theme"].notna().all()

assert df_topic_final["Topic_label"].notna().all()

assert df_topic_final["Topic_short_label"].notna().all()

assert df_topic_final["Document_ID"].is_unique

assert len(df_topic_final) == len(final_topics)

assert np.array_equal(

    df_topic_final["Topic"].to_numpy(),

    final_topics
)

assert np.array_equal(

    np.asarray(final_topic_model.topics_),

    final_topics
)

assert df_table4["Documents (n)"].sum() == 79798

assert np.isclose(

    df_table4["Proportion (%)"].sum(),

    100.0
)

assert len(df_topic_assigned) == 79798

assert len(df_topic_outliers) == 33939

# ==================================================
# 21. Standard variables for subsequent figures
# ==================================================

topic_label_map = TOPIC_LABELS.copy()

topic_short_label_map = TOPIC_SHORT_LABELS.copy()

topic_display_label_map = {

    topic_id:

        f"T{topic_id}: {TOPIC_SHORT_LABELS[topic_id]}"

    for topic_id in TOPIC_LABELS
}

# ==================================================
# 22. Final report
# ==================================================

print("\n" + "=" * 75)
print("SEMANTIC TOPIC LABELING COMPLETED")
print("=" * 75)

print(f"Labeled topics: {len(TOPIC_LABELS)}")

print(f"Total documents: {len(df_topic_final):,}")

print(f"Assigned documents: {len(df_topic_assigned):,}")

print(f"Outlier documents: {len(df_topic_outliers):,}")

print(f"Representative documents: {len(df_representative_documents):,}")

print(f"Topics flagged for review: {len(REVIEW_NOTES)}")

print("\nTable 4 generated.")

print("Full and short topic labels saved.")

print("Labeled document datasets saved.")

print("Original topic assignments preserved.")

print("Original topic keywords preserved.")

print("All validation checks passed.")

print("No model retraining.")

print("No figures generated or saved.")

print("\nReady for Cell 21: Topic distribution.")

gc.collect()

# %% [markdown]
# ## 13. Hierarchical topic structure and Fig. 6
# 
# The source evaluated 2–12 superordinate clusters, allowed singleton clusters and selected six. Subsequent cells refine display layout without retraining.

# %%
# ==================================================
# Cell 21-A. Hierarchical clustering of topic centroids
# ==================================================

import gc
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.cluster.hierarchy import (
    linkage,
    cut_tree,
    dendrogram,
    leaves_list,
    cophenet
)

from scipy.spatial.distance import squareform

from sklearn.metrics import silhouette_score

from matplotlib.colors import to_hex

from IPython.display import display

# ==================================================
# 1. Configuration
# ==================================================

MIN_CLUSTERS = 2

MAX_CLUSTERS = 12

MIN_TOPICS_PER_CLUSTER = 1

LINKAGE_METHOD = "average"

RANDOM_STATE = 42

HIERARCHICAL_DIR = (
    FINAL_MODEL_DIR / "Hierarchical_Clustering"
)

HIERARCHICAL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

print("=" * 75)
print("HIERARCHICAL CLUSTERING OF TOPIC CENTROIDS")
print("=" * 75)

# ==================================================
# 2. Validate topic centroids
# ==================================================

topic_ids = np.asarray(
    final_topic_ids,
    dtype=int
)

centroid_matrix = np.asarray(
    final_topic_centroids,
    dtype=np.float64
)

N_TOPICS = len(topic_ids)

assert N_TOPICS == 77

assert centroid_matrix.shape == (77, 384)

assert len(np.unique(topic_ids)) == N_TOPICS

assert np.isfinite(centroid_matrix).all()

# Normalize centroids

centroid_matrix = (

    centroid_matrix

    / np.linalg.norm(
        centroid_matrix,
        axis=1,
        keepdims=True
    )
)

print(f"Number of topics: {N_TOPICS}")

print(
    f"Centroid matrix shape: "
    f"{centroid_matrix.shape}"
)

# ==================================================
# 3. Cosine similarity and distance matrices
# ==================================================

similarity_matrix = np.clip(

    centroid_matrix
    @ centroid_matrix.T,

    -1.0,

    1.0
)

similarity_matrix = (

    similarity_matrix
    + similarity_matrix.T

) / 2

np.fill_diagonal(
    similarity_matrix,
    1.0
)

distance_matrix = np.clip(

    1.0 - similarity_matrix,

    0.0,

    2.0
)

np.fill_diagonal(
    distance_matrix,
    0.0
)

assert np.allclose(
    distance_matrix,
    distance_matrix.T
)

assert np.allclose(
    np.diag(distance_matrix),
    0
)

assert np.allclose(

    similarity_matrix,

    final_topic_similarity,

    atol=1e-5
)

condensed_distance = squareform(

    distance_matrix,

    checks=True
)

# ==================================================
# 4. Hierarchical clustering
# ==================================================

Z_topic = linkage(

    condensed_distance,

    method=LINKAGE_METHOD,

    optimal_ordering=True
)

assert Z_topic.shape == (
    N_TOPICS - 1,
    4
)

# Cophenetic correlation coefficient

cophenetic_correlation, _ = cophenet(

    Z_topic,

    condensed_distance
)

print(
    f"\nCophenetic correlation: "
    f"{cophenetic_correlation:.4f}"
)

# ==================================================
# 5. Evaluate candidate cluster numbers
# ==================================================

evaluation_records = []

hierarchical_candidate_labels = {}

upper_i, upper_j = np.triu_indices(

    N_TOPICS,

    k=1
)

pairwise_similarity = similarity_matrix[
    upper_i,
    upper_j
]

for k in range(

    MIN_CLUSTERS,

    MAX_CLUSTERS + 1
):

    # Generate exactly k clusters

    labels = cut_tree(

        Z_topic,

        n_clusters=k

    ).ravel().astype(int)

    hierarchical_candidate_labels[k] = (
        labels.copy()
    )

    unique_labels, cluster_sizes = np.unique(

        labels,

        return_counts=True
    )

    assert len(unique_labels) == k

    # ----------------------------------------------
    # Silhouette score
    # ----------------------------------------------

    silhouette = silhouette_score(

        distance_matrix,

        labels,

        metric="precomputed"
    )

    # ----------------------------------------------
    # Intra-/inter-cluster similarities
    # ----------------------------------------------

    same_cluster = (

        labels[upper_i]

        == labels[upper_j]
    )

    intra_similarity = (

        pairwise_similarity[
            same_cluster
        ].mean()

        if same_cluster.any()

        else np.nan
    )

    inter_similarity = (

        pairwise_similarity[
            ~same_cluster
        ].mean()

        if (~same_cluster).any()

        else np.nan
    )

    similarity_gap = (

        intra_similarity

        - inter_similarity
    )

    # ----------------------------------------------
    # Cluster size diagnostics
    # ----------------------------------------------

    cluster_size_cv = (

        cluster_sizes.std(ddof=0)

        / cluster_sizes.mean()
    )

    singleton_clusters = int(

        np.sum(cluster_sizes == 1)
    )

    eligible = bool(

        cluster_sizes.min()

        >= MIN_TOPICS_PER_CLUSTER
    )

    evaluation_records.append({

        "Number_of_clusters":
            k,

        "Silhouette_score":
            float(silhouette),

        "Mean_intracluster_similarity":
            float(intra_similarity),

        "Mean_intercluster_similarity":
            float(inter_similarity),

        "Similarity_gap":
            float(similarity_gap),

        "Cluster_size_CV":
            float(cluster_size_cv),

        "Minimum_cluster_size":
            int(cluster_sizes.min()),

        "Maximum_cluster_size":
            int(cluster_sizes.max()),

        "Singleton_clusters":
            singleton_clusters,

        "Eligible":
            eligible
    })

df_hierarchical_evaluation = pd.DataFrame(

    evaluation_records
)

print("\n[Candidate cluster evaluation]")

display(

    df_hierarchical_evaluation.round(4)
)

# ==================================================
# 6. Select number of superordinate clusters
# ==================================================

# Primary criterion:
# Maximum silhouette score among eligible solutions.
#
# Structural constraint:
# Each cluster must contain at least two topics.
#
# Tie-breaking:
# Prefer fewer clusters.

eligible_solutions = (

    df_hierarchical_evaluation.loc[

        df_hierarchical_evaluation["Eligible"]
    ]

    .sort_values(

        [
            "Silhouette_score",
            "Number_of_clusters"
        ],

        ascending=[False, True]
    )
)

if eligible_solutions.empty:

    raise ValueError(

        "No eligible hierarchical clustering solution. "
        "Inspect candidate cluster sizes before "
        "relaxing the structural constraint."
    )

selected_hierarchical_metrics = (

    eligible_solutions.iloc[0]
)

SELECTED_N_CLUSTERS = int(

    selected_hierarchical_metrics[
        "Number_of_clusters"
    ]
)

raw_cluster_labels = (

    hierarchical_candidate_labels[
        SELECTED_N_CLUSTERS
    ].copy()
)

print("\n[Selected hierarchical solution]")

display(

    selected_hierarchical_metrics.to_frame(

        name="Selected solution"
    )
)

# ==================================================
# 7. Construct topic-level cluster mapping
# ==================================================

df_topic_clusters = pd.DataFrame({

    "Topic":
        topic_ids,

    "Raw_cluster":
        raw_cluster_labels
})

df_topic_clusters = (

    df_topic_clusters.merge(

        df_topic_characterization[

            [
                "Topic",
                "Topic_ID",
                "Topic_label",
                "Topic_short_label",
                "Documents",
                "Keywords"
            ]
        ],

        on="Topic",

        how="left",

        validate="one_to_one"
    )
)

assert df_topic_clusters[
    "Topic_label"
].notna().all()

# ==================================================
# 8. Renumber clusters by document frequency
# ==================================================

# C1 represents the largest superordinate cluster
# by the number of assigned documents.

cluster_order = (

    df_topic_clusters

    .groupby("Raw_cluster")["Documents"]

    .sum()

    .reset_index()

    .sort_values(

        ["Documents", "Raw_cluster"],

        ascending=[False, True]
    )
)

cluster_id_map = {

    int(raw_cluster): new_cluster

    for new_cluster, raw_cluster in enumerate(

        cluster_order["Raw_cluster"],

        start=1
    )
}

df_topic_clusters["Cluster"] = (

    df_topic_clusters["Raw_cluster"]

    .map(cluster_id_map)

    .astype(int)
)

df_topic_clusters["Cluster_ID"] = (

    "C"

    + df_topic_clusters["Cluster"].astype(str)
)

# Placeholder names for subsequent semantic labeling

df_topic_clusters["Cluster_label"] = (

    df_topic_clusters["Cluster_ID"]
)

# ==================================================
# 9. Assign Nature-inspired cluster colors
# ==================================================

NATURE_PALETTE = [

    "#4DBBD5",
    "#E64B35",
    "#00A087",
    "#3C5488",
    "#F39B7F",
    "#8491B4",
    "#91D1C2",
    "#B09C85",
    "#DC0000",
    "#7E6148",
    "#B24745",
    "#6A6599"
]

assert SELECTED_N_CLUSTERS <= len(
    NATURE_PALETTE
)

CLUSTER_COLORS = {

    cluster_id:

        NATURE_PALETTE[cluster_id - 1]

    for cluster_id in range(

        1,

        SELECTED_N_CLUSTERS + 1
    )
}

df_topic_clusters["Cluster_color"] = (

    df_topic_clusters["Cluster"]

    .map(CLUSTER_COLORS)
)

df_topic_clusters = (

    df_topic_clusters

    .sort_values("Topic")

    .reset_index(drop=True)
)

# ==================================================
# 10. Construct cluster summary
# ==================================================

cluster_summary_records = []

for cluster_id, group in (

    df_topic_clusters.groupby("Cluster")
):

    group = group.sort_values(

        "Documents",

        ascending=False
    )

    cluster_topic_ids = (

        group["Topic"]

        .astype(int)

        .tolist()
    )

    cluster_indices = np.flatnonzero(

        np.isin(

            topic_ids,

            cluster_topic_ids
        )
    )

    cluster_similarity = similarity_matrix[

        np.ix_(

            cluster_indices,

            cluster_indices
        )
    ]

    cluster_upper = cluster_similarity[

        np.triu_indices(

            len(cluster_indices),

            k=1
        )
    ]

    cluster_documents = int(

        group["Documents"].sum()
    )

    cluster_summary_records.append({

        "Cluster":
            int(cluster_id),

        "Cluster_ID":
            f"C{cluster_id}",

        "Cluster_label":
            f"C{cluster_id}",

        "Number_of_topics":
            len(group),

        "Documents":
            cluster_documents,

        "Document_share_percent":

            cluster_documents

            / df_topic_clusters["Documents"].sum()

            * 100,

        "Mean_intracluster_similarity":

            float(cluster_upper.mean())

            if len(cluster_upper) > 0

            else np.nan,

        "Topic_IDs":

            ", ".join(
                group["Topic_ID"]
            ),

        "Research_themes":

            "; ".join(
                group["Topic_label"]
            ),

        "Color":

            CLUSTER_COLORS[cluster_id]
    })

df_cluster_summary = (

    pd.DataFrame(cluster_summary_records)

    .sort_values("Cluster")

    .reset_index(drop=True)
)

pd.set_option(
    "display.max_colwidth",
    None
)

print("\n[Superordinate research clusters]")

display(

    df_cluster_summary.round(4)
)

# ==================================================
# 11. Detailed cluster composition
# ==================================================

for cluster_id, group in (

    df_topic_clusters.groupby("Cluster")
):

    group = group.sort_values(

        "Documents",

        ascending=False
    )

    print("\n" + "=" * 75)

    print(
        f"C{cluster_id} | "
        f"{len(group)} topics | "
        f"{group['Documents'].sum():,} documents"
    )

    print("=" * 75)

    display(

        group[

            [
                "Topic_ID",
                "Topic_label",
                "Documents",
                "Cluster_color"
            ]
        ]

        .reset_index(drop=True)
    )

# ==================================================
# 12. Hierarchical topic order
# ==================================================

hierarchical_leaf_indices = leaves_list(
    Z_topic
)

hierarchical_topic_order = (

    topic_ids[
        hierarchical_leaf_indices
    ]
)

hierarchical_similarity_matrix = (

    similarity_matrix[

        np.ix_(

            hierarchical_leaf_indices,

            hierarchical_leaf_indices
        )
    ]
)

df_hierarchical_similarity = pd.DataFrame(

    hierarchical_similarity_matrix,

    index=[

        f"T{topic_id}"

        for topic_id in hierarchical_topic_order
    ],

    columns=[

        f"T{topic_id}"

        for topic_id in hierarchical_topic_order
    ]
)

# ==================================================
# 13. Standard mapping variables
# ==================================================

topic_cluster_map = (

    df_topic_clusters

    .set_index("Topic")["Cluster"]

    .to_dict()
)

topic_cluster_id_map = (

    df_topic_clusters

    .set_index("Topic")["Cluster_ID"]

    .to_dict()
)

topic_color_map = (

    df_topic_clusters

    .set_index("Topic")["Cluster_color"]

    .to_dict()
)

# ==================================================
# 14. Add cluster labels to document datasets
# ==================================================

df_topic_final["Cluster"] = (

    df_topic_final["Topic"]

    .map(topic_cluster_map)

    .fillna(-1)

    .astype(int)
)

df_topic_final["Cluster_ID"] = (

    df_topic_final["Topic"]

    .map(topic_cluster_id_map)

    .fillna("Outlier")
)

df_topic_final["Cluster_color"] = (

    df_topic_final["Topic"]

    .map(topic_color_map)

    .fillna("#B1B1B1")
)

df_topic_assigned = (

    df_topic_final.loc[

        df_topic_final["Topic"] != -1
    ]

    .copy()

    .reset_index(drop=True)
)

df_topic_outliers = (

    df_topic_final.loc[

        df_topic_final["Topic"] == -1
    ]

    .copy()

    .reset_index(drop=True)
)

# ==================================================
# 15. Add cluster information to topic tables
# ==================================================

for dataframe in [

    df_topic_characterization,

    df_valid_topic_summary
]:

    dataframe["Cluster"] = (

        dataframe["Topic"]

        .map(topic_cluster_map)
    )

    dataframe["Cluster_ID"] = (

        dataframe["Topic"]

        .map(topic_cluster_id_map)
    )

    dataframe["Cluster_color"] = (

        dataframe["Topic"]

        .map(topic_color_map)
    )

# ==================================================
# 16. Diagnostic figure: silhouette score
# ==================================================

plt.rcParams.update({

    "font.family": "Arial",

    "font.size": 11,

    "axes.labelsize": 14,

    "axes.labelweight": "bold",

    "axes.linewidth": 1.0,

    "figure.dpi": 200,

    "figure.facecolor": "white",

    "axes.facecolor": "white",

    "savefig.bbox": None,

    "figure.autolayout": False,

    "figure.constrained_layout.use": False
})

fig = plt.figure(

    figsize=(5.5, 4.0),

    dpi=200
)

ax = fig.add_axes(

    [0.17, 0.18, 0.79, 0.77]
)

ax.plot(

    df_hierarchical_evaluation[
        "Number_of_clusters"
    ],

    df_hierarchical_evaluation[
        "Silhouette_score"
    ],

    color="#3C5488",

    linewidth=1.2,

    marker="o",

    markersize=6,

    markerfacecolor="white",

    markeredgewidth=1.2,

    zorder=3
)

# Highlight eligible solutions

eligible_plot = (

    df_hierarchical_evaluation.loc[

        df_hierarchical_evaluation["Eligible"]
    ]
)

ax.scatter(

    eligible_plot["Number_of_clusters"],

    eligible_plot["Silhouette_score"],

    color="#00A087",

    s=45,

    edgecolor="black",

    linewidth=0.5,

    label="Eligible solutions",

    zorder=4
)

# Highlight selected solution

ax.scatter(

    SELECTED_N_CLUSTERS,

    selected_hierarchical_metrics[
        "Silhouette_score"
    ],

    color="#E64B35",

    s=100,

    edgecolor="black",

    linewidth=0.7,

    label="Selected solution",

    zorder=5
)

ax.set_xlabel(

    "Number of clusters",

    fontsize=14,

    fontweight="bold"
)

ax.set_ylabel(

    "Silhouette score",

    fontsize=14,

    fontweight="bold"
)

ax.xaxis.set_label_coords(
    0.5,
    -0.15
)

ax.yaxis.set_label_coords(
    -0.13,
    0.5
)

ax.set_xticks(

    np.arange(

        MIN_CLUSTERS,

        MAX_CLUSTERS + 1
    )
)

# Preserve negative values if present

min_score = (

    df_hierarchical_evaluation[
        "Silhouette_score"
    ].min()
)

max_score = (

    df_hierarchical_evaluation[
        "Silhouette_score"
    ].max()
)

ymin = min(

    0.0,

    np.floor(min_score / 0.05) * 0.05
)

ymax = max(

    0.05,

    np.ceil(
        (max_score + 0.01) / 0.05
    ) * 0.05
)

ax.set_ylim(
    ymin,
    ymax
)

ax.tick_params(

    axis="both",

    direction="out",

    labelsize=11,

    width=1,

    length=4
)

ax.legend(

    frameon=False,

    fontsize=9,

    loc="best"
)

for spine in ax.spines.values():

    spine.set_visible(True)

    spine.set_linewidth(1.0)

ax.grid(False)

ax.minorticks_off()

plt.show()

plt.close(fig)

# ==================================================
# 17. Diagnostic figure: hierarchical dendrogram
# ==================================================

# Diagnostic only.
# Final publication panels will be generated later.

fig = plt.figure(

    figsize=(12, 4.5),

    dpi=200
)

ax = fig.add_axes(

    [0.08, 0.20, 0.90, 0.75]
)

# Determine the cluster membership of each tree node

topic_index_to_cluster = {

    i: topic_cluster_map[int(topic_id)]

    for i, topic_id in enumerate(topic_ids)
}

node_memberships = {

    i: {topic_index_to_cluster[i]}

    for i in range(N_TOPICS)
}

for i, row in enumerate(Z_topic):

    left_node = int(row[0])

    right_node = int(row[1])

    node_memberships[N_TOPICS + i] = (

        node_memberships[left_node]

        | node_memberships[right_node]
    )

def dendrogram_link_color(node_id):

    memberships = node_memberships[node_id]

    if len(memberships) == 1:

        cluster_id = next(
            iter(memberships)
        )

        return CLUSTER_COLORS[cluster_id]

    return "#808080"

dendrogram(

    Z_topic,

    labels=[

        f"T{topic_id}"

        for topic_id in topic_ids
    ],

    leaf_rotation=90,

    leaf_font_size=8,

    link_color_func=dendrogram_link_color,

    above_threshold_color="#808080",

    ax=ax
)

ax.set_xlabel(

    "Topic",

    fontsize=14,

    fontweight="bold"
)

ax.set_ylabel(

    "Cosine distance",

    fontsize=14,

    fontweight="bold"
)

ax.set_ylim(

    bottom=0
)

ax.tick_params(

    axis="y",

    labelsize=11,

    direction="out"
)

ax.tick_params(

    axis="x",

    length=0
)

for spine in ax.spines.values():

    spine.set_visible(True)

    spine.set_linewidth(1.0)

ax.grid(False)

ax.minorticks_off()

plt.show()

plt.close(fig)

# ==================================================
# 18. Export numerical results
# ==================================================

output_tables = {

    "Hierarchical_Cluster_Evaluation.csv":
        df_hierarchical_evaluation,

    "Topic_Cluster_Mapping.csv":
        df_topic_clusters,

    "Superordinate_Cluster_Summary.csv":
        df_cluster_summary
}

for filename, dataframe in (

    output_tables.items()
):

    dataframe.to_csv(

        HIERARCHICAL_DIR / filename,

        index=False,

        encoding="utf-8-sig"
    )

df_hierarchical_similarity.to_csv(

    HIERARCHICAL_DIR
    / "Hierarchical_Topic_Similarity.csv",

    encoding="utf-8-sig"
)

np.save(

    HIERARCHICAL_DIR
    / "Topic_Hierarchical_Linkage.npy",

    Z_topic,

    allow_pickle=False
)

np.save(

    HIERARCHICAL_DIR
    / "Hierarchical_Topic_Order.npy",

    hierarchical_topic_order,

    allow_pickle=False
)

# ==================================================
# 19. Save hierarchical clustering metadata
# ==================================================

hierarchical_metadata = {

    "selected_bertopic_model":
        SELECTED_MODEL_ID,

    "number_of_topics":
        N_TOPICS,

    "centroid_dimension":
        384,

    "distance_metric":
        "cosine",

    "linkage_method":
        LINKAGE_METHOD,

    "candidate_cluster_range":
        [MIN_CLUSTERS, MAX_CLUSTERS],

    "minimum_topics_per_cluster":
        MIN_TOPICS_PER_CLUSTER,

    "selected_number_of_clusters":
        SELECTED_N_CLUSTERS,

    "selection_criterion":
        "Maximum silhouette among eligible solutions",

    "selected_silhouette_score":

        float(
            selected_hierarchical_metrics[
                "Silhouette_score"
            ]
        ),

    "cophenetic_correlation":
        float(cophenetic_correlation),

    "cluster_colors":
        CLUSTER_COLORS,

    "original_topic_assignments_modified":
        False,

    "superordinate_cluster_names":
        "Pending semantic labeling"
}

with open(

    HIERARCHICAL_DIR
    / "Hierarchical_Clustering_Metadata.json",

    "w",

    encoding="utf-8"

) as f:

    json.dump(

        hierarchical_metadata,

        f,

        indent=2,

        ensure_ascii=False
    )

# ==================================================
# 20. Final validation
# ==================================================

assert len(df_topic_clusters) == 77

assert df_topic_clusters["Topic"].is_unique

assert df_topic_clusters[
    "Cluster"
].nunique() == SELECTED_N_CLUSTERS

assert df_topic_clusters[
    "Documents"
].sum() == 79798

assert df_cluster_summary[
    "Number_of_topics"
].sum() == 77

assert df_cluster_summary[
    "Documents"
].sum() == 79798

assert np.isclose(

    df_cluster_summary[
        "Document_share_percent"
    ].sum(),

    100.0
)

assert (

    df_cluster_summary[
        "Number_of_topics"
    ].min()

    >= MIN_TOPICS_PER_CLUSTER
)

assert np.array_equal(

    df_topic_final["Topic"].to_numpy(),

    final_topics
)

assert len(df_topic_assigned) == 79798

assert len(df_topic_outliers) == 33939

assert set(hierarchical_topic_order) == set(
    final_topic_ids
)

# ==================================================
# 21. Final report
# ==================================================

print("\n" + "=" * 75)
print("HIERARCHICAL CLUSTERING COMPLETED")
print("=" * 75)

print(
    f"Original topics: "
    f"{N_TOPICS}"
)

print(
    f"Selected superordinate clusters: "
    f"{SELECTED_N_CLUSTERS}"
)

print(
    f"Silhouette score: "
    f"{selected_hierarchical_metrics['Silhouette_score']:.4f}"
)

print(
    f"Cophenetic correlation: "
    f"{cophenetic_correlation:.4f}"
)

print(
    f"Assigned documents: "
    f"{len(df_topic_assigned):,}"
)

print(
    f"Outlier documents: "
    f"{len(df_topic_outliers):,}"
)

print("\nOriginal 77 topics preserved.")

print("Original document assignments preserved.")

print("Cluster mapping and colors generated.")

print("Numerical results saved.")

print("Diagnostic figures displayed only.")

print("No figure files saved.")

print("No BERTopic retraining.")

print("All validation checks passed.")

print("\nReady for Cell 21-B.")

gc.collect()

# %%
# ==================================================
# Cell 21-A-1. Redraw Fig. 6(b) and Fig. 6(c)
# ==================================================

import numpy as np
import matplotlib.pyplot as plt

from scipy.cluster.hierarchy import dendrogram
from matplotlib.ticker import FormatStrFormatter
from matplotlib_inline.backend_inline import set_matplotlib_formats

_run_notebook_magic('matplotlib', 'inline')
_run_notebook_magic('config', "InlineBackend.print_figure_kwargs = {'bbox_inches': None}")

set_matplotlib_formats("png", bbox_inches=None)

# ==================================================
# 1. Global figure settings
# ==================================================

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 11,
    "font.weight": "normal",
    "axes.labelsize": 14,
    "axes.labelweight": "bold",
    "axes.linewidth": 1.0,
    "axes.edgecolor": "black",
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "figure.dpi": 200,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "axes.unicode_minus": False,
    "savefig.bbox": None,
    "figure.autolayout": False,
    "figure.constrained_layout.use": False
})

DPI = 200

# ==================================================
# 2. Common axis styling
# ==================================================

def style_axis(ax):

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(1.0)
        spine.set_zorder(2)

    ax.tick_params(
        axis="both",
        which="major",
        direction="out",
        length=4,
        width=1.0,
        labelsize=11,
        pad=4,
        top=False,
        right=False
    )

    for label in (
        ax.get_xticklabels()
        + ax.get_yticklabels()
    ):
        label.set_fontweight("normal")

    ax.grid(False)
    ax.minorticks_off()


# ==================================================
# 3. Fig. 6(b) — Silhouette score
# ==================================================

plot_data = (
    df_hierarchical_evaluation
    .sort_values("Number_of_clusters")
    .reset_index(drop=True)
)

x = plot_data["Number_of_clusters"].to_numpy()
y = plot_data["Silhouette_score"].to_numpy()

selected_k = SELECTED_N_CLUSTERS

selected_score = float(
    selected_hierarchical_metrics["Silhouette_score"]
)

# ----------------------------------------------
# Fixed canvas
# ----------------------------------------------

fig = plt.figure(
    figsize=(4, 3),
    dpi=DPI,
    facecolor="none"
)

ax = fig.add_axes([
    0.19,  # Left
    0.20,  # Bottom
    0.76,  # Width
    0.74   # Height
])

# ----------------------------------------------
# Connecting line
# ----------------------------------------------

ax.plot(
    x,
    y,
    color="#949495",
    linewidth=1.2,
    zorder=4,
    clip_on=False
)

# ----------------------------------------------
# Hollow circle markers
# ----------------------------------------------

ax.scatter(
    x,
    y,
    s=45,
    facecolors="none",
    edgecolors="#949495",
    linewidths=1.2,
    zorder=5,
    clip_on=False
)

# ----------------------------------------------
# Selected solution
# ----------------------------------------------

ax.scatter(
    selected_k,
    selected_score,
    s=85,
    facecolors="#E64B35",
    edgecolors="black",
    linewidths=0.7,
    zorder=6,
    clip_on=False,
    label="Selected solution"
)

# ----------------------------------------------
# X-axis
# ----------------------------------------------

ax.set_xticks(
    np.arange(
        int(x.min()),
        int(x.max()) + 1
    )
)

ax.set_xlim(
    x.min(),
    x.max()
)

ax.margins(x=0)

ax.set_xlabel(
    "Number of clusters",
    fontsize=14,
    fontweight="bold",
    labelpad=8
)

# ----------------------------------------------
# Y-axis
# ----------------------------------------------

TICK_STEP = 0.05

ymin = min(
    0.0,
    np.floor(y.min() / TICK_STEP) * TICK_STEP
)

ymax = max(
    TICK_STEP,
    np.ceil(y.max() / TICK_STEP) * TICK_STEP
)

ax.set_yticks(
    np.arange(
        ymin,
        ymax + TICK_STEP / 2,
        TICK_STEP
    )
)

ax.set_ylim(ymin, ymax)

ax.yaxis.set_major_formatter(
    FormatStrFormatter("%.2f")
)

ax.set_ylabel(
    "Silhouette score",
    fontsize=14,
    fontweight="bold",
    labelpad=5
)

# ----------------------------------------------
# Final styling
# ----------------------------------------------

style_axis(ax)

ax.legend(
    loc="best",
    frameon=False,
    fontsize=9,
    handletextpad=0.4
)

plt.show()
plt.close(fig)


# ==================================================
# 4. Standard Python / Excel-style cluster colors
# ==================================================

STANDARD_COLORS = [
    "#1F77B4",  # Blue
    "#FFD700",  # Yellow
    "#FF7F0E",  # Orange
    "#2CA02C",  # Green
    "#7F7F7F",  # Gray
    "#D62728",  # Red
    "#9467BD",  # Purple
    "#17BECF",  # Cyan
    "#8C564B",  # Brown
    "#E377C2",  # Pink
    "#BCBD22",  # Olive
    "#393B79"   # Dark blue
]

assert SELECTED_N_CLUSTERS <= len(STANDARD_COLORS)

CLUSTER_COLORS = {
    cluster_id: STANDARD_COLORS[cluster_id - 1]
    for cluster_id in range(
        1,
        SELECTED_N_CLUSTERS + 1
    )
}

topic_color_map = {
    topic_id: CLUSTER_COLORS[cluster_id]
    for topic_id, cluster_id in topic_cluster_map.items()
}

UPPER_BRANCH_COLOR = "#949495"


# ==================================================
# 5. Fig. 6(c) — Hierarchical dendrogram
# ==================================================

topic_ids = np.asarray(
    final_topic_ids,
    dtype=int
)

N_TOPICS = len(topic_ids)

# ----------------------------------------------
# Identify cluster membership of tree nodes
# ----------------------------------------------

node_memberships = {
    i: {
        topic_cluster_map[int(topic_id)]
    }
    for i, topic_id in enumerate(topic_ids)
}

for i, row in enumerate(Z_topic):

    left_node = int(row[0])
    right_node = int(row[1])

    node_memberships[N_TOPICS + i] = (
        node_memberships[left_node]
        | node_memberships[right_node]
    )


def dendrogram_link_color(node_id):

    memberships = node_memberships[node_id]

    if len(memberships) == 1:

        cluster_id = next(iter(memberships))

        return CLUSTER_COLORS[cluster_id]

    return UPPER_BRANCH_COLOR


# ----------------------------------------------
# Fixed canvas
# Reduced bottom margin
# ----------------------------------------------

fig = plt.figure(
    figsize=(8, 3),
    dpi=DPI,
    facecolor="white"
)

ax = fig.add_axes([
    0.11,  # Left
    0.16,  # Bottom: reduced from 0.24
    0.86,  # Width
    0.78   # Height: increased from 0.70
])

# ----------------------------------------------
# Draw dendrogram
# ----------------------------------------------

dendrogram_result = dendrogram(
    Z_topic,
    labels=[
        f"T{topic_id}"
        for topic_id in topic_ids
    ],
    leaf_rotation=90,
    leaf_font_size=8,
    link_color_func=dendrogram_link_color,
    above_threshold_color=UPPER_BRANCH_COLOR,
    ax=ax
)

# ----------------------------------------------
# Branch line thickness
# ----------------------------------------------

for collection in ax.collections:

    collection.set_linewidth(1.2)
    collection.set_zorder(3)

# ----------------------------------------------
# Axis labels
# ----------------------------------------------

ax.set_xlabel(
    "Topic",
    fontsize=14,
    fontweight="bold",
    labelpad=3
)

ax.set_ylabel(
    "Cosine distance",
    fontsize=14,
    fontweight="bold",
    labelpad=5
)

# ----------------------------------------------
# Y-axis limits and ticks
# ----------------------------------------------

DISTANCE_STEP = 0.1

distance_max = float(
    Z_topic[:, 2].max()
)

distance_ymax = max(
    DISTANCE_STEP,
    np.ceil(
        distance_max / DISTANCE_STEP
    ) * DISTANCE_STEP
)

ax.set_yticks(
    np.arange(
        0,
        distance_ymax + DISTANCE_STEP / 2,
        DISTANCE_STEP
    )
)

ax.set_ylim(
    0,
    distance_ymax
)

ax.yaxis.set_major_formatter(
    FormatStrFormatter("%.1f")
)

# ----------------------------------------------
# X-axis limits
# ----------------------------------------------

ax.set_xlim(
    0,
    N_TOPICS * 10
)

ax.margins(x=0)

# ----------------------------------------------
# Final styling
# ----------------------------------------------

style_axis(ax)

ax.tick_params(
    axis="x",
    labelsize=8,
    length=0,
    pad=3
)

# ----------------------------------------------
# Apply cluster colors to topic labels
# ----------------------------------------------

for tick_label in ax.get_xticklabels():

    topic_id = int(
        tick_label.get_text().replace("T", "")
    )

    tick_label.set_color(
        topic_color_map[topic_id]
    )

    tick_label.set_fontweight("normal")

# ----------------------------------------------
# Check bottom label clipping
# ----------------------------------------------

fig.canvas.draw()

renderer = fig.canvas.get_renderer()

xlabel_bbox = ax.xaxis.label.get_window_extent(
    renderer
)

if xlabel_bbox.y0 < 0:

    print(
        "Warning: X-axis label extends beyond "
        "the figure canvas."
    )

plt.show()
plt.close(fig)


# ==================================================
# 6. Synchronize cluster color mapping
# ==================================================

df_topic_clusters["Cluster_color"] = (
    df_topic_clusters["Cluster"]
    .map(CLUSTER_COLORS)
)

df_cluster_summary["Color"] = (
    df_cluster_summary["Cluster"]
    .map(CLUSTER_COLORS)
)

for dataframe in [
    df_topic_characterization,
    df_valid_topic_summary
]:

    dataframe["Cluster_color"] = (
        dataframe["Topic"]
        .map(topic_color_map)
    )

for dataframe in [
    df_topic_final,
    df_topic_assigned,
    df_topic_outliers
]:

    dataframe["Cluster_color"] = (
        dataframe["Topic"]
        .map(topic_color_map)
        .fillna("#B1B1B1")
    )


# ==================================================
# 7. Final report
# ==================================================

print("=" * 65)
print("FIG. 6(b) AND FIG. 6(c) COMPLETED")
print("=" * 65)

print("Fig. 6(b): 4.0 × 3.0 inches")
print("Fig. 6(c): 7.5 × 3.5 inches")
print("Resolution: 200 dpi")

print("\nDendrogram layout:")
print("Left margin: 11%")
print("Bottom margin: 16%")
print("Right margin: 3%")
print("Top margin: 6%")
print("X-axis label padding: 3 pt")

print("\nCluster color mapping:")

for cluster_id, color in CLUSTER_COLORS.items():

    print(f"C{cluster_id}: {color}")

print("\nStandard Python / Excel-style colors applied.")
print("In-memory cluster colors updated.")
print("Original hierarchical structure preserved.")
print("No model retraining.")
print("No figure files saved.")

# %%
# ==================================================
# Cell 21-B. Fig. 6(a), Fig. 6(d), and Fig. 6(e)
# Topic distribution and semantic relationships
# ==================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.cluster.hierarchy import leaves_list
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist
from sklearn.manifold import MDS

from matplotlib.ticker import (
    FormatStrFormatter,
    StrMethodFormatter
)

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from matplotlib_inline.backend_inline import set_matplotlib_formats

from IPython.display import display

_run_notebook_magic('matplotlib', 'inline')
_run_notebook_magic('config', "InlineBackend.print_figure_kwargs = {'bbox_inches': None}")

set_matplotlib_formats("png", bbox_inches=None)

# ==================================================
# 1. Global figure settings
# ==================================================

DPI = 200

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 11,
    "font.weight": "normal",
    "axes.labelsize": 14,
    "axes.labelweight": "bold",
    "axes.linewidth": 1.0,
    "axes.edgecolor": "black",
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "figure.dpi": DPI,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "axes.unicode_minus": False,
    "savefig.bbox": None,
    "figure.autolayout": False,
    "figure.constrained_layout.use": False
})

FIGSIZE_A = (12, 3)
FIGSIZE_D = (6, 5)
FIGSIZE_E = (6, 5)

# ==================================================
# 2. Standard cluster colors
# ==================================================

STANDARD_COLORS = [
    "#1F77B4",  # Blue
    "#FFD700",  # Yellow
    "#FF7F0E",  # Orange
    "#2CA02C",  # Green
    "#7F7F7F",  # Gray
    "#D62728",  # Red
    "#9467BD",  # Purple
    "#17BECF",  # Cyan
    "#8C564B",  # Brown
    "#E377C2",  # Pink
    "#BCBD22",  # Olive
    "#393B79"   # Dark blue
]

CLUSTER_COLORS = {
    cluster_id: STANDARD_COLORS[cluster_id - 1]
    for cluster_id in range(
        1, SELECTED_N_CLUSTERS + 1
    )
}

topic_color_map = {
    topic_id: CLUSTER_COLORS[cluster_id]
    for topic_id, cluster_id in topic_cluster_map.items()
}

# ==================================================
# 3. Common axis styling
# ==================================================

def style_axis(ax):

    for spine in ax.spines.values():

        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(1.0)
        spine.set_zorder(2)

    ax.tick_params(
        axis="both",
        which="major",
        direction="out",
        length=4,
        width=1.0,
        labelsize=11,
        pad=4,
        top=False,
        right=False
    )

    for label in (
        ax.get_xticklabels()
        + ax.get_yticklabels()
    ):

        label.set_fontweight("normal")

    ax.grid(False)
    ax.minorticks_off()


# ==================================================
# 4. Prepare topic-level data
# ==================================================

topic_ids = np.asarray(
    final_topic_ids,
    dtype=int
)

N_TOPICS = len(topic_ids)

plot_topics = (
    df_topic_clusters
    .copy()
    .sort_values("Topic")
    .reset_index(drop=True)
)

plot_topics["Cluster_color"] = (
    plot_topics["Topic"]
    .map(topic_color_map)
)

assert N_TOPICS == 77

assert len(plot_topics) == N_TOPICS

assert plot_topics["Documents"].sum() == 79798

assert plot_topics["Cluster_color"].notna().all()

assert set(plot_topics["Topic"]) == set(topic_ids)

# Common legend

cluster_handles = [

    Patch(
        facecolor=CLUSTER_COLORS[cluster_id],
        edgecolor="black",
        linewidth=0.5,
        label=f"C{cluster_id}"
    )

    for cluster_id in sorted(CLUSTER_COLORS)
]

# ==================================================
# 5. Fig. 6(a) — Topic distribution
# ==================================================

fig = plt.figure(
    figsize=FIGSIZE_A,
    dpi=DPI,
    facecolor="white"
)

ax = fig.add_axes([
    0.075,  # Left
    0.19,   # Bottom
    0.91,   # Width
    0.74    # Height
])

x = np.arange(N_TOPICS)

document_counts = (
    plot_topics["Documents"]
    .to_numpy(dtype=int)
)

bar_colors = (
    plot_topics["Cluster_color"]
    .tolist()
)

# ----------------------------------------------
# Bar plot
# ----------------------------------------------

ax.bar(
    x,
    document_counts,
    width=0.80,
    color=bar_colors,
    edgecolor="black",
    linewidth=0.4,
    zorder=3
)

# ----------------------------------------------
# X-axis
# ----------------------------------------------

ax.set_xticks(x)

ax.set_xticklabels(
    plot_topics["Topic_ID"],
    rotation=90,
    fontsize=8
)

ax.set_xlim(
    -0.5,
    N_TOPICS - 0.5
)

ax.set_xlabel(
    "Topic",
    fontsize=14,
    fontweight="bold",
    labelpad=3
)

# ----------------------------------------------
# Y-axis
# ----------------------------------------------

Y_STEP = 3000

Y_MAX = max(
    15000,
    int(
        np.ceil(
            document_counts.max() / Y_STEP
        ) * Y_STEP
    )
)

ax.set_yticks(
    np.arange(
        0,
        Y_MAX + Y_STEP,
        Y_STEP
    )
)

ax.set_ylim(0, Y_MAX)

ax.yaxis.set_major_formatter(
    StrMethodFormatter("{x:,.0f}")
)

ax.set_ylabel(
    "Number of documents",
    fontsize=14,
    fontweight="bold",
    labelpad=5
)

# ----------------------------------------------
# Final styling
# ----------------------------------------------

style_axis(ax)

ax.tick_params(
    axis="x",
    labelsize=8,
    length=0,
    pad=3
)

# Topic label colors

for tick_label, topic_id in zip(
    ax.get_xticklabels(),
    plot_topics["Topic"]
):

    tick_label.set_color(
        topic_color_map[int(topic_id)]
    )

# Cluster legend

ax.legend(
    handles=cluster_handles,
    loc="upper right",
    ncol=min(6, SELECTED_N_CLUSTERS),
    frameon=False,
    fontsize=9,
    handlelength=1.1,
    handletextpad=0.4,
    columnspacing=1.0
)

plt.show()
plt.close(fig)

# ==================================================
# 6. Prepare semantic distance matrix
# ==================================================

centroids = np.asarray(
    final_topic_centroids,
    dtype=np.float64
)

assert centroids.shape == (N_TOPICS, 384)

centroids = (
    centroids
    / np.linalg.norm(
        centroids,
        axis=1,
        keepdims=True
    )
)

similarity_matrix = np.clip(
    centroids @ centroids.T,
    -1.0,
    1.0
)

similarity_matrix = (
    similarity_matrix
    + similarity_matrix.T
) / 2

np.fill_diagonal(
    similarity_matrix,
    1.0
)

distance_matrix = np.clip(
    1.0 - similarity_matrix,
    0.0,
    2.0
)

np.fill_diagonal(
    distance_matrix,
    0.0
)

assert np.allclose(
    similarity_matrix,
    final_topic_similarity,
    atol=1e-5
)

# ==================================================
# 7. Metric multidimensional scaling
# ==================================================

# Project the 77 topic centroids into 2D using
# pairwise cosine distances.

mds_model = MDS(
    n_components=2,
    metric=True,
    dissimilarity="precomputed",
    random_state=42,
    n_init=20,
    max_iter=1000,
    eps=1e-6,
    n_jobs=1
)

mds_coordinates = mds_model.fit_transform(
    distance_matrix
)

assert mds_coordinates.shape == (N_TOPICS, 2)

assert np.isfinite(mds_coordinates).all()

# ==================================================
# 8. Evaluate 2D projection quality
# ==================================================

upper_indices = np.triu_indices(
    N_TOPICS,
    k=1
)

original_distances = (
    distance_matrix[upper_indices]
)

projected_distances = pdist(
    mds_coordinates,
    metric="euclidean"
)

projection_spearman, projection_pvalue = (
    spearmanr(
        original_distances,
        projected_distances
    )
)

# Normalized stress (Stress-1)

normalized_stress = np.sqrt(

    np.sum(
        (
            original_distances
            - projected_distances
        ) ** 2
    )

    / np.sum(
        projected_distances ** 2
    )
)

df_mds_diagnostics = pd.DataFrame([{
    "Number_of_topics": N_TOPICS,
    "Projection_method": "Metric MDS",
    "Input_distance": "Cosine distance",
    "Random_state": 42,
    "Raw_stress": float(mds_model.stress_),
    "Normalized_stress_1": float(normalized_stress),
    "Distance_Spearman_rho": float(projection_spearman)
}])

print("\n[MDS projection diagnostics]")

display(
    df_mds_diagnostics.round(4)
)

# ==================================================
# 9. Construct topic coordinates
# ==================================================

df_topic_coordinates = pd.DataFrame({
    "Topic": topic_ids,
    "Dimension_1": mds_coordinates[:, 0],
    "Dimension_2": mds_coordinates[:, 1]
})

df_topic_coordinates = (
    df_topic_coordinates.merge(
        plot_topics[
            [
                "Topic",
                "Topic_ID",
                "Topic_label",
                "Topic_short_label",
                "Documents",
                "Cluster",
                "Cluster_ID",
                "Cluster_color"
            ]
        ],
        on="Topic",
        how="left",
        validate="one_to_one"
    )
)

assert df_topic_coordinates[
    "Documents"
].notna().all()

# ==================================================
# 10. Bubble size configuration
# ==================================================

# Bubble AREA is proportional to document count.
# No logarithmic or square-root transformation.

MAX_BUBBLE_AREA = 1800

BUBBLE_SCALE = (
    MAX_BUBBLE_AREA
    / df_topic_coordinates["Documents"].max()
)

df_topic_coordinates["Bubble_area"] = (
    df_topic_coordinates["Documents"]
    * BUBBLE_SCALE
)

# Draw large bubbles first to reduce occlusion.

bubble_data = (
    df_topic_coordinates
    .sort_values(
        "Documents",
        ascending=False
    )
    .reset_index(drop=True)
)

# ==================================================
# 11. Fig. 6(d) — Inter-topic distance map
# ==================================================

fig = plt.figure(
    figsize=FIGSIZE_D,
    dpi=DPI,
    facecolor="white"
)

ax = fig.add_axes([
    0.15,  # Left
    0.14,  # Bottom
    0.80,  # Width
    0.79   # Height
])

# ----------------------------------------------
# Reference lines
# ----------------------------------------------

ax.axhline(
    0,
    color="#C5C5C5",
    linewidth=0.8,
    linestyle="--",
    zorder=1
)

ax.axvline(
    0,
    color="#C5C5C5",
    linewidth=0.8,
    linestyle="--",
    zorder=1
)

# ----------------------------------------------
# Topic bubbles
# ----------------------------------------------

for row in bubble_data.itertuples():

    ax.scatter(
        row.Dimension_1,
        row.Dimension_2,
        s=row.Bubble_area,
        facecolor=row.Cluster_color,
        edgecolor="black",
        linewidth=0.6,
        alpha=0.50,
        zorder=3
    )

# ----------------------------------------------
# Topic labels
# ----------------------------------------------

# Label all 77 topics.

LABEL_ALL_TOPICS = True

N_LABEL_TOPICS = 20

if LABEL_ALL_TOPICS:

    label_data = df_topic_coordinates

else:

    label_data = (
        df_topic_coordinates
        .nlargest(
            N_LABEL_TOPICS,
            "Documents"
        )
    )

topic_texts = []

for row in label_data.itertuples():

    text = ax.text(
        row.Dimension_1,
        row.Dimension_2,
        row.Topic_ID,
        fontsize=7,
        fontweight="normal",
        ha="center",
        va="center",
        color="black",
        zorder=5
    )

    topic_texts.append(text)

# ----------------------------------------------
# Equal scaling of both dimensions
# ----------------------------------------------

coordinate_limit = np.max(
    np.abs(mds_coordinates)
)

axis_limit = max(
    0.1,
    np.ceil(
        coordinate_limit * 1.20 / 0.1
    ) * 0.1
)

ax.set_xlim(
    -axis_limit,
    axis_limit
)

ax.set_ylim(
    -axis_limit,
    axis_limit
)

ax.set_aspect(
    "equal",
    adjustable="box"
)

ax.set_xlabel(
    "Dimension 1",
    fontsize=14,
    fontweight="bold",
    labelpad=5
)

ax.set_ylabel(
    "Dimension 2",
    fontsize=14,
    fontweight="bold",
    labelpad=5
)

# ----------------------------------------------
# Final styling
# ----------------------------------------------

style_axis(ax)

# MDS coordinates have no intrinsic units.

ax.set_xticks([])
ax.set_yticks([])

# ----------------------------------------------
# Optional automatic label adjustment
# ----------------------------------------------

try:

    from adjustText import adjust_text

    fig.canvas.draw()

    adjust_text(
        topic_texts,
        x=df_topic_coordinates["Dimension_1"],
        y=df_topic_coordinates["Dimension_2"],
        ax=ax,
        expand=(1.1, 1.2),
        force_text=(0.2, 0.3),
        force_static=(0.05, 0.1),
        iter_lim=300,
        arrowprops={
            "arrowstyle": "-",
            "color": "#949495",
            "lw": 0.4
        }
    )

except ImportError:

    print(
        "adjustText is not installed. "
        "Original label positions are retained."
    )

plt.show()
plt.close(fig)

# ==================================================
# 12. Hierarchical ordering for heatmap
# ==================================================

# Identical topic order to Fig. 6(c).

leaf_indices = leaves_list(
    Z_topic
)

heatmap_topic_ids = (
    topic_ids[leaf_indices]
)

heatmap_matrix = similarity_matrix[
    np.ix_(
        leaf_indices,
        leaf_indices
    )
]

heatmap_labels = [
    f"T{topic_id}"
    for topic_id in heatmap_topic_ids
]

heatmap_cluster_ids = np.asarray([
    topic_cluster_map[int(topic_id)]
    for topic_id in heatmap_topic_ids
])

heatmap_colors = [
    topic_color_map[int(topic_id)]
    for topic_id in heatmap_topic_ids
]

assert heatmap_matrix.shape == (77, 77)

assert np.allclose(
    np.diag(heatmap_matrix),
    1.0
)

# ==================================================
# 13. Determine cluster boundaries
# ==================================================

cluster_boundaries = np.flatnonzero(
    np.diff(heatmap_cluster_ids) != 0
) + 1

# ==================================================
# 14. Heatmap color configuration
# ==================================================

# Blue -> white -> red

SIMILARITY_CMAP = (
    LinearSegmentedColormap.from_list(
        "TopicSimilarity",
        [
            "#2166AC",
            "#92C5DE",
            "#F7F7F7",
            "#F4A582",
            "#B2182B"
        ],
        N=256
    )
)

# Preserve negative similarities if present.

VMIN = min(
    0.0,
    float(
        np.floor(
            heatmap_matrix.min() * 10
        ) / 10
    )
)

VMAX = 1.0

# ==================================================
# 15. Fig. 6(e) — Cosine similarity heatmap
# ==================================================

fig = plt.figure(
    figsize=FIGSIZE_E,
    dpi=DPI,
    facecolor="white"
)

# Fixed square heatmap area

ax = fig.add_axes([
    0.12,  # Left
    0.13,  # Bottom
    0.66,  # Width
    0.792  # Height
])

# ----------------------------------------------
# Heatmap
# ----------------------------------------------

im = ax.imshow(
    heatmap_matrix,
    cmap=SIMILARITY_CMAP,
    vmin=VMIN,
    vmax=VMAX,
    interpolation="nearest",
    aspect="equal",
    origin="upper"
)

# ----------------------------------------------
# Topic tick labels
# ----------------------------------------------

# Set to 1 to display all 77 labels.
# Set to 5 for a more compact presentation.

HEATMAP_TICK_INTERVAL = 1

tick_positions = np.arange(
    0,
    N_TOPICS,
    HEATMAP_TICK_INTERVAL
)

ax.set_xticks(
    tick_positions
)

ax.set_yticks(
    tick_positions
)

ax.set_xticklabels(
    [
        heatmap_labels[i]
        for i in tick_positions
    ],
    rotation=90
)

ax.set_yticklabels(
    [
        heatmap_labels[i]
        for i in tick_positions
    ]
)

# ----------------------------------------------
# Cluster boundary lines
# ----------------------------------------------

for boundary in cluster_boundaries:

    ax.axhline(
        boundary - 0.5,
        color="black",
        linewidth=0.6,
        alpha=0.8
    )

    ax.axvline(
        boundary - 0.5,
        color="black",
        linewidth=0.6,
        alpha=0.8
    )

# ----------------------------------------------
# Axis labels
# ----------------------------------------------

ax.set_xlabel(
    "Topic",
    fontsize=14,
    fontweight="bold",
    labelpad=4
)

ax.set_ylabel(
    "Topic",
    fontsize=14,
    fontweight="bold",
    labelpad=4
)

style_axis(ax)

ax.tick_params(
    axis="both",
    labelsize=5.5,
    length=0,
    pad=2
)

# Apply identical cluster colors to topic labels.

for tick_label, position in zip(
    ax.get_xticklabels(),
    tick_positions
):

    tick_label.set_color(
        heatmap_colors[position]
    )

for tick_label, position in zip(
    ax.get_yticklabels(),
    tick_positions
):

    tick_label.set_color(
        heatmap_colors[position]
    )

# ==================================================
# 16. Heatmap cluster color strips
# ==================================================

from matplotlib.colors import ListedColormap

strip_cmap = ListedColormap([
    CLUSTER_COLORS[c]
    for c in sorted(CLUSTER_COLORS)
])

strip_values = (
    heatmap_cluster_ids - 1
)

# Top color strip

top_strip = fig.add_axes([
    0.12,
    0.930,
    0.66,
    0.012
])

top_strip.imshow(
    strip_values.reshape(1, -1),
    cmap=strip_cmap,
    vmin=-0.5,
    vmax=SELECTED_N_CLUSTERS - 0.5,
    aspect="auto",
    interpolation="nearest"
)

top_strip.set_axis_off()

# Right color strip

right_strip = fig.add_axes([
    0.787,
    0.13,
    0.010,
    0.792
])

right_strip.imshow(
    strip_values.reshape(-1, 1),
    cmap=strip_cmap,
    vmin=-0.5,
    vmax=SELECTED_N_CLUSTERS - 0.5,
    aspect="auto",
    interpolation="nearest",
    origin="upper"
)

right_strip.set_axis_off()

# ==================================================
# 17. Heatmap colorbar
# ==================================================

cax = fig.add_axes([
    0.835,  # Left
    0.13,   # Bottom
    0.025,  # Width
    0.792   # Height
])

cbar = fig.colorbar(
    im,
    cax=cax
)

cbar.set_label(
    "Cosine similarity",
    fontsize=14,
    fontweight="bold",
    labelpad=8
)

cbar.set_ticks(
    np.linspace(
        VMIN,
        VMAX,
        6
    )
)

cbar.ax.yaxis.set_major_formatter(
    FormatStrFormatter("%.1f")
)

cbar.ax.tick_params(
    labelsize=11,
    length=4,
    width=1
)

cbar.outline.set_linewidth(1.0)

plt.show()
plt.close(fig)

# ==================================================
# 18. Save numerical results only
# ==================================================

# No figure files are saved.

df_heatmap_similarity = pd.DataFrame(
    heatmap_matrix,
    index=heatmap_labels,
    columns=heatmap_labels
)

df_topic_coordinates.to_csv(
    HIERARCHICAL_DIR
    / "Topic_MDS_Coordinates.csv",
    index=False,
    encoding="utf-8-sig"
)

df_mds_diagnostics.to_csv(
    HIERARCHICAL_DIR
    / "Topic_MDS_Diagnostics.csv",
    index=False,
    encoding="utf-8-sig"
)

df_heatmap_similarity.to_csv(
    HIERARCHICAL_DIR
    / "Topic_Ordered_Cosine_Similarity.csv",
    encoding="utf-8-sig"
)

# ==================================================
# 19. Synchronize final cluster colors
# ==================================================

df_topic_clusters["Cluster_color"] = (
    df_topic_clusters["Cluster"]
    .map(CLUSTER_COLORS)
)

df_cluster_summary["Color"] = (
    df_cluster_summary["Cluster"]
    .map(CLUSTER_COLORS)
)

df_topic_clusters.to_csv(
    HIERARCHICAL_DIR
    / "Topic_Cluster_Mapping.csv",
    index=False,
    encoding="utf-8-sig"
)

df_cluster_summary.to_csv(
    HIERARCHICAL_DIR
    / "Superordinate_Cluster_Summary.csv",
    index=False,
    encoding="utf-8-sig"
)

# Update stored metadata

import json

metadata_path = (
    HIERARCHICAL_DIR
    / "Hierarchical_Clustering_Metadata.json"
)

if metadata_path.exists():

    with open(
        metadata_path,
        "r",
        encoding="utf-8"
    ) as f:

        hierarchical_metadata = json.load(f)

    hierarchical_metadata["cluster_colors"] = (
        CLUSTER_COLORS
    )

    hierarchical_metadata["upper_branch_color"] = (
        "#949495"
    )

    hierarchical_metadata["figure_6_dimensions"] = {
        "a": [12, 3],
        "b": [4, 3],
        "c": [8, 3],
        "d": [6, 5],
        "e": [6, 5]
    }

    hierarchical_metadata["figure_dpi"] = DPI

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            hierarchical_metadata,
            f,
            indent=2,
            ensure_ascii=False
        )

# ==================================================
# 20. Final validation
# ==================================================

assert len(df_topic_coordinates) == 77

assert df_topic_coordinates[
    "Documents"
].sum() == 79798

assert np.array_equal(
    df_topic_final["Topic"].to_numpy(),
    final_topics
)

assert set(heatmap_topic_ids) == set(
    final_topic_ids
)

assert np.allclose(
    heatmap_matrix,
    heatmap_matrix.T,
    atol=1e-6
)

# ==================================================
# 21. Final report
# ==================================================

print("\n" + "=" * 75)
print("FIG. 6 GENERATION COMPLETED")
print("=" * 75)

print("Fig. 6(a): 12 × 3 inches")
print("Fig. 6(b):  4 × 3 inches")
print("Fig. 6(c):  8 × 3 inches")
print("Fig. 6(d):  6 × 5 inches")
print("Fig. 6(e):  6 × 5 inches")

print(f"\nResolution: {DPI} dpi")

print(f"Original topics: {N_TOPICS}")

print(
    f"Superordinate clusters: "
    f"{SELECTED_N_CLUSTERS}"
)

print(
    f"MDS normalized stress: "
    f"{normalized_stress:.4f}"
)

print(
    f"Distance Spearman correlation: "
    f"{projection_spearman:.4f}"
)

print("\nConsistent cluster colors applied.")
print("Dendrogram and heatmap ordering synchronized.")
print("Original topic assignments preserved.")
print("Numerical results saved.")
print("No model retraining.")
print("No figure files saved.")
print("All validation checks passed.")

print("\nReady for Cell 23: Temporal topic evolution.")

# %%
# ==================================================
# Cell 21-B-1. Improved Fig. 6(d) and Fig. 6(e)
# ==================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.colors import (
    LinearSegmentedColormap,
    ListedColormap
)

from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter
from matplotlib_inline.backend_inline import set_matplotlib_formats

from scipy.cluster.hierarchy import leaves_list

_run_notebook_magic('matplotlib', 'inline')
_run_notebook_magic('config', "InlineBackend.print_figure_kwargs = {'bbox_inches': None}")

set_matplotlib_formats("png", bbox_inches=None)


# ==================================================
# 1. Global figure settings
# ==================================================

DPI = 200

FIGSIZE_D = (6, 5)
FIGSIZE_E = (6, 5)

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 11,
    "font.weight": "normal",
    "axes.labelsize": 14,
    "axes.labelweight": "bold",
    "axes.linewidth": 1.0,
    "axes.edgecolor": "black",
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "figure.dpi": DPI,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "axes.unicode_minus": False,
    "savefig.bbox": None,
    "figure.autolayout": False,
    "figure.constrained_layout.use": False
})


# ==================================================
# 2. Visualization parameters
# ==================================================

# Fig. 6(d)

MAX_BUBBLE_AREA = 1200

BUBBLE_ALPHA = 0.40

BUBBLE_EDGE_WIDTH = 0.8

TOPIC_LABEL_SIZE = 6.5

LABEL_ALL_TOPICS = True

N_LABEL_TOPICS = 25

SHOW_CLUSTER_LEGEND = True

SHOW_REFERENCE_LINES = True


# Fig. 6(e)

HEATMAP_LABEL_SIZE = 3.8

HEATMAP_TICK_INTERVAL = 1

BOUNDARY_COLOR = "#777777"

BOUNDARY_WIDTH = 0.6

COLORBAR_LABEL_SIZE = 12

COLORBAR_TICK_SIZE = 10

STRIP_THICKNESS = 0.012


# ==================================================
# 3. Standard cluster colors
# ==================================================

STANDARD_COLORS = [
    "#1F77B4",  # Blue
    "#FFD700",  # Yellow
    "#FF7F0E",  # Orange
    "#2CA02C",  # Green
    "#7F7F7F",  # Gray
    "#D62728",  # Red
    "#9467BD",  # Purple
    "#17BECF",  # Cyan
    "#8C564B",  # Brown
    "#E377C2",  # Pink
    "#BCBD22",  # Olive
    "#393B79"   # Dark blue
]

CLUSTER_COLORS = {
    cluster_id: STANDARD_COLORS[cluster_id - 1]
    for cluster_id in range(
        1, SELECTED_N_CLUSTERS + 1
    )
}

topic_color_map = {
    topic_id: CLUSTER_COLORS[cluster_id]
    for topic_id, cluster_id in topic_cluster_map.items()
}


# ==================================================
# 4. Common axis styling
# ==================================================

def style_axis(ax):

    for spine in ax.spines.values():

        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(1.0)
        spine.set_zorder(2)

    ax.tick_params(
        axis="both",
        which="major",
        direction="out",
        length=4,
        width=1.0,
        labelsize=11,
        pad=4,
        top=False,
        right=False
    )

    for label in (
        ax.get_xticklabels()
        + ax.get_yticklabels()
    ):

        label.set_fontweight("normal")

    ax.grid(False)
    ax.minorticks_off()


# ==================================================
# 5. Prepare existing MDS coordinates
# ==================================================

bubble_data = df_topic_coordinates.copy()

bubble_data["Cluster_color"] = (
    bubble_data["Topic"]
    .map(topic_color_map)
)

bubble_data["Bubble_area"] = (
    bubble_data["Documents"]
    / bubble_data["Documents"].max()
    * MAX_BUBBLE_AREA
)

bubble_data = (
    bubble_data
    .sort_values(
        "Documents",
        ascending=False
    )
    .reset_index(drop=True)
)

assert len(bubble_data) == 77

assert bubble_data["Documents"].sum() == 79798

assert bubble_data["Cluster_color"].notna().all()


# ==================================================
# 6. Fig. 6(d) — Inter-topic distance map
# ==================================================

fig = plt.figure(
    figsize=FIGSIZE_D,
    dpi=DPI,
    facecolor="white"
)

# Physically square plotting area:
# 6 × 0.70 = 4.2 inches
# 5 × 0.84 = 4.2 inches

ax = fig.add_axes([
    0.17,  # Left
    0.09,  # Bottom
    0.70,  # Width
    0.84   # Height
])


# ----------------------------------------------
# Reference lines
# ----------------------------------------------

if SHOW_REFERENCE_LINES:

    ax.axhline(
        0,
        color="#D0D0D0",
        linewidth=0.7,
        linestyle="--",
        zorder=1
    )

    ax.axvline(
        0,
        color="#D0D0D0",
        linewidth=0.7,
        linestyle="--",
        zorder=1
    )


# ----------------------------------------------
# Draw topic bubbles
# ----------------------------------------------

for row in bubble_data.itertuples():

    ax.scatter(
        row.Dimension_1,
        row.Dimension_2,
        s=row.Bubble_area,
        facecolor=row.Cluster_color,
        edgecolor=row.Cluster_color,
        linewidth=BUBBLE_EDGE_WIDTH,
        alpha=BUBBLE_ALPHA,
        zorder=3
    )


# ----------------------------------------------
# Coordinate limits
# ----------------------------------------------

coordinate_limit = np.max(
    np.abs(
        bubble_data[
            [
                "Dimension_1",
                "Dimension_2"
            ]
        ].to_numpy()
    )
)

axis_limit = max(
    0.1,
    coordinate_limit * 1.20
)

ax.set_xlim(
    -axis_limit,
    axis_limit
)

ax.set_ylim(
    -axis_limit,
    axis_limit
)

ax.set_aspect(
    "equal",
    adjustable="box"
)


# ----------------------------------------------
# Axis labels
# ----------------------------------------------

ax.set_xlabel(
    "Dimension 1",
    fontsize=14,
    fontweight="bold",
    labelpad=4
)

ax.set_ylabel(
    "Dimension 2",
    fontsize=14,
    fontweight="bold",
    labelpad=4
)

style_axis(ax)

ax.set_xticks([])
ax.set_yticks([])


# ==================================================
# 7. Topic labels with overlap prevention
# ==================================================

if LABEL_ALL_TOPICS:

    label_data = bubble_data.copy()

else:

    label_data = (
        bubble_data
        .nlargest(
            N_LABEL_TOPICS,
            "Documents"
        )
    )

topic_texts = []

for row in label_data.itertuples():

    text = ax.text(
        row.Dimension_1,
        row.Dimension_2,
        row.Topic_ID,
        fontsize=TOPIC_LABEL_SIZE,
        fontweight="normal",
        color="black",
        ha="center",
        va="center",
        zorder=5
    )

    topic_texts.append(text)


# ----------------------------------------------
# Automatically adjust overlapping labels
# ----------------------------------------------

try:

    from adjustText import adjust_text

    np.random.seed(42)

    fig.canvas.draw()

    adjust_text(
        topic_texts,

        x=bubble_data["Dimension_1"].to_numpy(),
        y=bubble_data["Dimension_2"].to_numpy(),

        target_x=label_data["Dimension_1"].to_numpy(),
        target_y=label_data["Dimension_2"].to_numpy(),

        ax=ax,

        avoid_self=True,
        prevent_crossings=True,

        expand=(1.20, 1.30),

        force_text=(0.35, 0.45),
        force_static=(0.08, 0.12),
        force_pull=(0.02, 0.02),
        force_explode=(0.10, 0.20),

        pull_threshold=5,

        max_move=(8, 8),

        ensure_inside_axes=True,
        expand_axes=False,

        min_arrow_len=5,

        iter_lim=1500,

        arrowprops={
            "arrowstyle": "-",
            "color": "#777777",
            "lw": 0.45,
            "alpha": 0.8
        }
    )

    LABEL_ADJUSTMENT = "adjustText applied"

except ImportError:

    LABEL_ADJUSTMENT = "adjustText unavailable"

    print(
        "Warning: adjustText is not installed."
    )

    print(
        "Install using: %pip install -U adjustText"
    )


# ==================================================
# 8. Cluster legend
# ==================================================

if SHOW_CLUSTER_LEGEND:

    cluster_handles = [

        Patch(
            facecolor=CLUSTER_COLORS[cluster_id],
            edgecolor=CLUSTER_COLORS[cluster_id],
            linewidth=0.6,
            alpha=0.65,
            label=f"C{cluster_id}"
        )

        for cluster_id in sorted(CLUSTER_COLORS)
    ]

    fig.legend(
        handles=cluster_handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.995),
        ncol=min(
            SELECTED_N_CLUSTERS,
            6
        ),
        frameon=False,
        fontsize=9,
        handlelength=1.1,
        handleheight=0.8,
        handletextpad=0.4,
        columnspacing=1.1,
        borderaxespad=0.1
    )


# ----------------------------------------------
# Display Fig. 6(d)
# ----------------------------------------------

plt.show()
plt.close(fig)


# ==================================================
# 9. Prepare existing hierarchical similarity
# ==================================================

topic_ids = np.asarray(
    final_topic_ids,
    dtype=int
)

N_TOPICS = len(topic_ids)

leaf_indices = leaves_list(
    Z_topic
)

heatmap_topic_ids = (
    topic_ids[leaf_indices]
)

heatmap_matrix = np.asarray(
    final_topic_similarity,
    dtype=float
)[
    np.ix_(
        leaf_indices,
        leaf_indices
    )
]

heatmap_labels = [
    f"T{topic_id}"
    for topic_id in heatmap_topic_ids
]

heatmap_cluster_ids = np.asarray([
    topic_cluster_map[int(topic_id)]
    for topic_id in heatmap_topic_ids
])

assert heatmap_matrix.shape == (77, 77)

assert np.allclose(
    heatmap_matrix,
    heatmap_matrix.T,
    atol=1e-6
)

assert np.allclose(
    np.diag(heatmap_matrix),
    1.0,
    atol=1e-6
)


# ==================================================
# 10. Cluster boundaries
# ==================================================

cluster_boundaries = (
    np.flatnonzero(
        np.diff(
            heatmap_cluster_ids
        ) != 0
    ) + 1
)


# ==================================================
# 11. Heatmap colormap
# ==================================================

SIMILARITY_CMAP = (
    LinearSegmentedColormap.from_list(
        "TopicSimilarity",
        [
            "#2166AC",
            "#92C5DE",
            "#F7F7F7",
            "#F4A582",
            "#B2182B"
        ],
        N=256
    )
)

VMIN = min(
    0.0,
    float(
        np.floor(
            heatmap_matrix.min() * 10
        ) / 10
    )
)

VMAX = 1.0


# ==================================================
# 12. Fig. 6(e) — Cosine similarity heatmap
# ==================================================

fig = plt.figure(
    figsize=FIGSIZE_E,
    dpi=DPI,
    facecolor="white"
)

# Match physical plotting area to Fig. 6(d).

HEATMAP_LEFT = 0.10
HEATMAP_BOTTOM = 0.09
HEATMAP_WIDTH = 0.70
HEATMAP_HEIGHT = 0.84

ax = fig.add_axes([
    HEATMAP_LEFT,
    HEATMAP_BOTTOM,
    HEATMAP_WIDTH,
    HEATMAP_HEIGHT
])


# ----------------------------------------------
# Draw heatmap
# ----------------------------------------------

im = ax.imshow(
    heatmap_matrix,
    cmap=SIMILARITY_CMAP,
    vmin=VMIN,
    vmax=VMAX,
    interpolation="nearest",
    aspect="equal",
    origin="upper"
)


# ----------------------------------------------
# Topic tick positions
# ----------------------------------------------

tick_positions = np.arange(
    0,
    N_TOPICS,
    HEATMAP_TICK_INTERVAL
)

ax.set_xticks(
    tick_positions
)

ax.set_yticks(
    tick_positions
)

ax.set_xticklabels(
    [
        heatmap_labels[i]
        for i in tick_positions
    ],
    rotation=90,
    ha="center",
    va="top"
)

ax.set_yticklabels(
    [
        heatmap_labels[i]
        for i in tick_positions
    ],
    rotation=0
)


# ----------------------------------------------
# Cluster boundaries
# ----------------------------------------------

for boundary in cluster_boundaries:

    ax.axhline(
        boundary - 0.5,
        color=BOUNDARY_COLOR,
        linewidth=BOUNDARY_WIDTH,
        alpha=0.9,
        zorder=3
    )

    ax.axvline(
        boundary - 0.5,
        color=BOUNDARY_COLOR,
        linewidth=BOUNDARY_WIDTH,
        alpha=0.9,
        zorder=3
    )


# ----------------------------------------------
# Axis labels
# ----------------------------------------------

ax.set_xlabel(
    "Topic",
    fontsize=14,
    fontweight="bold",
    labelpad=3
)

ax.set_ylabel(
    "Topic",
    fontsize=14,
    fontweight="bold",
    labelpad=3
)

style_axis(ax)

ax.tick_params(
    axis="both",
    labelsize=HEATMAP_LABEL_SIZE,
    length=0,
    pad=1.5
)


# ----------------------------------------------
# Black topic labels for better readability
# ----------------------------------------------

for tick_label in (
    ax.get_xticklabels()
    + ax.get_yticklabels()
):

    tick_label.set_color("black")
    tick_label.set_fontweight("normal")


# ==================================================
# 13. Cluster annotation strips
# ==================================================

strip_cmap = ListedColormap([
    CLUSTER_COLORS[c]
    for c in sorted(CLUSTER_COLORS)
])

strip_values = (
    heatmap_cluster_ids - 1
)

STRIP_GAP = 0.005


# ----------------------------------------------
# Top color strip
# ----------------------------------------------

top_strip = fig.add_axes([
    HEATMAP_LEFT,

    HEATMAP_BOTTOM
    + HEATMAP_HEIGHT
    + STRIP_GAP,

    HEATMAP_WIDTH,

    STRIP_THICKNESS
])

top_strip.imshow(
    strip_values.reshape(1, -1),
    cmap=strip_cmap,
    vmin=-0.5,
    vmax=SELECTED_N_CLUSTERS - 0.5,
    aspect="auto",
    interpolation="nearest"
)

top_strip.set_axis_off()


# ----------------------------------------------
# Right color strip
# ----------------------------------------------

right_strip = fig.add_axes([
    HEATMAP_LEFT
    + HEATMAP_WIDTH
    + STRIP_GAP,

    HEATMAP_BOTTOM,

    STRIP_THICKNESS * 5 / 6,

    HEATMAP_HEIGHT
])

right_strip.imshow(
    strip_values.reshape(-1, 1),
    cmap=strip_cmap,
    vmin=-0.5,
    vmax=SELECTED_N_CLUSTERS - 0.5,
    aspect="auto",
    interpolation="nearest",
    origin="upper"
)

right_strip.set_axis_off()


# ==================================================
# 14. Compact colorbar
# ==================================================

cax = fig.add_axes([
    0.845,          # Left
    HEATMAP_BOTTOM,
    0.018,          # Narrower colorbar
    HEATMAP_HEIGHT
])

cbar = fig.colorbar(
    im,
    cax=cax
)

cbar.set_label(
    "Cosine similarity",
    fontsize=COLORBAR_LABEL_SIZE,
    fontweight="bold",
    labelpad=5
)

COLORBAR_TICKS = np.arange(
    0,
    1.01,
    0.2
)

if VMIN < 0:

    COLORBAR_TICKS = np.unique(
        np.concatenate([
            [VMIN],
            COLORBAR_TICKS
        ])
    )

cbar.set_ticks(
    COLORBAR_TICKS
)

cbar.ax.yaxis.set_major_formatter(
    FormatStrFormatter("%.1f")
)

cbar.ax.tick_params(
    labelsize=COLORBAR_TICK_SIZE,
    length=3,
    width=0.8,
    pad=3
)

cbar.outline.set_linewidth(0.8)


# ==================================================
# 15. Check figure label clipping
# ==================================================

fig.canvas.draw()

renderer = fig.canvas.get_renderer()

figure_bbox = fig.bbox

check_artists = [
    ax.xaxis.label,
    ax.yaxis.label,
    cbar.ax.yaxis.label
]

check_artists.extend(
    ax.get_xticklabels()
)

check_artists.extend(
    ax.get_yticklabels()
)

check_artists.extend(
    cbar.ax.get_yticklabels()
)

clipped_labels = []

for artist in check_artists:

    if not artist.get_visible():
        continue

    bbox = artist.get_window_extent(
        renderer
    )

    if (
        bbox.x0 < figure_bbox.x0
        or bbox.y0 < figure_bbox.y0
        or bbox.x1 > figure_bbox.x1
        or bbox.y1 > figure_bbox.y1
    ):

        clipped_labels.append(
            artist.get_text()
        )

if clipped_labels:

    print(
        "Warning: Potentially clipped labels:",
        clipped_labels
    )


# ----------------------------------------------
# Display Fig. 6(e)
# ----------------------------------------------

plt.show()
plt.close(fig)


# ==================================================
# 16. Final report
# ==================================================

print("=" * 65)
print("IMPROVED FIG. 6(d) AND FIG. 6(e)")
print("=" * 65)

print("Fig. 6(d): 6 × 5 inches")
print("Fig. 6(e): 6 × 5 inches")

print(f"Resolution: {DPI} dpi")

print("Canvas: 1200 × 1000 pixels")

print("Plot area: 4.2 × 4.2 inches")

print(f"\nTopic label adjustment: {LABEL_ADJUSTMENT}")

print(f"MDS topic label size: {TOPIC_LABEL_SIZE} pt")

print(f"Heatmap label size: {HEATMAP_LABEL_SIZE} pt")

print(f"Maximum bubble area: {MAX_BUBBLE_AREA}")

print("\nOriginal MDS coordinates preserved.")
print("Original cosine similarities preserved.")
print("Original hierarchical ordering preserved.")
print("Consistent cluster colors maintained.")

print("\nNo model retraining.")
print("No numerical results overwritten.")
print("No figure files saved.")

# %% [markdown]
# ## 14. Temporal trends and Fig. 7
# 
# Annual topic prevalence uses all eligible documents as the primary denominator. OLS slopes are percentage points per year, with BH-FDR correction separately within each period.

# %%
# ==================================================
# Cell 22-A. Temporal topic evolution
# and Hot/Cold topic analysis
# ==================================================

import numpy as np
import pandas as pd

from pathlib import Path
from scipy.stats import linregress, spearmanr, t
from statsmodels.stats.multitest import multipletests
from IPython.display import display


# ==================================================
# 1. Analysis configuration
# ==================================================

START_YEAR = 2010
END_YEAR = 2025

RECENT_START_YEAR = 2016

ALPHA = 0.05

YEARS = np.arange(
    START_YEAR,
    END_YEAR + 1
)

TREND_PERIODS = {
    "Long-term": (2010, 2025),
    "Recent": (2016, 2025)
}

TEMPORAL_DIR = (
    FINAL_MODEL_DIR
    / "Temporal_Analysis"
)

TEMPORAL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

topic_ids = np.asarray(
    final_topic_ids,
    dtype=int
)

N_TOPICS = len(topic_ids)

HOT_COLOR = "#D62728"
COLD_COLOR = "#1F77B4"
NS_COLOR = "#B1B1B1"

TREND_COLORS = {
    "Hot": HOT_COLOR,
    "Cold": COLD_COLOR,
    "Non-significant": NS_COLOR
}


# ==================================================
# 2. Prepare final topic dataset
# ==================================================

df_temporal_source = (
    df_topic_final.copy()
)

df_temporal_source["Year"] = (
    pd.to_numeric(
        df_temporal_source["Year"],
        errors="raise"
    ).astype(int)
)

df_temporal_source["Topic"] = (
    pd.to_numeric(
        df_temporal_source["Topic"],
        errors="raise"
    ).astype(int)
)

df_temporal_source = (
    df_temporal_source.loc[
        df_temporal_source["Year"].between(
            START_YEAR,
            END_YEAR
        )
    ].copy()
)

df_temporal_assigned = (
    df_temporal_source.loc[
        df_temporal_source["Topic"] >= 0
    ].copy()
)

assert N_TOPICS == 77

assert len(df_temporal_source) == 113737

assert len(df_temporal_assigned) == 79798

assert (
    df_temporal_source["Topic"].eq(-1).sum()
    == 33939
)

assert df_temporal_source[
    "Document_ID"
].is_unique


# ==================================================
# 3. Annual publication counts
# ==================================================

annual_total = (
    df_temporal_source
    .groupby("Year")
    .size()
    .reindex(YEARS, fill_value=0)
)

annual_assigned = (
    df_temporal_assigned
    .groupby("Year")
    .size()
    .reindex(YEARS, fill_value=0)
)

annual_outliers = (
    annual_total - annual_assigned
)

assert (annual_total > 0).all()

assert (annual_assigned > 0).all()

df_annual_topic_coverage = pd.DataFrame({
    "Year": YEARS,
    "Total_documents": annual_total.to_numpy(),
    "Assigned_documents": annual_assigned.to_numpy(),
    "Outlier_documents": annual_outliers.to_numpy()
})

df_annual_topic_coverage["Assigned_ratio_percent"] = (
    df_annual_topic_coverage["Assigned_documents"]
    / df_annual_topic_coverage["Total_documents"]
    * 100
)

df_annual_topic_coverage["Outlier_ratio_percent"] = (
    df_annual_topic_coverage["Outlier_documents"]
    / df_annual_topic_coverage["Total_documents"]
    * 100
)

print("=" * 75)
print("ANNUAL TOPIC COVERAGE")
print("=" * 75)

display(
    df_annual_topic_coverage.round(3)
)


# ==================================================
# 4. Annual topic frequency matrix
# ==================================================

# Include every topic-year combination.
# Topic-year combinations without publications
# are explicitly represented as zero.

df_topic_year_counts = (
    pd.crosstab(
        df_temporal_assigned["Year"],
        df_temporal_assigned["Topic"]
    )
    .reindex(
        index=YEARS,
        columns=topic_ids,
        fill_value=0
    )
    .astype(int)
)

df_topic_year_counts.index.name = "Year"

df_topic_year_counts.columns.name = "Topic"

assert df_topic_year_counts.shape == (16, 77)

assert (
    df_topic_year_counts.to_numpy().sum()
    == 79798
)

assert np.array_equal(
    df_topic_year_counts.sum(axis=1).to_numpy(),
    annual_assigned.to_numpy()
)


# ==================================================
# 5. Annual topic proportions
# ==================================================

# Primary denominator:
# All topic-eligible documents, including outliers.

df_topic_year_proportions = (
    df_topic_year_counts
    .div(
        annual_total,
        axis=0
    )
    * 100
)

# Sensitivity analysis:
# Assigned documents only.

df_topic_year_proportions_assigned = (
    df_topic_year_counts
    .div(
        annual_assigned,
        axis=0
    )
    * 100
)

assert np.allclose(
    df_topic_year_proportions.sum(axis=1),
    annual_assigned / annual_total * 100
)

assert np.allclose(
    df_topic_year_proportions_assigned.sum(axis=1),
    100
)


# ==================================================
# 6. Construct long-format temporal dataset
# ==================================================

df_topic_temporal = (
    df_topic_year_counts
    .stack()
    .rename("Documents")
    .reset_index()
)

df_primary_proportions = (
    df_topic_year_proportions
    .stack()
    .rename("Topic_proportion_percent")
    .reset_index()
)

df_assigned_proportions = (
    df_topic_year_proportions_assigned
    .stack()
    .rename("Assigned_proportion_percent")
    .reset_index()
)

df_topic_temporal = (
    df_topic_temporal
    .merge(
        df_primary_proportions,
        on=["Year", "Topic"],
        validate="one_to_one"
    )
    .merge(
        df_assigned_proportions,
        on=["Year", "Topic"],
        validate="one_to_one"
    )
    .merge(
        df_annual_topic_coverage,
        on="Year",
        validate="many_to_one"
    )
)

df_topic_temporal["Topic_ID"] = (
    df_topic_temporal["Topic"]
    .map(lambda x: f"T{x}")
)

df_topic_temporal["Topic_label"] = (
    df_topic_temporal["Topic"]
    .map(topic_label_map)
)

df_topic_temporal["Topic_short_label"] = (
    df_topic_temporal["Topic"]
    .map(topic_short_label_map)
)

df_topic_temporal["Cluster"] = (
    df_topic_temporal["Topic"]
    .map(topic_cluster_map)
)

df_topic_temporal["Cluster_ID"] = (
    df_topic_temporal["Topic"]
    .map(topic_cluster_id_map)
)

df_topic_temporal["Cluster_color"] = (
    df_topic_temporal["Topic"]
    .map(topic_color_map)
)

assert len(df_topic_temporal) == 77 * 16

assert df_topic_temporal[
    "Topic_label"
].notna().all()


# ==================================================
# 7. Three-year rolling topic proportions
# ==================================================

df_topic_temporal = (
    df_topic_temporal
    .sort_values(["Topic", "Year"])
    .reset_index(drop=True)
)

# Trailing rolling mean:
# Current year and previous two years.

df_topic_temporal["Rolling_3yr_proportion"] = (
    df_topic_temporal
    .groupby("Topic")["Topic_proportion_percent"]
    .transform(
        lambda x: x.rolling(
            window=3,
            min_periods=3
        ).mean()
    )
)

df_topic_temporal["Rolling_3yr_assigned_proportion"] = (
    df_topic_temporal
    .groupby("Topic")["Assigned_proportion_percent"]
    .transform(
        lambda x: x.rolling(
            window=3,
            min_periods=3
        ).mean()
    )
)


# ==================================================
# 8. Linear trend analysis function
# ==================================================

def calculate_topic_trends(
    temporal_data,
    start_year,
    end_year,
    proportion_column,
    period_name,
    denominator_name
):

    records = []

    for topic_id in topic_ids:

        subset = (
            temporal_data.loc[
                (
                    temporal_data["Topic"]
                    == topic_id
                )
                &
                temporal_data["Year"].between(
                    start_year,
                    end_year
                )
            ]
            .sort_values("Year")
        )

        x = subset["Year"].to_numpy(
            dtype=float
        )

        y = subset[
            proportion_column
        ].to_numpy(
            dtype=float
        )

        # Center the time variable.
        # This does not change the estimated slope.

        x_centered = x - start_year

        n = len(x)

        assert n == (
            end_year - start_year + 1
        )

        # Handle constant topic proportions.

        if np.allclose(
            y,
            y[0],
            rtol=0,
            atol=1e-12
        ):

            slope = 0.0
            intercept = float(y[0])
            r_squared = 0.0
            p_value = 1.0
            slope_se = 0.0

            ci_lower = 0.0
            ci_upper = 0.0

            spearman_rho = 0.0
            spearman_p = 1.0

        else:

            regression = linregress(
                x_centered,
                y
            )

            slope = float(
                regression.slope
            )

            intercept = float(
                regression.intercept
            )

            r_squared = float(
                regression.rvalue ** 2
            )

            p_value = float(
                regression.pvalue
            )

            slope_se = float(
                regression.stderr
            )

            # 95% confidence interval for slope

            critical_t = t.ppf(
                1 - ALPHA / 2,
                df=n - 2
            )

            ci_lower = (
                slope
                - critical_t * slope_se
            )

            ci_upper = (
                slope
                + critical_t * slope_se
            )

            # Non-parametric trend sensitivity

            rho, rho_p = spearmanr(
                x,
                y
            )

            spearman_rho = float(rho)

            spearman_p = float(rho_p)

        records.append({

            "Topic": int(topic_id),

            "Topic_ID": f"T{topic_id}",

            "Topic_label":
                topic_label_map[int(topic_id)],

            "Topic_short_label":
                topic_short_label_map[int(topic_id)],

            "Cluster":
                topic_cluster_map[int(topic_id)],

            "Cluster_ID":
                topic_cluster_id_map[int(topic_id)],

            "Cluster_color":
                topic_color_map[int(topic_id)],

            "Period": period_name,

            "Denominator": denominator_name,

            "Start_year": start_year,

            "End_year": end_year,

            "Number_of_years": n,

            "Documents": int(
                subset["Documents"].sum()
            ),

            "Mean_proportion_percent":
                float(y.mean()),

            "Initial_proportion_percent":
                float(y[0]),

            "Final_proportion_percent":
                float(y[-1]),

            "Observed_change_pp":
                float(y[-1] - y[0]),

            "Slope_pp_per_year": slope,

            "Intercept": intercept,

            "Slope_SE": slope_se,

            "Slope_CI_lower": ci_lower,

            "Slope_CI_upper": ci_upper,

            "R_squared": r_squared,

            "P_value": p_value,

            "Spearman_rho": spearman_rho,

            "Spearman_P_value": spearman_p

        })

    results = pd.DataFrame(records)

    # Benjamini-Hochberg FDR correction.
    # Applied across 77 topics within each period
    # and denominator definition.

    results["Q_value"] = multipletests(
        results["P_value"],
        alpha=ALPHA,
        method="fdr_bh"
    )[1]

    results["Spearman_Q_value"] = multipletests(
        results["Spearman_P_value"],
        alpha=ALPHA,
        method="fdr_bh"
    )[1]

    # Hot / Cold classification

    results["Trend"] = np.select(
        [
            (
                results["Slope_pp_per_year"] > 0
            )
            &
            (
                results["Q_value"] < ALPHA
            ),

            (
                results["Slope_pp_per_year"] < 0
            )
            &
            (
                results["Q_value"] < ALPHA
            )
        ],
        [
            "Hot",
            "Cold"
        ],
        default="Non-significant"
    )

    results["Trend_color"] = (
        results["Trend"]
        .map(TREND_COLORS)
    )

    # Agreement between linear and rank-based trends

    results["Spearman_direction_agreement"] = (
        np.sign(
            results["Slope_pp_per_year"]
        )
        ==
        np.sign(
            results["Spearman_rho"]
        )
    )

    results["Spearman_significant"] = (
        results["Spearman_Q_value"]
        < ALPHA
    )

    results = (
        results
        .sort_values(
            "Slope_pp_per_year",
            ascending=False
        )
        .reset_index(drop=True)
    )

    results["Slope_rank"] = (
        np.arange(
            1,
            len(results) + 1
        )
    )

    return results


# ==================================================
# 9. Primary Hot/Cold analysis
# ==================================================

primary_results = []

for period_name, period in TREND_PERIODS.items():

    start_year, end_year = period

    result = calculate_topic_trends(

        temporal_data=df_topic_temporal,

        start_year=start_year,

        end_year=end_year,

        proportion_column=(
            "Topic_proportion_percent"
        ),

        period_name=period_name,

        denominator_name="All eligible documents"
    )

    primary_results.append(result)

df_topic_trends = pd.concat(
    primary_results,
    ignore_index=True
)

df_trends_long = (
    df_topic_trends.loc[
        df_topic_trends["Period"] == "Long-term"
    ]
    .copy()
    .reset_index(drop=True)
)

df_trends_recent = (
    df_topic_trends.loc[
        df_topic_trends["Period"] == "Recent"
    ]
    .copy()
    .reset_index(drop=True)
)


# ==================================================
# 10. Sensitivity analysis
# ==================================================

# Repeat the trend analysis using assigned
# documents only as the denominator.

sensitivity_results = []

for period_name, period in TREND_PERIODS.items():

    start_year, end_year = period

    result = calculate_topic_trends(

        temporal_data=df_topic_temporal,

        start_year=start_year,

        end_year=end_year,

        proportion_column=(
            "Assigned_proportion_percent"
        ),

        period_name=period_name,

        denominator_name="Assigned documents only"
    )

    sensitivity_results.append(result)

df_topic_trends_sensitivity = pd.concat(
    sensitivity_results,
    ignore_index=True
)


# ==================================================
# 11. Compare denominator sensitivity
# ==================================================

df_trend_robustness = (
    df_topic_trends[
        [
            "Topic",
            "Topic_ID",
            "Topic_label",
            "Period",
            "Slope_pp_per_year",
            "Q_value",
            "Trend"
        ]
    ]
    .merge(
        df_topic_trends_sensitivity[
            [
                "Topic",
                "Period",
                "Slope_pp_per_year",
                "Q_value",
                "Trend"
            ]
        ],
        on=["Topic", "Period"],
        suffixes=(
            "_all",
            "_assigned"
        ),
        validate="one_to_one"
    )
)

df_trend_robustness["Direction_agreement"] = (
    np.sign(
        df_trend_robustness[
            "Slope_pp_per_year_all"
        ]
    )
    ==
    np.sign(
        df_trend_robustness[
            "Slope_pp_per_year_assigned"
        ]
    )
)

df_trend_robustness["Classification_agreement"] = (
    df_trend_robustness["Trend_all"]
    ==
    df_trend_robustness["Trend_assigned"]
)

df_trend_robustness["Robust_significant_trend"] = (
    df_trend_robustness[
        "Classification_agreement"
    ]
    &
    df_trend_robustness[
        "Trend_all"
    ].isin(["Hot", "Cold"])
)


# ==================================================
# 12. Hot/Cold topic summary
# ==================================================

df_trend_summary = (
    pd.crosstab(
        df_topic_trends["Period"],
        df_topic_trends["Trend"]
    )
    .reindex(
        index=[
            "Long-term",
            "Recent"
        ],
        columns=[
            "Hot",
            "Cold",
            "Non-significant"
        ],
        fill_value=0
    )
    .reset_index()
)

df_trend_summary["Total_topics"] = (
    df_trend_summary[
        [
            "Hot",
            "Cold",
            "Non-significant"
        ]
    ].sum(axis=1)
)

print("\n" + "=" * 75)
print("HOT AND COLD TOPIC SUMMARY")
print("=" * 75)

display(df_trend_summary)


# ==================================================
# 13. Compare long-term and recent trends
# ==================================================

df_trend_transition = (
    df_trends_long[
        [
            "Topic",
            "Topic_ID",
            "Topic_label",
            "Slope_pp_per_year",
            "Q_value",
            "Trend"
        ]
    ]
    .merge(
        df_trends_recent[
            [
                "Topic",
                "Slope_pp_per_year",
                "Q_value",
                "Trend"
            ]
        ],
        on="Topic",
        suffixes=(
            "_long",
            "_recent"
        ),
        validate="one_to_one"
    )
)

df_trend_transition["Trend_transition"] = (
    df_trend_transition["Trend_long"]
    + " → "
    + df_trend_transition["Trend_recent"]
)

df_trend_transition["Slope_difference"] = (
    df_trend_transition[
        "Slope_pp_per_year_recent"
    ]
    -
    df_trend_transition[
        "Slope_pp_per_year_long"
    ]
)

df_trend_transition_matrix = (
    pd.crosstab(
        df_trend_transition["Trend_long"],
        df_trend_transition["Trend_recent"]
    )
    .reindex(
        index=[
            "Hot",
            "Non-significant",
            "Cold"
        ],
        columns=[
            "Hot",
            "Non-significant",
            "Cold"
        ],
        fill_value=0
    )
)

print("\n" + "=" * 75)
print("LONG-TERM VS. RECENT TREND TRANSITIONS")
print("=" * 75)

display(df_trend_transition_matrix)


# ==================================================
# 14. Display representative Hot/Cold topics
# ==================================================

DISPLAY_COLUMNS = [
    "Topic_ID",
    "Topic_label",
    "Documents",
    "Slope_pp_per_year",
    "Slope_CI_lower",
    "Slope_CI_upper",
    "R_squared",
    "Q_value",
    "Spearman_rho",
    "Trend"
]

N_DISPLAY = 10

for period_name, period_data in [
    ("2010–2025", df_trends_long),
    ("2016–2025", df_trends_recent)
]:

    print("\n" + "=" * 75)
    print(f"TOP HOT TOPICS: {period_name}")
    print("=" * 75)

    display(
        period_data.loc[
            period_data["Trend"] == "Hot"
        ]
        .nlargest(
            N_DISPLAY,
            "Slope_pp_per_year"
        )[DISPLAY_COLUMNS]
        .round(5)
        .reset_index(drop=True)
    )

    print("\n" + "=" * 75)
    print(f"TOP COLD TOPICS: {period_name}")
    print("=" * 75)

    display(
        period_data.loc[
            period_data["Trend"] == "Cold"
        ]
        .nsmallest(
            N_DISPLAY,
            "Slope_pp_per_year"
        )[DISPLAY_COLUMNS]
        .round(5)
        .reset_index(drop=True)
    )


# ==================================================
# 15. Robustness summary
# ==================================================

df_robustness_summary = (
    df_trend_robustness
    .groupby("Period")
    .agg(
        Number_of_topics=(
            "Topic",
            "count"
        ),
        Direction_agreement_percent=(
            "Direction_agreement",
            lambda x: x.mean() * 100
        ),
        Classification_agreement_percent=(
            "Classification_agreement",
            lambda x: x.mean() * 100
        ),
        Robust_significant_topics=(
            "Robust_significant_trend",
            "sum"
        )
    )
    .reset_index()
)

print("\n" + "=" * 75)
print("DENOMINATOR SENSITIVITY")
print("=" * 75)

display(
    df_robustness_summary.round(3)
)


# ==================================================
# 16. Select representative topics for Fig. 8(a)
# ==================================================

# Select up to three Hot and three Cold topics
# based on recent-period slope magnitude.
# Selection is restricted to significant topics.

representative_hot = (
    df_trends_recent.loc[
        df_trends_recent["Trend"] == "Hot"
    ]
    .nlargest(
        3,
        "Slope_pp_per_year"
    )
)

representative_cold = (
    df_trends_recent.loc[
        df_trends_recent["Trend"] == "Cold"
    ]
    .nsmallest(
        3,
        "Slope_pp_per_year"
    )
)

df_representative_trends = pd.concat(
    [
        representative_hot,
        representative_cold
    ],
    ignore_index=True
)

representative_trend_topic_ids = (
    df_representative_trends["Topic"]
    .tolist()
)

print("\n" + "=" * 75)
print("REPRESENTATIVE TOPICS FOR FIG. 8(a)")
print("=" * 75)

display(
    df_representative_trends[
        DISPLAY_COLUMNS
    ].round(5)
)


# ==================================================
# 17. Save numerical results
# ==================================================

output_tables = {

    "Annual_Topic_Coverage.csv":
        df_annual_topic_coverage,

    "Annual_Topic_Frequency_Matrix.csv":
        df_topic_year_counts.reset_index(),

    "Annual_Topic_Proportion_Matrix.csv":
        df_topic_year_proportions.reset_index(),

    "Annual_Assigned_Topic_Proportion_Matrix.csv":
        df_topic_year_proportions_assigned.reset_index(),

    "Topic_Temporal_Dataset.csv":
        df_topic_temporal,

    "Topic_Trend_Analysis_All_Periods.csv":
        df_topic_trends,

    "Topic_Trend_Analysis_2010_2025.csv":
        df_trends_long,

    "Topic_Trend_Analysis_2016_2025.csv":
        df_trends_recent,

    "Topic_Trend_Denominator_Sensitivity.csv":
        df_topic_trends_sensitivity,

    "Topic_Trend_Robustness.csv":
        df_trend_robustness,

    "Hot_Cold_Topic_Summary.csv":
        df_trend_summary,

    "Topic_Trend_Transitions.csv":
        df_trend_transition,

    "Topic_Trend_Transition_Matrix.csv":
        df_trend_transition_matrix.reset_index(),

    "Topic_Trend_Robustness_Summary.csv":
        df_robustness_summary,

    "Representative_Hot_Cold_Topics.csv":
        df_representative_trends
}

for filename, dataframe in output_tables.items():

    dataframe.to_csv(
        TEMPORAL_DIR / filename,
        index=False,
        encoding="utf-8-sig"
    )


# ==================================================
# 18. Save analysis metadata
# ==================================================

import json

temporal_metadata = {

    "number_of_topics": N_TOPICS,

    "total_eligible_documents": int(
        len(df_temporal_source)
    ),

    "assigned_documents": int(
        len(df_temporal_assigned)
    ),

    "outlier_documents": int(
        len(df_temporal_source)
        - len(df_temporal_assigned)
    ),

    "periods": TREND_PERIODS,

    "primary_denominator":
        "All topic-eligible documents",

    "sensitivity_denominator":
        "Assigned documents only",

    "trend_method":
        "Ordinary least-squares linear regression",

    "slope_unit":
        "Percentage points per year",

    "multiple_testing_correction":
        "Benjamini-Hochberg FDR",

    "correction_scope":
        "77 topics within each period and denominator",

    "alpha": ALPHA,

    "confidence_interval": 0.95,

    "nonparametric_sensitivity":
        "Spearman rank correlation",

    "rolling_window_years": 3,

    "rolling_window_type":
        "Trailing arithmetic mean",

    "trend_colors": TREND_COLORS,

    "cluster_colors": {
        str(k): v
        for k, v in CLUSTER_COLORS.items()
    },

    "representative_topic_ids": [
        int(topic_id)
        for topic_id
        in representative_trend_topic_ids
    ]
}

with open(
    TEMPORAL_DIR
    / "Temporal_Analysis_Metadata.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        temporal_metadata,
        f,
        indent=2,
        ensure_ascii=False
    )


# ==================================================
# 19. Final validation
# ==================================================

assert len(df_trends_long) == 77

assert len(df_trends_recent) == 77

assert len(df_topic_trends) == 154

assert len(df_topic_trends_sensitivity) == 154

assert len(df_trend_transition) == 77

assert df_trend_transition_matrix.to_numpy().sum() == 77

assert df_topic_trends["Q_value"].between(
    0,
    1
).all()

assert np.isfinite(
    df_topic_trends["Slope_pp_per_year"]
).all()

assert np.array_equal(
    df_topic_final["Topic"].to_numpy(),
    final_topics
)


# ==================================================
# 20. Final report
# ==================================================

print("\n" + "=" * 75)
print("TEMPORAL TOPIC ANALYSIS COMPLETED")
print("=" * 75)

print(f"Topics: {N_TOPICS}")

print(
    f"Total eligible documents: "
    f"{len(df_temporal_source):,}"
)

print(
    f"Assigned documents: "
    f"{len(df_temporal_assigned):,}"
)

print("Long-term period: 2010–2025")

print("Recent period: 2016–2025")

print("Slope unit: percentage points/year")

print("Statistical correction: BH-FDR")

print("Significance threshold: q < 0.05")

print("Slope confidence interval: 95%")

print("\nDenominator sensitivity completed.")

print("Spearman trend sensitivity completed.")

print("Original topic assignments preserved.")

print("Numerical results saved.")

print("No model retraining.")

print("No figure files saved.")

print(f"\nOutput directory:\n{TEMPORAL_DIR}")

print("\nAll validation checks passed.")

print(
    "\nReady for Cell 22-B: "
    "Fig. 7 — Temporal topic evolution."
)

# %%
# ==================================================
# Cell 22-B. Fig. 7 — Temporal evolution
# and Hot/Cold research topics
# Compact publication-ready visualization
# ==================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import textwrap

from matplotlib.ticker import (
    MaxNLocator,
    FormatStrFormatter
)

from matplotlib_inline.backend_inline import (
    set_matplotlib_formats
)

from IPython.display import display

_run_notebook_magic('matplotlib', 'inline')
_run_notebook_magic('config', "InlineBackend.print_figure_kwargs = {'bbox_inches': None}")

set_matplotlib_formats("png", bbox_inches=None)


# ==================================================
# 1. Global figure settings
# ==================================================

DPI = 200

FIGSIZE_A = (10, 2.5)
FIGSIZE_B = (10, 2.5)
FIGSIZE_C = (5, 5)
FIGSIZE_D = (5, 5)

HOT_COLOR = "#D62728"
COLD_COLOR = "#1F77B4"
NS_COLOR = "#949495"

OUTLIER_COLOR = "#E5E5E5"

N_HOT = 10
N_COLD = 10

SHOW_OUTLIERS = True
SHOW_CONFIDENCE_INTERVALS = True

# Number of Y-axis ticks in Fig. 7(b)

N_REGRESSION_YTICKS = 5

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 11,
    "font.weight": "normal",
    "axes.labelsize": 14,
    "axes.labelweight": "bold",
    "axes.linewidth": 1.0,
    "axes.edgecolor": "black",
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "figure.dpi": DPI,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "axes.unicode_minus": False,
    "savefig.bbox": None,
    "figure.autolayout": False,
    "figure.constrained_layout.use": False
})


# ==================================================
# 2. Common axis styling
# ==================================================

def style_axis(ax, full_box=True):

    for side, spine in ax.spines.items():

        spine.set_visible(
            full_box or side == "bottom"
        )

        spine.set_color("black")
        spine.set_linewidth(1.0)
        spine.set_zorder(2)

    ax.tick_params(
        axis="both",
        which="major",
        direction="out",
        length=4,
        width=1.0,
        labelsize=11,
        pad=3,
        top=False,
        right=False
    )

    for label in (
        ax.get_xticklabels()
        + ax.get_yticklabels()
    ):

        label.set_fontweight("normal")

    ax.grid(False)
    ax.minorticks_off()

    if not full_box:

        ax.tick_params(
            axis="y",
            left=False,
            right=False,
            labelleft=False,
            labelright=False
        )


# ==================================================
# 3. Figure clipping validation
# ==================================================

def check_figure_clipping(fig, panel_name):

    fig.canvas.draw()

    renderer = fig.canvas.get_renderer()
    figure_bbox = fig.bbox

    clipped = []

    for ax in fig.axes:

        artists = [
            ax.xaxis.label,
            ax.yaxis.label,
            ax.title
        ]

        artists.extend(ax.get_xticklabels())
        artists.extend(ax.get_yticklabels())
        artists.extend(ax.texts)

        legend = ax.get_legend()

        if legend is not None:

            artists.append(legend)

        for artist in artists:

            if not artist.get_visible():

                continue

            if hasattr(artist, "get_text"):

                if not artist.get_text():

                    continue

            bbox = artist.get_window_extent(
                renderer
            )

            if (
                bbox.x0 < figure_bbox.x0 - 1
                or bbox.y0 < figure_bbox.y0 - 1
                or bbox.x1 > figure_bbox.x1 + 1
                or bbox.y1 > figure_bbox.y1 + 1
            ):

                if hasattr(artist, "get_text"):

                    clipped.append(
                        artist.get_text()
                    )

                else:

                    clipped.append(
                        type(artist).__name__
                    )

    if clipped:

        print(
            f"[{panel_name}] "
            f"Potential clipping: {clipped}"
        )

    else:

        print(
            f"[{panel_name}] "
            "Canvas clipping check passed."
        )


# ==================================================
# 4. Exact Y-axis tick function
# ==================================================

def nice_step(value):

    if value <= 0:

        return 1.0

    exponent = np.floor(
        np.log10(value)
    )

    scale = 10.0 ** exponent

    fraction = value / scale

    candidates = np.array([
        1.0,
        1.25,
        1.5,
        2.0,
        2.5,
        3.0,
        4.0,
        5.0,
        6.0,
        7.5,
        8.0,
        10.0
    ])

    valid = candidates[
        candidates >= fraction - 1e-12
    ]

    return float(
        valid[0] * scale
    )


def tick_decimals(step):

    for decimals in range(8):

        if np.isclose(
            step,
            round(step, decimals),
            rtol=0,
            atol=1e-10
        ):

            return decimals

    return 8


def exact_yaxis(
    ax,
    observed,
    fitted,
    n_ticks=5,
    padding=0.12
):

    values = np.concatenate([
        np.asarray(observed, dtype=float),
        np.asarray(fitted, dtype=float)
    ])

    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:

        raise ValueError(
            "No finite values for Y-axis."
        )

    data_min = float(values.min())
    data_max = float(values.max())

    target_min = min(0.0, data_min)

    data_range = max(
        data_max - target_min,
        0.01
    )

    target_max = (
        data_max
        + data_range * padding
    )

    # Select a regular interval with exactly
    # n_ticks major tick positions.

    raw_step = (
        target_max - target_min
    ) / (n_ticks - 1)

    step = nice_step(raw_step)

    for _ in range(100):

        ymin = (
            np.floor(
                target_min / step
            ) * step
        )

        ymax = (
            ymin
            + step * (n_ticks - 1)
        )

        if ymax >= target_max - 1e-12:

            break

        step = nice_step(
            step * 1.01
        )

    else:

        raise RuntimeError(
            "Unable to determine exact Y-axis."
        )

    ticks = (
        ymin
        + np.arange(n_ticks) * step
    )

    decimals = tick_decimals(step)

    ticks = np.round(
        ticks,
        decimals
    )

    ax.set_yticks(ticks)

    # Exact alignment of ticks and boundaries.

    ax.set_ylim(
        ticks[0],
        ticks[-1]
    )

    ax.yaxis.set_major_formatter(
        FormatStrFormatter(
            f"%.{decimals}f"
        )
    )

    ax.margins(y=0)

    return ticks


# ==================================================
# 5. Prepare annual cluster proportions
# ==================================================

plot_years = np.arange(2010, 2026)

cluster_ids = sorted(
    CLUSTER_COLORS.keys()
)

df_cluster_temporal = (
    df_topic_temporal
    .groupby(
        ["Year", "Cluster"],
        as_index=False
    )["Documents"]
    .sum()
)

df_cluster_year_counts = (
    df_cluster_temporal
    .pivot(
        index="Year",
        columns="Cluster",
        values="Documents"
    )
    .reindex(
        index=plot_years,
        columns=cluster_ids
    )
    .fillna(0)
)

annual_denominator = (
    df_annual_topic_coverage
    .set_index("Year")["Total_documents"]
    .reindex(plot_years)
)

df_cluster_year_proportions = (
    df_cluster_year_counts
    .div(
        annual_denominator,
        axis=0
    )
    * 100
)

outlier_proportions = (
    df_annual_topic_coverage
    .set_index("Year")["Outlier_ratio_percent"]
    .reindex(plot_years)
)

assert np.allclose(
    df_cluster_year_proportions.sum(axis=1)
    + outlier_proportions,
    100
)


# ==================================================
# 6. Fig. 7(a) — Stacked area chart
# ==================================================

stack_values = [
    df_cluster_year_proportions[c].to_numpy()
    for c in cluster_ids
]

stack_colors = [
    CLUSTER_COLORS[c]
    for c in cluster_ids
]

stack_labels = [
    f"C{c}"
    for c in cluster_ids
]

if SHOW_OUTLIERS:

    stack_values.append(
        outlier_proportions.to_numpy()
    )

    stack_colors.append(
        OUTLIER_COLOR
    )

    stack_labels.append(
        "Unassigned"
    )


fig = plt.figure(
    figsize=FIGSIZE_A,
    dpi=DPI,
    facecolor="white"
)

ax = fig.add_axes([
    0.090,  # Left
    0.225,  # Bottom
    0.875,  # Width
    0.635   # Height
])

ax.stackplot(
    plot_years,
    *stack_values,
    colors=stack_colors,
    labels=stack_labels,
    alpha=0.85,
    edgecolor="white",
    linewidth=0.4,
    zorder=1
)

# ----------------------------------------------
# X-axis
# ----------------------------------------------

ax.set_xticks(plot_years)

ax.set_xlim(2010, 2025)

ax.set_xlabel(
    "Year",
    fontsize=14,
    fontweight="bold",
    labelpad=4
)

# ----------------------------------------------
# Y-axis
# ----------------------------------------------

ax.set_yticks(
    np.arange(0, 101, 20)
)

ax.set_ylim(0, 100)

ax.set_ylabel(
    "Topic proportion (%)",
    fontsize=14,
    fontweight="bold",
    labelpad=4
)

style_axis(
    ax,
    full_box=True
)

ax.tick_params(
    axis="both",
    labelsize=10
)

# ----------------------------------------------
# Compact legend
# ----------------------------------------------

ax.legend(
    loc="lower center",
    bbox_to_anchor=(0.5, 1.025),
    ncol=len(stack_labels),
    frameon=False,
    fontsize=9,
    handlelength=1.1,
    handletextpad=0.4,
    columnspacing=1.0,
    borderaxespad=0
)

check_figure_clipping(
    fig,
    "Fig. 7(a)"
)

plt.show()
plt.close(fig)


# ==================================================
# 7. Select representative regression topics
# ==================================================

regression_source = df_trends_long.copy()

hot_candidates = regression_source.loc[
    regression_source["Trend"] == "Hot"
]

cold_candidates = regression_source.loc[
    regression_source["Trend"] == "Cold"
]

ns_candidates = regression_source.loc[
    regression_source["Trend"] == "Non-significant"
].copy()

if (
    hot_candidates.empty
    or cold_candidates.empty
    or ns_candidates.empty
):

    raise ValueError(
        "At least one topic in each trend "
        "category is required."
    )

# Strongest significant positive slope

hot_example = (
    hot_candidates
    .nlargest(
        1,
        "Slope_pp_per_year"
    )
    .iloc[0]
)

# Strongest significant negative slope

cold_example = (
    cold_candidates
    .nsmallest(
        1,
        "Slope_pp_per_year"
    )
    .iloc[0]
)

# Smallest relative absolute slope among
# non-significant topics

ns_candidates["Relative_absolute_slope"] = (
    ns_candidates["Slope_pp_per_year"].abs()
    / ns_candidates[
        "Mean_proportion_percent"
    ].clip(lower=1e-12)
)

ns_example = (
    ns_candidates
    .sort_values(
        [
            "Relative_absolute_slope",
            "Documents"
        ],
        ascending=[True, False]
    )
    .iloc[0]
)

df_fig7_regression_examples = pd.DataFrame([
    hot_example,
    ns_example,
    cold_example
]).reset_index(drop=True)

print("\n[Representative regression topics]")

display(
    df_fig7_regression_examples[
        [
            "Topic_ID",
            "Topic_label",
            "Slope_pp_per_year",
            "R_squared",
            "Q_value",
            "Trend"
        ]
    ].round(5)
)


# ==================================================
# 8. Fig. 7(b) — Representative regressions
# ==================================================

fig = plt.figure(
    figsize=FIGSIZE_B,
    dpi=DPI,
    facecolor="white"
)

# ----------------------------------------------
# Compact and balanced layout
# ----------------------------------------------

AX_POSITIONS = [
    [0.090, 0.225, 0.255, 0.570],
    [0.400, 0.225, 0.255, 0.570],
    [0.710, 0.225, 0.255, 0.570]
]

examples = [
    (hot_example, HOT_COLOR, "Hot topic"),
    (ns_example, NS_COLOR, "Non-significant"),
    (cold_example, COLD_COLOR, "Cold topic")
]

regression_tick_records = []

for i, (
    example,
    color,
    category
) in enumerate(examples):

    ax = fig.add_axes(
        AX_POSITIONS[i]
    )

    topic_id = int(
        example["Topic"]
    )

    topic_data = (
        df_topic_temporal.loc[
            df_topic_temporal["Topic"]
            == topic_id
        ]
        .sort_values("Year")
    )

    x = topic_data[
        "Year"
    ].to_numpy(dtype=float)

    y = topic_data[
        "Topic_proportion_percent"
    ].to_numpy(dtype=float)

    slope = float(
        example["Slope_pp_per_year"]
    )

    intercept = float(
        example["Intercept"]
    )

    start_year = int(
        example["Start_year"]
    )

    r_squared = float(
        example["R_squared"]
    )

    q_value = float(
        example["Q_value"]
    )

    fitted_y = (
        intercept
        + slope * (x - start_year)
    )

    # ------------------------------------------
    # Observed annual proportions
    # ------------------------------------------

    ax.plot(
        x,
        y,
        color=color,
        linewidth=1.0,
        marker="o",
        markersize=4.5,
        markerfacecolor="none",
        markeredgecolor=color,
        markeredgewidth=1.0,
        clip_on=False,
        zorder=4
    )

    # ------------------------------------------
    # Linear regression
    # ------------------------------------------

    ax.plot(
        x,
        fitted_y,
        color=color,
        linewidth=1.3,
        linestyle="--",
        zorder=3
    )

    # ------------------------------------------
    # Exact X-axis
    # ------------------------------------------

    ax.set_xticks([
        2010,
        2015,
        2020,
        2025
    ])

    ax.set_xlim(
        2010,
        2025
    )

    ax.margins(x=0)

    ax.set_xlabel(
        "Year",
        fontsize=14,
        fontweight="bold",
        labelpad=4
    )

    # ------------------------------------------
    # Exact Y-axis
    # ------------------------------------------

    y_ticks = exact_yaxis(
        ax=ax,
        observed=y,
        fitted=fitted_y,
        n_ticks=N_REGRESSION_YTICKS,
        padding=0.12
    )

    regression_tick_records.append({
        "Topic_ID": example["Topic_ID"],
        "Category": category,
        "Y_min": float(y_ticks[0]),
        "Y_max": float(y_ticks[-1]),
        "Y_step": float(
            y_ticks[1] - y_ticks[0]
        ),
        "Number_of_ticks": len(y_ticks)
    })

    if i == 0:

        ax.set_ylabel(
            "Topic proportion (%)",
            fontsize=14,
            fontweight="bold",
            labelpad=4
        )

    # ------------------------------------------
    # Statistical annotation
    # ------------------------------------------

    q_text = (
        "q < 0.001"
        if q_value < 0.001
        else f"q = {q_value:.3f}"
    )

    statistics_text = (
        f"Slope = {slope:+.4f}\n"
        f"$R^2$ = {r_squared:.3f}\n"
        f"{q_text}"
    )

    if slope >= 0:

        text_x = 0.04
        text_ha = "left"

    else:

        text_x = 0.96
        text_ha = "right"

    ax.text(
        text_x,
        0.96,
        statistics_text,
        transform=ax.transAxes,
        fontsize=7.5,
        linespacing=1.15,
        ha=text_ha,
        va="top",
        color="black",
        bbox={
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.85,
            "pad": 1.0
        },
        zorder=6
    )

    # ------------------------------------------
    # Category title
    # ------------------------------------------

    ax.text(
        0.5,
        1.20,
        category,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        color=color,
        ha="center",
        va="bottom"
    )

    # ------------------------------------------
    # Research theme
    # ------------------------------------------

    topic_title = (
        f"{example['Topic_ID']}: "
        f"{example['Topic_short_label']}"
    )

    ax.text(
        0.5,
        1.045,
        topic_title,
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="normal",
        color="black",
        ha="center",
        va="bottom"
    )

    style_axis(
        ax,
        full_box=True
    )

    ax.tick_params(
        axis="both",
        labelsize=10,
        pad=3
    )

    # Verify exact Y-axis alignment.

    assert len(
        ax.get_yticks()
    ) == N_REGRESSION_YTICKS

    assert np.allclose(
        ax.get_ylim(),
        [
            ax.get_yticks()[0],
            ax.get_yticks()[-1]
        ]
    )

check_figure_clipping(
    fig,
    "Fig. 7(b)"
)

plt.show()
plt.close(fig)

df_regression_axis_settings = pd.DataFrame(
    regression_tick_records
)

print("\n[Regression Y-axis settings]")

display(
    df_regression_axis_settings
)


# ==================================================
# 9. Select significant Hot and Cold topics
# ==================================================

def select_hot_cold_topics(
    trend_data,
    n_hot=10,
    n_cold=10
):

    hot = (
        trend_data.loc[
            trend_data["Trend"] == "Hot"
        ]
        .nlargest(
            n_hot,
            "Slope_pp_per_year"
        )
    )

    cold = (
        trend_data.loc[
            trend_data["Trend"] == "Cold"
        ]
        .nsmallest(
            n_cold,
            "Slope_pp_per_year"
        )
    )

    selected = (
        pd.concat(
            [hot, cold],
            ignore_index=True
        )
        .sort_values(
            "Slope_pp_per_year",
            ascending=False
        )
        .reset_index(drop=True)
    )

    return selected


df_fig7_long = select_hot_cold_topics(
    df_trends_long,
    N_HOT,
    N_COLD
)

df_fig7_recent = select_hot_cold_topics(
    df_trends_recent,
    N_HOT,
    N_COLD
)

assert not df_fig7_long.empty
assert not df_fig7_recent.empty


# ==================================================
# 10. Shared slope axis limits
# ==================================================

combined_slopes = pd.concat([
    df_fig7_long,
    df_fig7_recent
])

if SHOW_CONFIDENCE_INTERVALS:

    max_absolute_slope = np.max(
        np.abs(
            combined_slopes[
                [
                    "Slope_CI_lower",
                    "Slope_CI_upper"
                ]
            ].to_numpy()
        )
    )

else:

    max_absolute_slope = (
        combined_slopes[
            "Slope_pp_per_year"
        ].abs().max()
    )

# Three intervals on each side of zero.

N_SLOPE_INTERVALS = 3

SLOPE_STEP = nice_step(
    max_absolute_slope
    * 1.10
    / N_SLOPE_INTERVALS
)

SLOPE_LIMIT = (
    SLOPE_STEP
    * N_SLOPE_INTERVALS
)

TICK_DECIMALS = max(
    2,
    tick_decimals(SLOPE_STEP)
)

SLOPE_TICKS = np.round(
    np.arange(
        -N_SLOPE_INTERVALS,
        N_SLOPE_INTERVALS + 1
    ) * SLOPE_STEP,
    TICK_DECIMALS
)

SLOPE_LIMIT = float(
    SLOPE_TICKS[-1]
)


# ==================================================
# 11. Open-frame diverging bar chart settings
# ==================================================

BAR_HEIGHT = 0.70

BAR_ALPHA = 0.85

BAR_EDGE_WIDTH = 0.0

TOPIC_LABEL_SIZE = 7.5

TOPIC_LABEL_MIN_SIZE = 6.0

TOPIC_WRAP_WIDTH = 27

ZERO_LINE_COLOR = "#949495"

ZERO_LINE_WIDTH = 0.8

# Same number of rows in both panels.

N_ROWS = N_HOT + N_COLD


# ==================================================
# 12. Open-frame diverging bar chart function
# ==================================================

def plot_hot_cold_bars(
    selected_data,
    period_label,
    panel_name,
    figsize=(5, 5)
):

    fig = plt.figure(
        figsize=figsize,
        dpi=DPI,
        facecolor="white"
    )

    ax = fig.add_axes([
        0.055,  # Left
        0.105,  # Bottom
        0.890,  # Width
        0.795   # Height
    ])

    data = (
        selected_data
        .copy()
        .sort_values(
            "Slope_pp_per_year",
            ascending=False
        )
        .reset_index(drop=True)
    )

    y_positions = np.arange(
        len(data)
    )

    slopes = data[
        "Slope_pp_per_year"
    ].to_numpy()

    colors = np.where(
        slopes > 0,
        HOT_COLOR,
        COLD_COLOR
    )

    # ------------------------------------------
    # Horizontal bars
    # ------------------------------------------

    ax.barh(
        y_positions,
        slopes,
        height=BAR_HEIGHT,
        color=colors,
        edgecolor="none",
        linewidth=BAR_EDGE_WIDTH,
        alpha=BAR_ALPHA,
        zorder=3
    )

    # ------------------------------------------
    # 95% confidence intervals
    # ------------------------------------------

    if SHOW_CONFIDENCE_INTERVALS:

        lower_error = (
            slopes
            - data[
                "Slope_CI_lower"
            ].to_numpy()
        )

        upper_error = (
            data[
                "Slope_CI_upper"
            ].to_numpy()
            - slopes
        )

        ax.errorbar(
            slopes,
            y_positions,
            xerr=np.vstack([
                np.maximum(lower_error, 0),
                np.maximum(upper_error, 0)
            ]),
            fmt="none",
            ecolor="#444444",
            elinewidth=0.65,
            capsize=1.8,
            capthick=0.65,
            zorder=4
        )

    # ------------------------------------------
    # Central zero reference line
    # ------------------------------------------

    ax.axvline(
        0,
        color=ZERO_LINE_COLOR,
        linewidth=ZERO_LINE_WIDTH,
        zorder=2
    )

    # ------------------------------------------
    # Exact symmetric X-axis
    # ------------------------------------------

    ax.set_xticks(
        SLOPE_TICKS
    )

    ax.set_xlim(
        -SLOPE_LIMIT,
        SLOPE_LIMIT
    )

    ax.xaxis.set_major_formatter(
        FormatStrFormatter(
            f"%.{TICK_DECIMALS}f"
        )
    )

    ax.margins(x=0)

    # ------------------------------------------
    # Y-axis
    # ------------------------------------------

    ax.set_ylim(
        N_ROWS - 0.5,
        -0.5
    )

    ax.set_yticks([])

    ax.set_xlabel(
        "Slope (pp/year)",
        fontsize=14,
        fontweight="bold",
        labelpad=4
    )

    # ------------------------------------------
    # Open-frame styling
    # Only the bottom X-axis is retained.
    # ------------------------------------------

    style_axis(
        ax,
        full_box=False
    )

    ax.spines["top"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_linewidth(1.0)

    ax.tick_params(
        axis="x",
        bottom=True,
        top=False,
        labelbottom=True,
        labelsize=10,
        length=4,
        width=1.0,
        pad=3
    )

    ax.tick_params(
        axis="y",
        left=False,
        right=False,
        labelleft=False,
        labelright=False,
        length=0
    )

    # ------------------------------------------
    # Topic labels
    # ------------------------------------------

    label_offset = (
        SLOPE_LIMIT * 0.025
    )

    label_artists = []

    for i, row in data.iterrows():

        slope = row[
            "Slope_pp_per_year"
        ]

        original_label = (
            f"{row['Topic_ID']}: "
            f"{row['Topic_short_label']}"
        )

        label = textwrap.fill(
            original_label,
            width=TOPIC_WRAP_WIDTH,
            break_long_words=False,
            break_on_hyphens=False
        )

        # Place labels on the opposite side
        # of the corresponding bars.

        if slope > 0:

            label_x = -label_offset
            alignment = "right"

        else:

            label_x = label_offset
            alignment = "left"

        text = ax.text(
            label_x,
            i,
            label,
            fontsize=TOPIC_LABEL_SIZE,
            fontweight="normal",
            color="black",
            ha=alignment,
            va="center",
            linespacing=0.95,
            zorder=6
        )

        label_artists.append(
            text
        )

    # ------------------------------------------
    # Period title
    # ------------------------------------------

    ax.text(
        0.5,
        1.075,
        period_label,
        transform=ax.transAxes,
        fontsize=12,
        fontweight="normal",
        ha="center",
        va="bottom"
    )

    # ------------------------------------------
    # Hot / Cold headings
    # ------------------------------------------

    ax.text(
        0.25,
        1.018,
        "Cold topics",
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        color=COLD_COLOR,
        ha="center",
        va="bottom"
    )

    ax.text(
        0.75,
        1.018,
        "Hot topics",
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        color=HOT_COLOR,
        ha="center",
        va="bottom"
    )

    # ------------------------------------------
    # Automatically fit topic labels
    # ------------------------------------------

    fig.canvas.draw()

    renderer = fig.canvas.get_renderer()

    axes_bbox = ax.get_window_extent(
        renderer
    )

    row_height_px = (
        axes_bbox.height / N_ROWS
    )

    for text in label_artists:

        while (
            text.get_fontsize()
            > TOPIC_LABEL_MIN_SIZE
        ):

            bbox = text.get_window_extent(
                renderer
            )

            width_overflow = (
                bbox.x0 < axes_bbox.x0 + 3
                or bbox.x1 > axes_bbox.x1 - 3
            )

            height_overflow = (
                bbox.height
                > row_height_px * 0.90
            )

            if not (
                width_overflow
                or height_overflow
            ):

                break

            text.set_fontsize(
                max(
                    TOPIC_LABEL_MIN_SIZE,
                    text.get_fontsize() - 0.25
                )
            )

    # ------------------------------------------
    # Check remaining label overlap
    # ------------------------------------------

    fig.canvas.draw()

    renderer = fig.canvas.get_renderer()

    label_bboxes = [
        text.get_window_extent(renderer)
        for text in label_artists
    ]

    overlap_pairs = []

    for i in range(
        len(label_bboxes)
    ):

        for j in range(
            i + 1,
            len(label_bboxes)
        ):

            if label_bboxes[i].overlaps(
                label_bboxes[j]
            ):

                overlap_pairs.append(
                    (i, j)
                )

    if overlap_pairs:

        print(
            f"[{panel_name}] "
            f"Remaining overlapping labels: "
            f"{len(overlap_pairs)}"
        )

    else:

        print(
            f"[{panel_name}] "
            "No topic label overlap detected."
        )

    # ------------------------------------------
    # Verify axis styling
    # ------------------------------------------

    assert not ax.spines["top"].get_visible()
    assert not ax.spines["left"].get_visible()
    assert not ax.spines["right"].get_visible()
    assert ax.spines["bottom"].get_visible()

    assert np.allclose(
        ax.get_xlim(),
        [
            SLOPE_TICKS[0],
            SLOPE_TICKS[-1]
        ]
    )

    check_figure_clipping(
        fig,
        panel_name
    )

    plt.show()
    plt.close(fig)


# ==================================================
# 13. Fig. 7(c) — Long-term Hot/Cold topics
# ==================================================

plot_hot_cold_bars(
    selected_data=df_fig7_long,
    period_label="2010–2025",
    panel_name="Fig. 7(c)",
    figsize=FIGSIZE_C
)


# ==================================================
# 14. Fig. 7(d) — Recent Hot/Cold topics
# ==================================================

plot_hot_cold_bars(
    selected_data=df_fig7_recent,
    period_label="2016–2025",
    panel_name="Fig. 7(d)",
    figsize=FIGSIZE_D
)


# ==================================================
# 15. Save numerical source data only
# ==================================================

df_cluster_year_proportions.to_csv(
    TEMPORAL_DIR
    / "Fig_7a_Annual_Cluster_Proportions.csv",
    encoding="utf-8-sig"
)

df_fig7_regression_examples.to_csv(
    TEMPORAL_DIR
    / "Fig_7b_Representative_Regressions.csv",
    index=False,
    encoding="utf-8-sig"
)

df_regression_axis_settings.to_csv(
    TEMPORAL_DIR
    / "Fig_7b_Regression_Axis_Settings.csv",
    index=False,
    encoding="utf-8-sig"
)

df_fig7_long.to_csv(
    TEMPORAL_DIR
    / "Fig_7c_Long_Term_Hot_Cold_Topics.csv",
    index=False,
    encoding="utf-8-sig"
)

df_fig7_recent.to_csv(
    TEMPORAL_DIR
    / "Fig_7d_Recent_Hot_Cold_Topics.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# 16. Final report
# ==================================================

print("\n" + "=" * 70)
print("FIG. 7 GENERATION COMPLETED")
print("=" * 70)

print("Fig. 7(a): 10 × 2.5 inches")
print("Fig. 7(b): 10 × 2.5 inches")
print("Fig. 7(c):  5 × 5 inches")
print("Fig. 7(d):  5 × 5 inches")

print("\nResolution: 200 dpi")

print("\nCanvas dimensions:")
print("Fig. 7(a): 2000 × 500 px")
print("Fig. 7(b): 2000 × 500 px")
print("Fig. 7(c): 1000 × 1000 px")
print("Fig. 7(d): 1000 × 1000 px")

print("\nCombined layout: 10 × 10 inches")

print(
    f"\nRegression Y-axis ticks: "
    f"{N_REGRESSION_YTICKS}"
)

print(
    f"Shared slope limits: "
    f"{-SLOPE_LIMIT:.4f} to "
    f"{SLOPE_LIMIT:.4f}"
)

print(
    f"Shared slope interval: "
    f"{SLOPE_STEP:.4f}"
)

print(
    f"Long-term Hot topics: "
    f"{df_fig7_long['Trend'].eq('Hot').sum()}"
)

print(
    f"Long-term Cold topics: "
    f"{df_fig7_long['Trend'].eq('Cold').sum()}"
)

print(
    f"Recent Hot topics: "
    f"{df_fig7_recent['Trend'].eq('Hot').sum()}"
)

print(
    f"Recent Cold topics: "
    f"{df_fig7_recent['Trend'].eq('Cold').sum()}"
)

print("\nExact axis boundaries applied.")
print("Identical regression Y-tick counts applied.")
print("Open-frame diverging bar charts applied.")
print("Top, left, and right spines removed.")
print("Bottom X-axis and zero line retained.")

print("\nSignificance threshold: BH-FDR q < 0.05")
print("Slope unit: percentage points/year")
print("Confidence intervals: 95%")

print("\nOriginal regression results preserved.")
print("Original topic assignments preserved.")
print("Numerical source data saved.")
print("No model retraining.")
print("No figure files saved.")

# %% [markdown]
# ## 15. Citation impact and Fig. 8
# 
# Normalization uses publication year × document type across the full bibliometric corpus. Annual profiles are publication-cohort citation impact; the three-year MNCI is pooled over documents.

# %%
# ==================================================
# Cell 23-A. Normalized citation impact
# and research momentum-impact analysis
# ==================================================

import numpy as np
import pandas as pd
import json

from pathlib import Path
from scipy.stats import spearmanr
from IPython.display import display


# ==================================================
# 1. Analysis configuration
# ==================================================

START_YEAR = 2010
END_YEAR = 2025

RECENT_START_YEAR = 2016

ALPHA = 0.05

MNCI_BASELINE = 1.0

ROLLING_WINDOW = 3

# Minimum valid citation observations per topic-year
# for displaying annual MNCI.

MIN_ANNUAL_CITATION_DOCUMENTS = 10

# Minimum citation coverage for selecting
# representative topics.

MIN_CITATION_COVERAGE = 90.0

# Minimum number of valid citation documents
# within the recent period.

MIN_REPRESENTATIVE_DOCUMENTS = 100

CITATION_DIR = (
    FINAL_MODEL_DIR
    / "Citation_Impact_Analysis"
)

CITATION_DIR.mkdir(
    parents=True,
    exist_ok=True
)

YEARS = np.arange(
    START_YEAR,
    END_YEAR + 1
)

topic_ids = np.asarray(
    final_topic_ids,
    dtype=int
)

N_TOPICS = len(topic_ids)

HOT_COLOR = "#D62728"
COLD_COLOR = "#1F77B4"
NS_COLOR = "#949495"

TREND_COLORS = {
    "Hot": HOT_COLOR,
    "Cold": COLD_COLOR,
    "Non-significant": NS_COLOR
}


# ==================================================
# 2. Prepare bibliometric reference corpus
# ==================================================

# Reference corpus:
# All eligible bibliometric documents,
# including documents excluded from topic modeling.

required_columns = [
    "Document_ID",
    "Year",
    "Document Type",
    "Cited by"
]

missing_columns = [
    column
    for column in required_columns
    if column not in df_biblio.columns
]

if missing_columns:

    raise KeyError(
        f"Missing bibliometric columns: "
        f"{missing_columns}"
    )

df_citation_reference = (
    df_biblio[
        required_columns
    ]
    .copy()
)

df_citation_reference["Year"] = (
    pd.to_numeric(
        df_citation_reference["Year"],
        errors="raise"
    )
    .astype(int)
)

df_citation_reference["Document Type"] = (
    df_citation_reference["Document Type"]
    .astype(str)
    .str.strip()
    .str.title()
)

df_citation_reference["Citations"] = (
    pd.to_numeric(
        df_citation_reference["Cited by"],
        errors="coerce"
    )
)

# Negative or infinite citation counts are invalid.
# Missing citations are not replaced with zero.

invalid_citations = (
    ~np.isfinite(
        df_citation_reference["Citations"]
    )
    |
    df_citation_reference["Citations"].lt(0)
)

df_citation_reference.loc[
    invalid_citations,
    "Citations"
] = np.nan

df_citation_reference = (
    df_citation_reference.loc[
        df_citation_reference["Year"].between(
            START_YEAR,
            END_YEAR
        )
    ]
    .copy()
)

assert df_citation_reference[
    "Document_ID"
].is_unique

assert len(df_citation_reference) == 117449

assert set(
    df_citation_reference["Document Type"]
).issubset({
    "Article",
    "Review"
})

df_citation_reference["Valid_citation"] = (
    df_citation_reference["Citations"]
    .notna()
)

print("=" * 75)
print("CITATION REFERENCE CORPUS")
print("=" * 75)

print(
    f"Total reference documents: "
    f"{len(df_citation_reference):,}"
)

print(
    f"Valid citation records: "
    f"{df_citation_reference['Valid_citation'].sum():,}"
)

print(
    f"Missing or invalid citations: "
    f"{(~df_citation_reference['Valid_citation']).sum():,}"
)

print(
    f"Citation coverage: "
    f"{df_citation_reference['Valid_citation'].mean() * 100:.3f}%"
)


# ==================================================
# 3. Citation reference groups
# ==================================================

# Normalize by publication year and document type.

REFERENCE_GROUP_COLUMNS = [
    "Year",
    "Document Type"
]

df_citation_baseline = (
    df_citation_reference
    .groupby(
        REFERENCE_GROUP_COLUMNS,
        as_index=False
    )
    .agg(
        Reference_documents=(
            "Document_ID",
            "count"
        ),
        Valid_citation_documents=(
            "Citations",
            "count"
        ),
        Mean_citations=(
            "Citations",
            "mean"
        ),
        Median_citations=(
            "Citations",
            "median"
        ),
        SD_citations=(
            "Citations",
            "std"
        ),
        Maximum_citations=(
            "Citations",
            "max"
        )
    )
)

df_citation_baseline["Citation_coverage_percent"] = (
    df_citation_baseline[
        "Valid_citation_documents"
    ]
    /
    df_citation_baseline[
        "Reference_documents"
    ]
    * 100
)

df_citation_baseline["Valid_reference_group"] = (
    df_citation_baseline[
        "Mean_citations"
    ].gt(0)
    &
    df_citation_baseline[
        "Valid_citation_documents"
    ].gt(0)
)

print("\n[Citation normalization reference groups]")

display(
    df_citation_baseline.round(4)
)


# ==================================================
# 4. Calculate document-level NCI
# ==================================================

df_citation_reference = (
    df_citation_reference.merge(
        df_citation_baseline[
            REFERENCE_GROUP_COLUMNS
            + [
                "Mean_citations",
                "Valid_reference_group"
            ]
        ],
        on=REFERENCE_GROUP_COLUMNS,
        how="left",
        validate="many_to_one"
    )
)

df_citation_reference["NCI"] = np.nan

valid_nci_mask = (
    df_citation_reference[
        "Valid_citation"
    ]
    &
    df_citation_reference[
        "Valid_reference_group"
    ]
)

df_citation_reference.loc[
    valid_nci_mask,
    "NCI"
] = (

    df_citation_reference.loc[
        valid_nci_mask,
        "Citations"
    ]

    /

    df_citation_reference.loc[
        valid_nci_mask,
        "Mean_citations"
    ]
)

df_citation_reference["Valid_NCI"] = (
    df_citation_reference["NCI"]
    .notna()
)

# A citation count of zero is valid.
# Its normalized citation impact is zero.

assert (
    df_citation_reference["NCI"]
    .dropna()
    .ge(0)
    .all()
)


# ==================================================
# 5. Validate normalization
# ==================================================

# Mean NCI within each valid reference group
# should equal exactly 1, subject to floating-point
# precision.

df_normalization_validation = (
    df_citation_reference
    .groupby(
        REFERENCE_GROUP_COLUMNS,
        as_index=False
    )
    .agg(
        Valid_NCI_documents=(
            "NCI",
            "count"
        ),
        Mean_NCI=(
            "NCI",
            "mean"
        )
    )
)

valid_groups = (
    df_normalization_validation[
        "Valid_NCI_documents"
    ].gt(0)
)

assert np.allclose(

    df_normalization_validation.loc[
        valid_groups,
        "Mean_NCI"
    ],

    1.0,

    atol=1e-10
)

print("\n[NCI normalization validation]")

display(
    df_normalization_validation.round(8)
)

print(
    "\nOverall reference corpus MNCI:",
    round(
        df_citation_reference["NCI"].mean(),
        8
    )
)


# ==================================================
# 6. Calculate top 10% citation weights
# ==================================================

# Supplementary citation impact indicator.
#
# Fractional treatment of citation ties ensures
# that the total top-decile weight equals 10%
# within each reference group.
#
# This metric will not be plotted in Fig. 8.

df_citation_reference[
    "Top10_weight"
] = np.nan

top10_reference_records = []

for group_key, group_data in (
    df_citation_reference
    .groupby(REFERENCE_GROUP_COLUMNS)
):

    valid_group = (
        group_data.loc[
            group_data["Citations"].notna()
        ]
        .copy()
    )

    n_valid = len(valid_group)

    if n_valid == 0:

        continue

    citation_values = (
        valid_group["Citations"]
        .to_numpy(dtype=float)
    )

    # If all citations are zero, the group
    # provides no meaningful high-impact ranking.

    if citation_values.max() == 0:

        continue

    sorted_citations = np.sort(
        citation_values
    )[::-1]

    target_weight = (
        0.10 * n_valid
    )

    threshold_index = max(
        0,
        int(np.ceil(target_weight)) - 1
    )

    threshold = float(
        sorted_citations[
            threshold_index
        ]
    )

    above_threshold = (
        citation_values > threshold
    )

    tied_threshold = (
        citation_values == threshold
    )

    n_above = int(
        above_threshold.sum()
    )

    n_tied = int(
        tied_threshold.sum()
    )

    tie_weight = np.clip(
        (
            target_weight
            - n_above
        )
        / n_tied,
        0,
        1
    )

    weights = np.zeros(
        n_valid,
        dtype=float
    )

    weights[above_threshold] = 1.0

    weights[tied_threshold] = tie_weight

    df_citation_reference.loc[
        valid_group.index,
        "Top10_weight"
    ] = weights

    assert np.isclose(
        weights.sum(),
        target_weight,
        atol=1e-8
    )

    top10_reference_records.append({

        "Year": int(group_key[0]),

        "Document Type": group_key[1],

        "Valid_documents": n_valid,

        "Citation_threshold": threshold,

        "Documents_above_threshold": n_above,

        "Documents_tied_at_threshold": n_tied,

        "Fractional_tie_weight": float(
            tie_weight
        ),

        "Top10_weight_sum": float(
            weights.sum()
        ),

        "Reference_top10_percent": float(
            weights.mean() * 100
        )
    })

df_top10_reference = pd.DataFrame(
    top10_reference_records
)

print("\n[Top 10% citation reference thresholds]")

display(
    df_top10_reference.round(4)
)


# ==================================================
# 7. Merge citation metrics with topic assignments
# ==================================================

# Use the final BERTopic dataset.
# Preserve all original topic assignments.

df_topic_citation = (
    df_topic_final.copy()
)

df_topic_citation["Year"] = (
    pd.to_numeric(
        df_topic_citation["Year"],
        errors="raise"
    )
    .astype(int)
)

df_topic_citation["Topic"] = (
    pd.to_numeric(
        df_topic_citation["Topic"],
        errors="raise"
    )
    .astype(int)
)

citation_merge_columns = [
    "Citations",
    "Mean_citations",
    "Valid_citation",
    "Valid_NCI",
    "NCI",
    "Top10_weight"
]

# Avoid duplicated columns if the cell is rerun.

df_topic_citation = (
    df_topic_citation.drop(
        columns=citation_merge_columns,
        errors="ignore"
    )
)

df_topic_citation = (
    df_topic_citation.merge(

        df_citation_reference[
            ["Document_ID"]
            + citation_merge_columns
        ],

        on="Document_ID",

        how="left",

        validate="one_to_one",

        indicator="_Citation_merge"
    )
)

assert (
    df_topic_citation["_Citation_merge"]
    .eq("both")
    .all()
)

df_topic_citation = (
    df_topic_citation.drop(
        columns="_Citation_merge"
    )
)

assert len(df_topic_citation) == 113737

assert np.array_equal(
    df_topic_citation["Topic"].to_numpy(),
    final_topics
)

df_topic_citation_assigned = (
    df_topic_citation.loc[
        df_topic_citation["Topic"] >= 0
    ]
    .copy()
)

assert len(
    df_topic_citation_assigned
) == 79798

assert (
    df_topic_citation_assigned[
        "Topic"
    ].nunique()
    == 77
)


# ==================================================
# 8. Topic-level citation summary function
# ==================================================

def summarize_topic_citation_impact(
    citation_data,
    start_year,
    end_year,
    period_name
):

    subset = (
        citation_data.loc[
            citation_data["Year"].between(
                start_year,
                end_year
            )
        ]
        .copy()
    )

    summary = (
        subset
        .groupby("Topic")
        .agg(

            Documents=(
                "Document_ID",
                "count"
            ),

            Valid_citation_documents=(
                "Citations",
                "count"
            ),

            Valid_NCI_documents=(
                "NCI",
                "count"
            ),

            Total_citations=(
                "Citations",
                lambda x: x.sum(
                    min_count=1
                )
            ),

            Mean_citations=(
                "Citations",
                "mean"
            ),

            Median_citations=(
                "Citations",
                "median"
            ),

            MNCI=(
                "NCI",
                "mean"
            ),

            Median_NCI=(
                "NCI",
                "median"
            ),

            SD_NCI=(
                "NCI",
                "std"
            ),

            Top10_valid_documents=(
                "Top10_weight",
                "count"
            ),

            Top10_weight_sum=(
                "Top10_weight",
                lambda x: x.sum(
                    min_count=1
                )
            )

        )
        .reindex(topic_ids)
        .reset_index()
    )

    count_columns = [
        "Documents",
        "Valid_citation_documents",
        "Valid_NCI_documents",
        "Top10_valid_documents"
    ]

    for column in count_columns:

        summary[column] = (
            summary[column]
            .fillna(0)
            .astype(int)
        )

    summary["Citation_coverage_percent"] = (
        summary[
            "Valid_citation_documents"
        ]
        /
        summary["Documents"].replace(
            0,
            np.nan
        )
        * 100
    )

    summary["NCI_coverage_percent"] = (
        summary[
            "Valid_NCI_documents"
        ]
        /
        summary["Documents"].replace(
            0,
            np.nan
        )
        * 100
    )

    summary["Top10_citation_percent"] = (
        summary[
            "Top10_weight_sum"
        ]
        /
        summary[
            "Top10_valid_documents"
        ].replace(
            0,
            np.nan
        )
        * 100
    )

    summary["Topic_ID"] = (
        summary["Topic"]
        .map(
            lambda x: f"T{x}"
        )
    )

    summary["Topic_label"] = (
        summary["Topic"]
        .map(topic_label_map)
    )

    summary["Topic_short_label"] = (
        summary["Topic"]
        .map(topic_short_label_map)
    )

    summary["Cluster"] = (
        summary["Topic"]
        .map(topic_cluster_map)
    )

    summary["Cluster_ID"] = (
        summary["Topic"]
        .map(topic_cluster_id_map)
    )

    summary["Cluster_color"] = (
        summary["Topic"]
        .map(topic_color_map)
    )

    summary["Period"] = period_name

    summary["Start_year"] = start_year

    summary["End_year"] = end_year

    summary["Impact_category"] = np.select(

        [
            summary["MNCI"].gt(1.0),
            summary["MNCI"].lt(1.0),
            summary["MNCI"].eq(1.0)
        ],

        [
            "Above-average",
            "Below-average",
            "Average"
        ],

        default="Unavailable"
    )

    summary = (
        summary
        .sort_values(
            "MNCI",
            ascending=False,
            na_position="last"
        )
        .reset_index(drop=True)
    )

    summary["MNCI_rank"] = (
        summary["MNCI"]
        .rank(
            ascending=False,
            method="min"
        )
        .astype("Int64")
    )

    return summary


# ==================================================
# 9. Calculate long-term and recent citation impact
# ==================================================

df_topic_impact_long = (
    summarize_topic_citation_impact(

        citation_data=df_topic_citation_assigned,

        start_year=2010,

        end_year=2025,

        period_name="Long-term"
    )
)

df_topic_impact_recent = (
    summarize_topic_citation_impact(

        citation_data=df_topic_citation_assigned,

        start_year=2016,

        end_year=2025,

        period_name="Recent"
    )
)

df_topic_impact = pd.concat(
    [
        df_topic_impact_long,
        df_topic_impact_recent
    ],
    ignore_index=True
)

assert len(df_topic_impact_long) == 77

assert len(df_topic_impact_recent) == 77

assert (
    df_topic_impact_long["Documents"].sum()
    == 79798
)

IMPACT_DISPLAY_COLUMNS = [
    "Topic_ID",
    "Topic_label",
    "Documents",
    "Total_citations",
    "Mean_citations",
    "MNCI",
    "Median_NCI",
    "Top10_citation_percent",
    "NCI_coverage_percent"
]

print("\n" + "=" * 75)
print("TOP 10 CITATION IMPACT TOPICS: 2010–2025")
print("=" * 75)

display(
    df_topic_impact_long[
        IMPACT_DISPLAY_COLUMNS
    ]
    .head(10)
    .round(4)
)

print("\n" + "=" * 75)
print("TOP 10 CITATION IMPACT TOPICS: 2016–2025")
print("=" * 75)

display(
    df_topic_impact_recent[
        IMPACT_DISPLAY_COLUMNS
    ]
    .head(10)
    .round(4)
)


# ==================================================
# 10. Citation impact indicator summary
# ==================================================

impact_summary_records = []

for period_name, period_data in [

    ("Long-term", df_topic_impact_long),

    ("Recent", df_topic_impact_recent)

]:

    valid_impact = (
        period_data.loc[
            period_data["MNCI"].notna()
        ]
    )

    weighted_mnci = (

        np.sum(
            valid_impact["MNCI"]
            *
            valid_impact[
                "Valid_NCI_documents"
            ]
        )

        /

        valid_impact[
            "Valid_NCI_documents"
        ].sum()
    )

    impact_summary_records.append({

        "Period": period_name,

        "Topics": len(period_data),

        "Topics_with_valid_MNCI": len(
            valid_impact
        ),

        "Above_average_topics": int(
            period_data["MNCI"].gt(1).sum()
        ),

        "Below_average_topics": int(
            period_data["MNCI"].lt(1).sum()
        ),

        "Average_impact_topics": int(
            period_data["MNCI"].eq(1).sum()
        ),

        "Mean_topic_MNCI": float(
            valid_impact["MNCI"].mean()
        ),

        "Median_topic_MNCI": float(
            valid_impact["MNCI"].median()
        ),

        "Document_weighted_MNCI": float(
            weighted_mnci
        ),

        "Minimum_MNCI": float(
            valid_impact["MNCI"].min()
        ),

        "Maximum_MNCI": float(
            valid_impact["MNCI"].max()
        )

    })

df_impact_summary = pd.DataFrame(
    impact_summary_records
)

print("\n[Citation impact summary]")

display(
    df_impact_summary.round(4)
)


# ==================================================
# 11. Research momentum-impact integration
# ==================================================

# Combine recent-period slope with recent-period
# normalized citation impact.

trend_columns = [
    "Topic",
    "Slope_pp_per_year",
    "Slope_CI_lower",
    "Slope_CI_upper",
    "R_squared",
    "P_value",
    "Q_value",
    "Trend",
    "Documents"
]

df_momentum_impact = (
    df_topic_impact_recent.merge(

        df_trends_recent[
            trend_columns
        ].rename(
            columns={
                "Documents":
                    "Trend_documents"
            }
        ),

        on="Topic",

        how="inner",

        validate="one_to_one"
    )
)

assert len(
    df_momentum_impact
) == 77

# Confirm that the slope and citation analyses
# use the same publication period and documents.

assert np.array_equal(

    df_momentum_impact[
        "Documents"
    ].to_numpy(),

    df_momentum_impact[
        "Trend_documents"
    ].to_numpy()
)

df_momentum_impact["Trend_color"] = (
    df_momentum_impact["Trend"]
    .map(TREND_COLORS)
)

df_momentum_impact["Valid_momentum_impact"] = (
    np.isfinite(
        df_momentum_impact[
            "Slope_pp_per_year"
        ]
    )
    &
    np.isfinite(
        df_momentum_impact["MNCI"]
    )
)


# ==================================================
# 12. Geometric quadrant classification
# ==================================================

# Geometric quadrants are determined by
# slope direction and MNCI relative to 1.
#
# Statistical significance is treated separately.

slope = df_momentum_impact[
    "Slope_pp_per_year"
]

mnci = df_momentum_impact["MNCI"]

df_momentum_impact["Quadrant"] = np.select(

    [
        slope.gt(0) & mnci.gt(1),

        slope.gt(0) & mnci.lt(1),

        slope.lt(0) & mnci.gt(1),

        slope.lt(0) & mnci.lt(1)
    ],

    [
        "Growing / High impact",

        "Growing / Low impact",

        "Declining / High impact",

        "Declining / Low impact"
    ],

    default="Boundary / Unavailable"
)


# ==================================================
# 13. Significance-aware classification
# ==================================================

df_momentum_impact[
    "Momentum_impact_category"
] = np.select(

    [

        df_momentum_impact[
            "Trend"
        ].eq("Hot")
        &
        mnci.gt(1),

        df_momentum_impact[
            "Trend"
        ].eq("Hot")
        &
        mnci.lt(1),

        df_momentum_impact[
            "Trend"
        ].eq("Cold")
        &
        mnci.gt(1),

        df_momentum_impact[
            "Trend"
        ].eq("Cold")
        &
        mnci.lt(1),

        df_momentum_impact[
            "Trend"
        ].eq("Non-significant")
        &
        mnci.notna()

    ],

    [

        "Hot / High impact",

        "Hot / Low impact",

        "Cold / High impact",

        "Cold / Low impact",

        "Non-significant"

    ],

    default="Boundary / Unavailable"
)

CATEGORY_ORDER = [
    "Hot / High impact",
    "Hot / Low impact",
    "Cold / High impact",
    "Cold / Low impact",
    "Non-significant",
    "Boundary / Unavailable"
]

df_momentum_impact_summary = (
    df_momentum_impact[
        "Momentum_impact_category"
    ]
    .value_counts()
    .reindex(
        CATEGORY_ORDER,
        fill_value=0
    )
    .rename("Number_of_topics")
    .rename_axis("Category")
    .reset_index()
)

df_momentum_impact_summary[
    "Topic_share_percent"
] = (

    df_momentum_impact_summary[
        "Number_of_topics"
    ]

    / N_TOPICS

    * 100
)

print("\n" + "=" * 75)
print("MOMENTUM-IMPACT CLASSIFICATION")
print("=" * 75)

display(
    df_momentum_impact_summary.round(3)
)


# ==================================================
# 14. Momentum-impact correlation
# ==================================================

valid_momentum = (
    df_momentum_impact.loc[
        df_momentum_impact[
            "Valid_momentum_impact"
        ]
    ]
)

if (

    len(valid_momentum) >= 3

    and valid_momentum[
        "Slope_pp_per_year"
    ].nunique() > 1

    and valid_momentum[
        "MNCI"
    ].nunique() > 1

):

    momentum_rho, momentum_p = (
        spearmanr(

            valid_momentum[
                "Slope_pp_per_year"
            ],

            valid_momentum["MNCI"]
        )
    )

else:

    momentum_rho = np.nan

    momentum_p = np.nan

df_momentum_correlation = pd.DataFrame([{

    "Period": "2016–2025",

    "Number_of_topics": len(
        valid_momentum
    ),

    "Spearman_rho": float(
        momentum_rho
    ),

    "P_value": float(
        momentum_p
    )

}])

print("\n[Research momentum-impact correlation]")

display(
    df_momentum_correlation.round(5)
)


# ==================================================
# 15. Prepare annual topic citation metrics
# ==================================================

# These are publication-cohort citation metrics.
# They do not represent citations received
# during each calendar year.

df_topic_annual_impact = (
    df_topic_citation_assigned
    .groupby(
        ["Topic", "Year"],
        as_index=False
    )
    .agg(

        Citation_documents=(
            "Document_ID",
            "count"
        ),

        Valid_citation_documents=(
            "Citations",
            "count"
        ),

        Valid_NCI_documents=(
            "NCI",
            "count"
        ),

        Total_citations=(
            "Citations",
            lambda x: x.sum(
                min_count=1
            )
        ),

        NCI_sum=(
            "NCI",
            lambda x: x.sum(
                min_count=1
            )
        ),

        Annual_MNCI_raw=(
            "NCI",
            "mean"
        ),

        Annual_median_NCI=(
            "NCI",
            "median"
        )

    )
)

# Include every topic-year combination
# using the temporal dataset from Cell 22-A.

df_topic_annual_impact = (
    df_topic_temporal[
        [
            "Topic",
            "Topic_ID",
            "Topic_label",
            "Topic_short_label",
            "Year",
            "Documents",
            "Topic_proportion_percent",
            "Assigned_proportion_percent",
            "Cluster",
            "Cluster_ID",
            "Cluster_color"
        ]
    ]
    .merge(

        df_topic_annual_impact,

        on=["Topic", "Year"],

        how="left",

        validate="one_to_one"
    )
    .sort_values(
        ["Topic", "Year"]
    )
    .reset_index(drop=True)
)

count_columns = [
    "Citation_documents",
    "Valid_citation_documents",
    "Valid_NCI_documents"
]

for column in count_columns:

    df_topic_annual_impact[column] = (
        df_topic_annual_impact[column]
        .fillna(0)
        .astype(int)
    )

assert np.array_equal(

    df_topic_annual_impact[
        "Documents"
    ].to_numpy(),

    df_topic_annual_impact[
        "Citation_documents"
    ].to_numpy()
)

df_topic_annual_impact[
    "Annual_NCI_coverage_percent"
] = (

    df_topic_annual_impact[
        "Valid_NCI_documents"
    ]

    /

    df_topic_annual_impact[
        "Documents"
    ].replace(
        0,
        np.nan
    )

    * 100
)


# ==================================================
# 16. Annual MNCI reliability screening
# ==================================================

# Retain raw annual values in the numerical output.
# Suppress poorly supported values only
# in the publication figure.

df_topic_annual_impact[
    "Annual_MNCI_reliable"
] = (

    df_topic_annual_impact[
        "Valid_NCI_documents"
    ].ge(
        MIN_ANNUAL_CITATION_DOCUMENTS
    )

    &

    df_topic_annual_impact[
        "Annual_NCI_coverage_percent"
    ].ge(
        MIN_CITATION_COVERAGE
    )
)

df_topic_annual_impact["Annual_MNCI"] = (

    df_topic_annual_impact[
        "Annual_MNCI_raw"
    ]

    .where(

        df_topic_annual_impact[
            "Annual_MNCI_reliable"
        ]
    )
)


# ==================================================
# 17. Three-year rolling MNCI
# ==================================================

# Use a document-weighted pooled MNCI:
#
# Sum of document-level NCI values
# divided by valid document count
# over the current and previous two years.
#
# This avoids giving small annual cohorts
# the same weight as large annual cohorts.

df_topic_annual_impact[
    "Rolling_NCI_sum"
] = (

    df_topic_annual_impact["NCI_sum"]
    .fillna(0)

    .groupby(
        df_topic_annual_impact["Topic"]
    )

    .transform(

        lambda x: x.rolling(

            window=ROLLING_WINDOW,

            min_periods=ROLLING_WINDOW

        ).sum()
    )
)

df_topic_annual_impact[
    "Rolling_valid_documents"
] = (

    df_topic_annual_impact
    .groupby("Topic")[
        "Valid_NCI_documents"
    ]

    .transform(

        lambda x: x.rolling(

            window=ROLLING_WINDOW,

            min_periods=ROLLING_WINDOW

        ).sum()
    )
)

df_topic_annual_impact[
    "Rolling_total_documents"
] = (

    df_topic_annual_impact
    .groupby("Topic")["Documents"]

    .transform(

        lambda x: x.rolling(

            window=ROLLING_WINDOW,

            min_periods=ROLLING_WINDOW

        ).sum()
    )
)

df_topic_annual_impact[
    "Rolling_NCI_coverage_percent"
] = (

    df_topic_annual_impact[
        "Rolling_valid_documents"
    ]

    /

    df_topic_annual_impact[
        "Rolling_total_documents"
    ].replace(
        0,
        np.nan
    )

    * 100
)

df_topic_annual_impact[
    "Rolling_3yr_MNCI_raw"
] = (

    df_topic_annual_impact[
        "Rolling_NCI_sum"
    ]

    /

    df_topic_annual_impact[
        "Rolling_valid_documents"
    ].replace(
        0,
        np.nan
    )
)

rolling_reliable = (

    df_topic_annual_impact[
        "Rolling_valid_documents"
    ].ge(
        MIN_ANNUAL_CITATION_DOCUMENTS
        * ROLLING_WINDOW
    )

    &

    df_topic_annual_impact[
        "Rolling_NCI_coverage_percent"
    ].ge(
        MIN_CITATION_COVERAGE
    )
)

df_topic_annual_impact[
    "Rolling_3yr_MNCI"
] = (

    df_topic_annual_impact[
        "Rolling_3yr_MNCI_raw"
    ]

    .where(
        rolling_reliable
    )
)

assert len(
    df_topic_annual_impact
) == 77 * 16


# ==================================================
# 18. Evaluate temporal data availability
# ==================================================

df_topic_temporal_coverage = (
    df_topic_annual_impact
    .groupby(
        "Topic",
        as_index=False
    )
    .agg(

        Reliable_annual_MNCI_years=(
            "Annual_MNCI",
            "count"
        ),

        Reliable_rolling_MNCI_years=(
            "Rolling_3yr_MNCI",
            "count"
        ),

        Total_valid_NCI_documents=(
            "Valid_NCI_documents",
            "sum"
        )

    )
)

df_momentum_impact = (
    df_momentum_impact.merge(

        df_topic_temporal_coverage,

        on="Topic",

        how="left",

        validate="one_to_one"
    )
)


# ==================================================
# 19. Representative topic selection
# ==================================================

# Select one significant topic from each category.
#
# Selection prioritizes:
# 1. Adequate citation coverage
# 2. Sufficient valid citation observations
# 3. Sufficient annual temporal coverage
# 4. Strong absolute research momentum
# 5. Distance from the MNCI baseline
#
# No non-significant topic is substituted
# for a significant Hot or Cold topic.

REPRESENTATIVE_CATEGORIES = [

    "Hot / High impact",

    "Hot / Low impact",

    "Cold / High impact",

    "Cold / Low impact"

]

MIN_RELIABLE_YEARS = 10

df_momentum_impact[
    "Eligible_representative"
] = (

    df_momentum_impact[
        "Valid_momentum_impact"
    ]

    &

    df_momentum_impact[
        "NCI_coverage_percent"
    ].ge(
        MIN_CITATION_COVERAGE
    )

    &

    df_momentum_impact[
        "Valid_NCI_documents"
    ].ge(
        MIN_REPRESENTATIVE_DOCUMENTS
    )

    &

    df_momentum_impact[
        "Reliable_annual_MNCI_years"
    ].ge(
        MIN_RELIABLE_YEARS
    )

    &

    df_momentum_impact[
        "Momentum_impact_category"
    ].isin(
        REPRESENTATIVE_CATEGORIES
    )
)

df_momentum_impact[
    "Absolute_slope"
] = (

    df_momentum_impact[
        "Slope_pp_per_year"
    ].abs()
)

df_momentum_impact[
    "Impact_distance"
] = (

    df_momentum_impact["MNCI"]
    - MNCI_BASELINE

).abs()

representative_records = []

representative_candidate_tables = []

missing_categories = []

for category in REPRESENTATIVE_CATEGORIES:

    candidates = (
        df_momentum_impact.loc[

            df_momentum_impact[
                "Momentum_impact_category"
            ].eq(category)

            &

            df_momentum_impact[
                "Eligible_representative"
            ]

        ]
        .copy()
        .sort_values(

            [
                "Absolute_slope",
                "Impact_distance",
                "Valid_NCI_documents",
                "Topic"
            ],

            ascending=[
                False,
                False,
                False,
                True
            ]
        )
        .reset_index(drop=True)
    )

    candidates["Selection_rank"] = (
        np.arange(
            1,
            len(candidates) + 1
        )
    )

    representative_candidate_tables.append(
        candidates
    )

    if candidates.empty:

        missing_categories.append(
            category
        )

        continue

    selected = candidates.iloc[0].copy()

    representative_records.append(
        selected
    )

if representative_records:

    df_representative_impact_topics = (
        pd.DataFrame(
            representative_records
        )
        .reset_index(drop=True)
    )

else:

    df_representative_impact_topics = (
        df_momentum_impact
        .iloc[0:0]
        .copy()
    )

df_representative_impact_candidates = (
    pd.concat(
        representative_candidate_tables,
        ignore_index=True
    )
)

representative_impact_topic_ids = (
    df_representative_impact_topics[
        "Topic"
    ]
    .astype(int)
    .tolist()
)

df_momentum_impact[
    "Selected_representative"
] = (

    df_momentum_impact[
        "Topic"
    ].isin(
        representative_impact_topic_ids
    )
)


# ==================================================
# 20. Display selected representative topics
# ==================================================

REPRESENTATIVE_DISPLAY_COLUMNS = [

    "Topic_ID",

    "Topic_label",

    "Momentum_impact_category",

    "Documents",

    "Slope_pp_per_year",

    "Q_value",

    "MNCI",

    "Median_NCI",

    "Top10_citation_percent",

    "NCI_coverage_percent",

    "Reliable_annual_MNCI_years"

]

print("\n" + "=" * 75)
print("REPRESENTATIVE TOPICS FOR FIG. 8(b–e)")
print("=" * 75)

display(

    df_representative_impact_topics[
        REPRESENTATIVE_DISPLAY_COLUMNS
    ]
    .round(5)
)

if missing_categories:

    print(
        "\nWARNING: No eligible representative "
        "topic in the following categories:"
    )

    for category in missing_categories:

        print(f" - {category}")

    print(
        "\nDo not force representative selection. "
        "Inspect the candidate data first."
    )

else:

    print(
        "\nAll four representative categories "
        "are available."
    )


# ==================================================
# 21. Extract representative temporal profiles
# ==================================================

df_representative_impact_temporal = (

    df_topic_annual_impact.loc[

        df_topic_annual_impact[
            "Topic"
        ].isin(
            representative_impact_topic_ids
        )

    ]
    .copy()
)

representative_category_map = (

    df_representative_impact_topics
    .set_index("Topic")[
        "Momentum_impact_category"
    ]
    .to_dict()
)

df_representative_impact_temporal[
    "Momentum_impact_category"
] = (

    df_representative_impact_temporal[
        "Topic"
    ].map(
        representative_category_map
    )
)

# Order panels consistently.

category_order_map = {

    category: index

    for index, category in enumerate(
        REPRESENTATIVE_CATEGORIES
    )
}

df_representative_impact_temporal[
    "Panel_order"
] = (

    df_representative_impact_temporal[
        "Momentum_impact_category"
    ]
    .map(
        category_order_map
    )
)

df_representative_impact_temporal = (

    df_representative_impact_temporal

    .sort_values(
        [
            "Panel_order",
            "Year"
        ]
    )

    .reset_index(drop=True)
)

print("\n[Representative temporal data]")

display(

    df_representative_impact_temporal[
        [
            "Topic_ID",
            "Year",
            "Documents",
            "Topic_proportion_percent",
            "Annual_MNCI",
            "Rolling_3yr_MNCI",
            "Momentum_impact_category"
        ]
    ]
    .round(4)
)


# ==================================================
# 22. Citation impact robustness diagnostics
# ==================================================

# MNCI can be influenced by highly cited papers.
# Compare MNCI ranking with median NCI
# and the top-decile citation indicator.

df_impact_robustness = (

    df_topic_impact_recent[
        [
            "Topic",
            "Topic_ID",
            "Topic_label",
            "Documents",
            "MNCI",
            "Median_NCI",
            "Top10_citation_percent",
            "NCI_coverage_percent"
        ]
    ]
    .copy()
)

df_impact_robustness[
    "Median_NCI_rank"
] = (

    df_impact_robustness[
        "Median_NCI"
    ]
    .rank(
        ascending=False,
        method="average"
    )
)

df_impact_robustness[
    "MNCI_rank"
] = (

    df_impact_robustness["MNCI"]
    .rank(
        ascending=False,
        method="average"
    )
)

df_impact_robustness[
    "Top10_rank"
] = (

    df_impact_robustness[
        "Top10_citation_percent"
    ]
    .rank(
        ascending=False,
        method="average"
    )
)

robustness_records = []

for metric in [

    "Median_NCI",

    "Top10_citation_percent"

]:

    valid_pairs = (

        df_impact_robustness[
            [
                "MNCI",
                metric
            ]
        ]
        .dropna()
    )

    if (

        len(valid_pairs) >= 3

        and valid_pairs[
            "MNCI"
        ].nunique() > 1

        and valid_pairs[
            metric
        ].nunique() > 1

    ):

        rho, p_value = spearmanr(

            valid_pairs["MNCI"],

            valid_pairs[metric]
        )

    else:

        rho = np.nan

        p_value = np.nan

    robustness_records.append({

        "Reference_metric": "MNCI",

        "Comparison_metric": metric,

        "Number_of_topics": len(
            valid_pairs
        ),

        "Spearman_rho": float(rho),

        "P_value": float(p_value)

    })

df_impact_robustness_summary = (
    pd.DataFrame(
        robustness_records
    )
)

print("\n[Citation impact robustness]")

display(
    df_impact_robustness_summary.round(5)
)


# ==================================================
# 23. Construct comprehensive citation impact table
# ==================================================

# Retain all 77 topics for supplementary reporting.

df_citation_impact_table = (

    df_momentum_impact[
        [
            "Topic_ID",
            "Topic_label",
            "Documents",
            "Valid_NCI_documents",
            "Total_citations",
            "Mean_citations",
            "MNCI",
            "Median_NCI",
            "Top10_citation_percent",
            "Slope_pp_per_year",
            "Q_value",
            "Trend",
            "Momentum_impact_category",
            "Selected_representative"
        ]
    ]

    .sort_values(
        "MNCI",
        ascending=False,
        na_position="last"
    )

    .reset_index(drop=True)
)

df_citation_impact_table.insert(

    0,

    "Rank",

    np.arange(
        1,
        len(df_citation_impact_table) + 1
    )
)


# ==================================================
# 24. Save numerical results
# ==================================================

citation_output_tables = {

    "Citation_Reference_Groups.csv":
        df_citation_baseline,

    "Citation_Normalization_Validation.csv":
        df_normalization_validation,

    "Top10_Citation_Reference.csv":
        df_top10_reference,

    "Document_Level_Citation_Impact.csv":
        df_citation_reference,

    "Topic_Citation_Impact_2010_2025.csv":
        df_topic_impact_long,

    "Topic_Citation_Impact_2016_2025.csv":
        df_topic_impact_recent,

    "Topic_Citation_Impact_All_Periods.csv":
        df_topic_impact,

    "Citation_Impact_Summary.csv":
        df_impact_summary,

    "Research_Momentum_Impact.csv":
        df_momentum_impact,

    "Research_Momentum_Impact_Summary.csv":
        df_momentum_impact_summary,

    "Momentum_Impact_Correlation.csv":
        df_momentum_correlation,

    "Annual_Topic_Citation_Impact.csv":
        df_topic_annual_impact,

    "Topic_Temporal_Citation_Coverage.csv":
        df_topic_temporal_coverage,

    "Representative_Impact_Candidates.csv":
        df_representative_impact_candidates,

    "Representative_Impact_Topics.csv":
        df_representative_impact_topics,

    "Representative_Impact_Temporal_Profiles.csv":
        df_representative_impact_temporal,

    "Citation_Impact_Robustness.csv":
        df_impact_robustness,

    "Citation_Impact_Robustness_Summary.csv":
        df_impact_robustness_summary,

    "Supplementary_Topic_Citation_Impact_Table.csv":
        df_citation_impact_table

}

for filename, dataframe in (
    citation_output_tables.items()
):

    dataframe.to_csv(

        CITATION_DIR / filename,

        index=False,

        encoding="utf-8-sig"
    )


# ==================================================
# 25. Save analysis metadata
# ==================================================

citation_metadata = {

    "reference_corpus":
        "All eligible bibliometric documents",

    "reference_documents": int(
        len(df_citation_reference)
    ),

    "topic_eligible_documents": int(
        len(df_topic_citation)
    ),

    "assigned_documents": int(
        len(df_topic_citation_assigned)
    ),

    "number_of_topics": N_TOPICS,

    "citation_normalization":
        "Publication year and document type",

    "NCI_definition":
        "Observed citations divided by reference group mean",

    "MNCI_definition":
        "Arithmetic mean of document-level NCI",

    "MNCI_baseline": MNCI_BASELINE,

    "citation_data_type":
        "Cumulative citations at data retrieval",

    "missing_citation_handling":
        "Excluded from citation calculations, not replaced with zero",

    "zero_reference_mean_handling":
        "NCI unavailable",

    "top10_tie_handling":
        "Fractional weighting at the citation threshold",

    "long_term_period": [
        2010,
        2025
    ],

    "recent_period": [
        2016,
        2025
    ],

    "momentum_measure":
        "OLS slope of annual topic proportions",

    "momentum_unit":
        "Percentage points per year",

    "significance_threshold": ALPHA,

    "multiple_testing_correction":
        "Benjamini-Hochberg FDR",

    "rolling_window_years":
        ROLLING_WINDOW,

    "rolling_MNCI_method":
        "Document-weighted pooled mean over trailing three years",

    "minimum_annual_citation_documents":
        MIN_ANNUAL_CITATION_DOCUMENTS,

    "minimum_citation_coverage_percent":
        MIN_CITATION_COVERAGE,

    "minimum_representative_documents":
        MIN_REPRESENTATIVE_DOCUMENTS,

    "minimum_reliable_annual_years":
        MIN_RELIABLE_YEARS,

    "representative_selection":
        "Largest absolute slope among eligible significant topics within each impact category",

    "representative_topics": [

        {

            "Topic": int(row["Topic"]),

            "Topic_ID": row["Topic_ID"],

            "Topic_label": row["Topic_label"],

            "Category":
                row["Momentum_impact_category"]

        }

        for _, row in (
            df_representative_impact_topics
            .iterrows()
        )
    ],

    "missing_representative_categories":
        missing_categories,

    "figure_8_dimensions": {

        "a": [10, 4],

        "b": [5, 3],

        "c": [5, 3],

        "d": [5, 3],

        "e": [5, 3]

    },

    "figure_dpi": 200,

    "trend_colors": TREND_COLORS

}

with open(

    CITATION_DIR
    / "Citation_Impact_Metadata.json",

    "w",

    encoding="utf-8"

) as f:

    json.dump(

        citation_metadata,

        f,

        indent=2,

        ensure_ascii=False
    )


# ==================================================
# 26. Final validation
# ==================================================

assert len(
    df_citation_reference
) == 117449

assert len(
    df_topic_citation
) == 113737

assert len(
    df_topic_citation_assigned
) == 79798

assert len(
    df_topic_impact_long
) == 77

assert len(
    df_topic_impact_recent
) == 77

assert len(
    df_momentum_impact
) == 77

assert len(
    df_topic_annual_impact
) == 1232

assert (

    df_momentum_impact_summary[
        "Number_of_topics"
    ].sum()

    == 77
)

assert len(
    representative_impact_topic_ids
) == len(
    set(
        representative_impact_topic_ids
    )
)

assert len(
    df_representative_impact_temporal
) == (

    len(
        representative_impact_topic_ids
    )

    * 16
)

assert np.array_equal(

    df_topic_final[
        "Topic"
    ].to_numpy(),

    final_topics
)

assert (

    df_topic_annual_impact[
        "Documents"
    ].sum()

    == 79798
)

# Validate pooled annual NCI against
# the corresponding period-level MNCI.

annual_long_validation = (

    df_topic_annual_impact

    .groupby("Topic")

    .agg(

        NCI_sum=(
            "NCI_sum",
            lambda x: x.sum(
                min_count=1
            )
        ),

        Valid_documents=(
            "Valid_NCI_documents",
            "sum"
        )
    )
)

annual_long_validation[
    "Reconstructed_MNCI"
] = (

    annual_long_validation["NCI_sum"]

    /

    annual_long_validation[
        "Valid_documents"
    ].replace(
        0,
        np.nan
    )
)

reference_long_mnci = (

    df_topic_impact_long

    .set_index("Topic")["MNCI"]

    .reindex(
        annual_long_validation.index
    )
)

assert np.allclose(

    annual_long_validation[
        "Reconstructed_MNCI"
    ],

    reference_long_mnci,

    atol=1e-10,

    equal_nan=True
)


# ==================================================
# 27. Final report
# ==================================================

print("\n" + "=" * 75)
print("CITATION IMPACT ANALYSIS COMPLETED")
print("=" * 75)

print(
    f"Reference documents: "
    f"{len(df_citation_reference):,}"
)

print(
    f"Topic-eligible documents: "
    f"{len(df_topic_citation):,}"
)

print(
    f"Assigned documents: "
    f"{len(df_topic_citation_assigned):,}"
)

print(
    f"Research topics: {N_TOPICS}"
)

print(
    f"Annual topic-year combinations: "
    f"{len(df_topic_annual_impact):,}"
)

print(
    f"\nRepresentative topics selected: "
    f"{len(representative_impact_topic_ids)}/4"
)

print(
    f"Momentum-impact Spearman rho: "
    f"{momentum_rho:.4f}"
)

print(
    f"Momentum-impact p-value: "
    f"{momentum_p:.5g}"
)

print("\nNormalization: Year × Document Type")

print("Reference MNCI baseline: 1.0")

print("Momentum period: 2016–2025")

print("Temporal profile period: 2010–2025")

print("Rolling MNCI: pooled three-year mean")

print("\nOriginal topic assignments preserved.")

print("Original slope estimates preserved.")

print("Citation normalization validated.")

print("Numerical results saved.")

print("No model retraining.")

print("No figure files saved.")

print(
    f"\nOutput directory:\n"
    f"{CITATION_DIR}"
)

print("\nAll validation checks passed.")

if len(
    representative_impact_topic_ids
) == 4:

    print(
        "\nReady for Cell 23-B: "
        "Fig. 8(a–e)."
    )

else:

    print(
        "\nInspect missing representative "
        "categories before generating Fig. 8."
    )

# %%
# ==================================================
# Cell 23-B. Fig. 8 — Research momentum
# and normalized citation impact
# ==================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import textwrap

from matplotlib.ticker import FormatStrFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import to_rgba

from matplotlib_inline.backend_inline import (
    set_matplotlib_formats
)

from IPython.display import display

_run_notebook_magic('matplotlib', 'inline')
_run_notebook_magic('config', "InlineBackend.print_figure_kwargs = {'bbox_inches': None}")

set_matplotlib_formats("png", bbox_inches=None)


# ==================================================
# 1. Global figure settings
# ==================================================

DPI = 200

FIGSIZE_A = (10, 4)
FIGSIZE_B = (5, 3)
FIGSIZE_C = (5, 3)
FIGSIZE_D = (5, 3)
FIGSIZE_E = (5, 3)

HOT_COLOR = "#D62728"
COLD_COLOR = "#1F77B4"
NS_COLOR = "#949495"

PROPORTION_COLOR = "#82C89B"
ANNUAL_MNCI_COLOR = "#D62728"
ROLLING_MNCI_COLOR = "#1F77B4"

REFERENCE_COLOR = "#949495"

TREND_COLORS = {
    "Hot": HOT_COLOR,
    "Cold": COLD_COLOR,
    "Non-significant": NS_COLOR
}

CATEGORY_ORDER = [
    "Hot / High impact",
    "Hot / Low impact",
    "Cold / High impact",
    "Cold / Low impact"
]

PANEL_NAMES = ["b", "c", "d", "e"]

MAX_BUBBLE_AREA = 1500

BUBBLE_ALPHA = 0.40

MATRIX_LABEL_SIZE = 8

TEMPORAL_TICK_SIZE = 10

N_YTICKS = 5

LABEL_ALL_MATRIX_TOPICS = True

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 11,
    "font.weight": "normal",
    "axes.labelsize": 14,
    "axes.labelweight": "bold",
    "axes.linewidth": 1.0,
    "axes.edgecolor": "black",
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "figure.dpi": DPI,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "axes.unicode_minus": False,
    "savefig.bbox": None,
    "figure.autolayout": False,
    "figure.constrained_layout.use": False
})


# ==================================================
# 2. Validate previous analysis
# ==================================================

required_variables = [
    "df_momentum_impact",
    "df_topic_annual_impact",
    "df_representative_impact_topics",
    "df_momentum_correlation",
    "CITATION_DIR"
]

missing_variables = [
    name
    for name in required_variables
    if name not in globals()
]

if missing_variables:

    raise NameError(
        f"Run Cell 23-A first. "
        f"Missing variables: {missing_variables}"
    )

assert len(df_momentum_impact) == 77

assert len(df_topic_annual_impact) == 77 * 16

assert df_momentum_impact["Topic"].is_unique

assert (
    df_representative_impact_topics["Topic"]
    .is_unique
)

assert not (
    df_representative_impact_topics[
        "Momentum_impact_category"
    ].duplicated().any()
)


# ==================================================
# 3. Common axis styling
# ==================================================

def style_axis(ax):

    for spine in ax.spines.values():

        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(1.0)
        spine.set_zorder(2)

    ax.tick_params(
        axis="both",
        which="major",
        direction="out",
        length=4,
        width=1.0,
        labelsize=11,
        pad=3,
        top=False,
        right=False
    )

    for label in (
        ax.get_xticklabels()
        + ax.get_yticklabels()
    ):

        label.set_fontweight("normal")

    ax.grid(False)
    ax.minorticks_off()


# ==================================================
# 4. Exact axis tick functions
# ==================================================

def nice_step(value):

    if not np.isfinite(value) or value <= 0:

        return 1.0

    exponent = np.floor(
        np.log10(value)
    )

    scale = 10.0 ** exponent

    fraction = value / scale

    candidates = np.array([
        1.0,
        1.25,
        1.5,
        2.0,
        2.5,
        3.0,
        4.0,
        5.0,
        6.0,
        7.5,
        8.0,
        10.0
    ])

    valid = candidates[
        candidates >= fraction - 1e-12
    ]

    return float(
        valid[0] * scale
    )


def tick_decimals(step):

    for decimals in range(10):

        if np.isclose(
            step,
            round(step, decimals),
            rtol=0,
            atol=1e-12
        ):

            return decimals

    return 10


def exact_positive_ticks(
    maximum,
    n_ticks=5,
    padding=0.10
):

    maximum = max(
        float(maximum),
        1e-6
    )

    target = maximum * (
        1 + padding
    )

    step = nice_step(
        target / (n_ticks - 1)
    )

    decimals = tick_decimals(step)

    ticks = np.round(
        np.arange(n_ticks) * step,
        decimals
    )

    return ticks, decimals


def apply_exact_yaxis(
    ax,
    ticks,
    decimals
):

    ax.set_yticks(ticks)

    ax.set_ylim(
        ticks[0],
        ticks[-1]
    )

    ax.yaxis.set_major_formatter(
        FormatStrFormatter(
            f"%.{decimals}f"
        )
    )

    assert np.allclose(
        ax.get_ylim(),
        [
            ax.get_yticks()[0],
            ax.get_yticks()[-1]
        ]
    )


# ==================================================
# 5. Figure clipping validation
# ==================================================

def check_figure_clipping(
    fig,
    panel_name
):

    fig.canvas.draw()

    renderer = fig.canvas.get_renderer()

    figure_bbox = fig.bbox

    clipped = []

    artists = list(fig.texts)
    artists.extend(fig.legends)

    for ax in fig.axes:

        artists.extend([
            ax.xaxis.label,
            ax.yaxis.label,
            ax.title
        ])

        artists.extend(
            ax.get_xticklabels()
        )

        artists.extend(
            ax.get_yticklabels()
        )

        artists.extend(ax.texts)

        legend = ax.get_legend()

        if legend is not None:

            artists.append(legend)

    for artist in artists:

        if not artist.get_visible():

            continue

        if hasattr(artist, "get_text"):

            if not artist.get_text():

                continue

        bbox = artist.get_window_extent(
            renderer
        )

        if (
            bbox.x0 < figure_bbox.x0 - 1
            or bbox.y0 < figure_bbox.y0 - 1
            or bbox.x1 > figure_bbox.x1 + 1
            or bbox.y1 > figure_bbox.y1 + 1
        ):

            if hasattr(artist, "get_text"):

                clipped.append(
                    artist.get_text()
                )

            else:

                clipped.append(
                    type(artist).__name__
                )

    if clipped:

        print(
            f"[{panel_name}] "
            f"Potential clipping: {clipped}"
        )

    else:

        print(
            f"[{panel_name}] "
            "Canvas clipping check passed."
        )


# ==================================================
# 6. Prepare momentum-impact matrix data
# ==================================================

matrix_data = (
    df_momentum_impact.loc[
        df_momentum_impact[
            "Valid_momentum_impact"
        ]
    ]
    .copy()
)

matrix_data["Trend_color"] = (
    matrix_data["Trend"]
    .map(TREND_COLORS)
)

matrix_data["Bubble_area"] = (
    matrix_data["Documents"]
    / matrix_data["Documents"].max()
    * MAX_BUBBLE_AREA
)

matrix_data = (
    matrix_data
    .sort_values(
        "Documents",
        ascending=False
    )
    .reset_index(drop=True)
)

assert matrix_data[
    "Trend_color"
].notna().all()

assert (
    matrix_data["Bubble_area"] > 0
).all()

assert np.isfinite(
    matrix_data["MNCI"]
).all()

assert np.isfinite(
    matrix_data["Slope_pp_per_year"]
).all()

print(
    f"Valid topics in momentum-impact matrix: "
    f"{len(matrix_data)}/77"
)

excluded_matrix_topics = (
    df_momentum_impact.loc[
        ~df_momentum_impact[
            "Valid_momentum_impact"
        ]
    ]
)

if not excluded_matrix_topics.empty:

    print(
        "Topics excluded because citation "
        "impact is unavailable:"
    )

    display(
        excluded_matrix_topics[
            ["Topic_ID", "Topic_label"]
        ]
    )


# ==================================================
# 7. Determine exact matrix axis limits
# ==================================================

# Symmetric X-axis centered on zero.

max_absolute_slope = float(
    matrix_data[
        "Slope_pp_per_year"
    ].abs().max()
)

N_X_INTERVALS = 3

MATRIX_X_STEP = nice_step(
    max_absolute_slope
    * 1.18
    / N_X_INTERVALS
)

MATRIX_X_DECIMALS = tick_decimals(
    MATRIX_X_STEP
)

MATRIX_X_TICKS = np.round(

    np.arange(
        -N_X_INTERVALS,
        N_X_INTERVALS + 1
    )

    * MATRIX_X_STEP,

    MATRIX_X_DECIMALS
)

MATRIX_X_LIMIT = float(
    MATRIX_X_TICKS[-1]
)

# Y-axis starts from zero.
# Ensure the MNCI = 1 reference is visible.

max_mnci = max(
    1.0,
    float(matrix_data["MNCI"].max())
)

MATRIX_Y_TICKS, MATRIX_Y_DECIMALS = (
    exact_positive_ticks(
        maximum=max_mnci,
        n_ticks=6,
        padding=0.15
    )
)


# ==================================================
# 8. Fig. 8(a) — Momentum-impact matrix
# ==================================================

fig = plt.figure(
    figsize=FIGSIZE_A,
    dpi=DPI,
    facecolor="white"
)

ax = fig.add_axes([
    0.090,  # Left
    0.160,  # Bottom
    0.875,  # Width
    0.715   # Height
])

# ----------------------------------------------
# Reference lines
# ----------------------------------------------

ax.axvline(
    0,
    color=REFERENCE_COLOR,
    linewidth=0.9,
    linestyle="--",
    zorder=1
)

ax.axhline(
    1,
    color=REFERENCE_COLOR,
    linewidth=0.9,
    linestyle="--",
    zorder=1
)

# ----------------------------------------------
# Topic bubbles
# ----------------------------------------------

for row in matrix_data.itertuples():

    ax.scatter(
        row.Slope_pp_per_year,
        row.MNCI,
        s=row.Bubble_area,
        facecolor=to_rgba(
            row.Trend_color,
            BUBBLE_ALPHA
        ),
        edgecolor=row.Trend_color,
        linewidth=0.7,
        zorder=3,
        clip_on=False
    )

# ----------------------------------------------
# Highlight selected representative topics
# ----------------------------------------------

representative_matrix_data = (
    matrix_data.loc[
        matrix_data[
            "Selected_representative"
        ]
    ]
)

for row in (
    representative_matrix_data.itertuples()
):

    ax.scatter(
        row.Slope_pp_per_year,
        row.MNCI,
        s=row.Bubble_area,
        facecolor="none",
        edgecolor="black",
        linewidth=1.3,
        zorder=5,
        clip_on=False
    )

# ----------------------------------------------
# Exact X-axis
# ----------------------------------------------

ax.set_xticks(
    MATRIX_X_TICKS
)

ax.set_xlim(
    -MATRIX_X_LIMIT,
    MATRIX_X_LIMIT
)

ax.xaxis.set_major_formatter(
    FormatStrFormatter(
        f"%.{MATRIX_X_DECIMALS}f"
    )
)

ax.set_xlabel(
    "Slope (pp/year)",
    fontsize=14,
    fontweight="bold",
    labelpad=4
)

# ----------------------------------------------
# Exact Y-axis
# ----------------------------------------------

apply_exact_yaxis(
    ax,
    MATRIX_Y_TICKS,
    MATRIX_Y_DECIMALS
)

ax.set_ylabel(
    "MNCI",
    fontsize=14,
    fontweight="bold",
    labelpad=5
)

style_axis(ax)

# ----------------------------------------------
# Quadrant annotations
# ----------------------------------------------

quadrant_labels = [

    (
        0.02,
        0.97,
        "Declining / High impact",
        "left",
        "top"
    ),

    (
        0.98,
        0.97,
        "Growing / High impact",
        "right",
        "top"
    ),

    (
        0.02,
        0.03,
        "Declining / Low impact",
        "left",
        "bottom"
    ),

    (
        0.98,
        0.03,
        "Growing / Low impact",
        "right",
        "bottom"
    )

]

quadrant_texts = []

for x_pos, y_pos, label, ha, va in (
    quadrant_labels
):

    text = ax.text(
        x_pos,
        y_pos,
        label,
        transform=ax.transAxes,
        fontsize=10,
        fontweight="normal",
        color="#555555",
        ha=ha,
        va=va,
        zorder=7,
        bbox={
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.85,
            "pad": 1.5
        }
    )

    quadrant_texts.append(text)


# ==================================================
# 9. Matrix topic labels
# ==================================================

# All topic IDs can be displayed.
# Representative topics are emphasized in bold.

if LABEL_ALL_MATRIX_TOPICS:

    matrix_label_data = (
        matrix_data.copy()
    )

else:

    matrix_label_data = (
        matrix_data.loc[
            matrix_data[
                "Selected_representative"
            ]
        ]
    )

matrix_texts = []

for row in (
    matrix_label_data.itertuples()
):

    selected = bool(
        row.Selected_representative
    )

    text = ax.text(
        row.Slope_pp_per_year,
        row.MNCI,
        row.Topic_ID,
        fontsize=(
            MATRIX_LABEL_SIZE + 1
            if selected
            else MATRIX_LABEL_SIZE
        ),
        fontweight=(
            "bold"
            if selected
            else "normal"
        ),
        color="black",
        ha="center",
        va="center",
        zorder=8
    )

    matrix_texts.append(text)


# ----------------------------------------------
# Automatic label adjustment
# ----------------------------------------------

LABEL_ADJUSTMENT = "Not applied"

try:

    from adjustText import adjust_text

    np.random.seed(42)

    fig.canvas.draw()

    adjust_text(
        matrix_texts,

        x=matrix_data[
            "Slope_pp_per_year"
        ].to_numpy(),

        y=matrix_data[
            "MNCI"
        ].to_numpy(),

        target_x=matrix_label_data[
            "Slope_pp_per_year"
        ].to_numpy(),

        target_y=matrix_label_data[
            "MNCI"
        ].to_numpy(),

        objects=quadrant_texts,

        ax=ax,

        avoid_self=True,

        prevent_crossings=True,

        expand=(1.15, 1.25),

        force_text=(0.25, 0.35),

        force_static=(0.08, 0.12),

        force_pull=(0.02, 0.02),

        force_explode=(0.10, 0.20),

        ensure_inside_axes=True,

        expand_axes=False,

        min_arrow_len=5,

        iter_lim=1500,

        arrowprops={
            "arrowstyle": "-",
            "color": "#949495",
            "lw": 0.4,
            "alpha": 0.8
        }
    )

    LABEL_ADJUSTMENT = "adjustText applied"

except ImportError:

    # Avoid displaying all overlapping labels
    # when adjustText is unavailable.

    for text, row in zip(
        matrix_texts,
        matrix_label_data.itertuples()
    ):

        if not row.Selected_representative:

            text.set_visible(False)

    LABEL_ADJUSTMENT = (
        "Representative labels only"
    )

    print(
        "adjustText unavailable. "
        "Only representative topic labels "
        "are displayed."
    )


# ==================================================
# 10. Matrix legend
# ==================================================

trend_handles = [

    Line2D(
        [0],
        [0],
        marker="o",
        linestyle="none",
        markersize=8,
        markerfacecolor=to_rgba(
            HOT_COLOR,
            BUBBLE_ALPHA
        ),
        markeredgecolor=HOT_COLOR,
        label="Hot"
    ),

    Line2D(
        [0],
        [0],
        marker="o",
        linestyle="none",
        markersize=8,
        markerfacecolor=to_rgba(
            COLD_COLOR,
            BUBBLE_ALPHA
        ),
        markeredgecolor=COLD_COLOR,
        label="Cold"
    ),

    Line2D(
        [0],
        [0],
        marker="o",
        linestyle="none",
        markersize=8,
        markerfacecolor=to_rgba(
            NS_COLOR,
            BUBBLE_ALPHA
        ),
        markeredgecolor=NS_COLOR,
        label="Non-significant"
    ),

    Line2D(
        [0],
        [0],
        marker="o",
        linestyle="none",
        markersize=8,
        markerfacecolor="none",
        markeredgecolor="black",
        markeredgewidth=1.2,
        label="Representative topic"
    )

]

ax.legend(
    handles=trend_handles,
    loc="lower center",
    bbox_to_anchor=(0.5, 1.02),
    ncol=4,
    frameon=False,
    fontsize=10,
    handletextpad=0.4,
    columnspacing=1.3,
    borderaxespad=0
)

# ----------------------------------------------
# Display matrix
# ----------------------------------------------

check_figure_clipping(
    fig,
    "Fig. 8(a)"
)

plt.show()
plt.close(fig)


# ==================================================
# 11. Representative topic selection results
# ==================================================

representative_data = (
    df_representative_impact_topics.copy()
)

representative_data["Panel_order"] = (
    representative_data[
        "Momentum_impact_category"
    ]
    .map({
        category: index
        for index, category
        in enumerate(CATEGORY_ORDER)
    })
)

representative_data = (
    representative_data
    .sort_values("Panel_order")
    .reset_index(drop=True)
)

print("\n[Representative topics for Fig. 8]")

display(

    representative_data[
        [
            "Topic_ID",
            "Topic_label",
            "Momentum_impact_category",
            "Slope_pp_per_year",
            "Q_value",
            "MNCI",
            "Documents",
            "Reliable_annual_MNCI_years"
        ]
    ].round(4)
)

available_categories = set(
    representative_data[
        "Momentum_impact_category"
    ]
)

missing_categories = [
    category
    for category in CATEGORY_ORDER
    if category not in available_categories
]

if missing_categories:

    print(
        "\nNo eligible representative topic "
        "for the following categories:"
    )

    for category in missing_categories:

        print(f" - {category}")

    print(
        "Unavailable categories will be "
        "skipped rather than artificially filled."
    )


# ==================================================
# 12. Prepare temporal profile dataset
# ==================================================

selected_topic_ids = (
    representative_data["Topic"]
    .astype(int)
    .tolist()
)

profile_data = (
    df_topic_annual_impact.loc[
        df_topic_annual_impact["Topic"]
        .isin(selected_topic_ids)
    ]
    .copy()
    .sort_values(
        ["Topic", "Year"]
    )
)

assert len(profile_data) == (
    len(selected_topic_ids) * 16
)

# ----------------------------------------------
# Shared MNCI axis across all four panels
# ----------------------------------------------

# This allows direct comparison of
# normalized citation impact.

if not profile_data.empty:

    impact_values = (
        profile_data[
            [
                "Annual_MNCI",
                "Rolling_3yr_MNCI"
            ]
        ]
        .to_numpy(dtype=float)
        .ravel()
    )

    finite_impact_values = (
        impact_values[
            np.isfinite(impact_values)
        ]
    )

    if len(finite_impact_values) > 0:

        max_temporal_mnci = max(
            1.0,
            float(
                finite_impact_values.max()
            )
        )

    else:

        max_temporal_mnci = 1.0

else:

    max_temporal_mnci = 1.0

SHARED_MNCI_TICKS, SHARED_MNCI_DECIMALS = (
    exact_positive_ticks(
        maximum=max_temporal_mnci,
        n_ticks=N_YTICKS,
        padding=0.10
    )
)

print(
    "\nShared temporal MNCI ticks:",
    SHARED_MNCI_TICKS
)


# ==================================================
# 13. Common temporal profile legend
# ==================================================

temporal_handles = [

    Patch(
        facecolor=PROPORTION_COLOR,
        edgecolor="none",
        alpha=0.75,
        label="Topic proportion"
    ),

    Line2D(
        [0],
        [0],
        color=ANNUAL_MNCI_COLOR,
        linewidth=1.1,
        marker="o",
        markersize=4,
        markerfacecolor="none",
        markeredgewidth=1.0,
        label="Annual MNCI"
    ),

    Line2D(
        [0],
        [0],
        color=ROLLING_MNCI_COLOR,
        linewidth=1.4,
        marker="s",
        markersize=3.5,
        markerfacecolor="none",
        markeredgewidth=1.0,
        label="3-year rolling MNCI"
    )

]


# ==================================================
# 14. Temporal profile visualization function
# ==================================================

temporal_axis_records = []

def plot_temporal_impact_profile(
    representative,
    panel_name,
    figsize=(5, 3)
):

    topic_id = int(
        representative["Topic"]
    )

    topic_name = (
        representative["Topic_short_label"]
    )

    category = (
        representative[
            "Momentum_impact_category"
        ]
    )

    data = (
        profile_data.loc[
            profile_data["Topic"] == topic_id
        ]
        .sort_values("Year")
        .reset_index(drop=True)
    )

    assert len(data) == 16

    x = data["Year"].to_numpy()

    proportion = data[
        "Topic_proportion_percent"
    ].to_numpy(dtype=float)

    annual_mnci = data[
        "Annual_MNCI"
    ].to_numpy(dtype=float)

    rolling_mnci = data[
        "Rolling_3yr_MNCI"
    ].to_numpy(dtype=float)

    # ------------------------------------------
    # Fixed canvas
    # ------------------------------------------

    fig = plt.figure(
        figsize=figsize,
        dpi=DPI,
        facecolor="white"
    )

    ax1 = fig.add_axes([
        0.160,  # Left
        0.190,  # Bottom
        0.680,  # Width
        0.580   # Height
    ])

    ax2 = ax1.twinx()

    ax2.set_zorder(
        ax1.get_zorder() + 1
    )

    ax2.patch.set_visible(False)

    # ------------------------------------------
    # Left Y-axis: annual topic proportions
    # ------------------------------------------

    ax1.bar(
        x,
        proportion,
        width=0.70,
        color=PROPORTION_COLOR,
        edgecolor="none",
        alpha=0.75,
        zorder=2
    )

    # ------------------------------------------
    # Right Y-axis: MNCI baseline
    # ------------------------------------------

    ax2.axhline(
        1.0,
        color=REFERENCE_COLOR,
        linewidth=0.8,
        linestyle="--",
        zorder=1
    )

    # ------------------------------------------
    # Annual normalized citation impact
    # ------------------------------------------

    ax2.plot(
        x,
        annual_mnci,
        color=ANNUAL_MNCI_COLOR,
        linewidth=1.1,
        marker="o",
        markersize=4.5,
        markerfacecolor="none",
        markeredgecolor=ANNUAL_MNCI_COLOR,
        markeredgewidth=1.0,
        zorder=4
    )

    # ------------------------------------------
    # Three-year rolling normalized impact
    # ------------------------------------------

    ax2.plot(
        x,
        rolling_mnci,
        color=ROLLING_MNCI_COLOR,
        linewidth=1.4,
        marker="s",
        markersize=3.5,
        markerfacecolor="none",
        markeredgecolor=ROLLING_MNCI_COLOR,
        markeredgewidth=1.0,
        zorder=5
    )

    # ------------------------------------------
    # X-axis
    # ------------------------------------------

    ax1.set_xticks([
        2010,
        2013,
        2016,
        2019,
        2022,
        2025
    ])

    # Half-year margins prevent clipping
    # the first and last bars.

    ax1.set_xlim(
        2009.5,
        2025.5
    )

    ax1.set_xlabel(
        "Year",
        fontsize=14,
        fontweight="bold",
        labelpad=4
    )

    # ------------------------------------------
    # Left Y-axis exact ticks
    # ------------------------------------------

    left_ticks, left_decimals = (
        exact_positive_ticks(
            maximum=np.nanmax(
                proportion
            ),
            n_ticks=N_YTICKS,
            padding=0.10
        )
    )

    apply_exact_yaxis(
        ax1,
        left_ticks,
        left_decimals
    )

    ax1.set_ylabel(
        "Topic proportion (%)",
        fontsize=12,
        fontweight="bold",
        labelpad=4
    )

    # ------------------------------------------
    # Right Y-axis exact ticks
    # ------------------------------------------

    apply_exact_yaxis(
        ax2,
        SHARED_MNCI_TICKS,
        SHARED_MNCI_DECIMALS
    )

    ax2.set_ylabel(
        "MNCI",
        fontsize=12,
        fontweight="bold",
        labelpad=4
    )

    # ------------------------------------------
    # Axis styling
    # ------------------------------------------

    style_axis(ax1)

    ax1.tick_params(
        axis="both",
        labelsize=TEMPORAL_TICK_SIZE,
        pad=3
    )

    # Prevent duplicated axis frames.

    ax2.spines["left"].set_visible(False)

    ax2.spines["bottom"].set_visible(False)

    ax2.spines["top"].set_visible(False)

    ax2.spines["right"].set_visible(True)

    ax2.spines["right"].set_color("black")

    ax2.spines["right"].set_linewidth(1.0)

    ax2.tick_params(
        axis="y",
        direction="out",
        right=True,
        left=False,
        labelright=True,
        labelleft=False,
        labelsize=TEMPORAL_TICK_SIZE,
        length=4,
        width=1.0,
        pad=3
    )

    ax2.tick_params(
        axis="x",
        bottom=False,
        top=False,
        labelbottom=False,
        labeltop=False
    )

    ax2.grid(False)

    ax2.minorticks_off()

    # ------------------------------------------
    # Category heading
    # ------------------------------------------

    category_color = (
        HOT_COLOR
        if category.startswith("Hot")
        else COLD_COLOR
    )

    fig.text(
        0.50,
        0.975,
        category,
        fontsize=11,
        fontweight="bold",
        color=category_color,
        ha="center",
        va="top"
    )

    # ------------------------------------------
    # Topic title
    # ------------------------------------------

    topic_title = (
        f"{representative['Topic_ID']}: "
        f"{topic_name}"
    )

    topic_title = textwrap.fill(
        topic_title,
        width=48,
        break_long_words=False,
        break_on_hyphens=False
    )

    fig.text(
        0.50,
        0.910,
        topic_title,
        fontsize=9,
        fontweight="normal",
        color="black",
        ha="center",
        va="top",
        linespacing=1.0
    )

    # ------------------------------------------
    # Compact legend
    # ------------------------------------------

    fig.legend(
        handles=temporal_handles,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.825),
        ncol=3,
        frameon=False,
        fontsize=7,
        handlelength=1.6,
        handletextpad=0.35,
        columnspacing=0.9,
        borderaxespad=0
    )

    # ------------------------------------------
    # Verify dual-axis alignment
    # ------------------------------------------

    assert len(
        ax1.get_yticks()
    ) == N_YTICKS

    assert len(
        ax2.get_yticks()
    ) == N_YTICKS

    assert np.allclose(
        ax1.get_ylim(),
        [
            ax1.get_yticks()[0],
            ax1.get_yticks()[-1]
        ]
    )

    assert np.allclose(
        ax2.get_ylim(),
        [
            ax2.get_yticks()[0],
            ax2.get_yticks()[-1]
        ]
    )

    temporal_axis_records.append({

        "Panel": panel_name,

        "Topic_ID":
            representative["Topic_ID"],

        "Category": category,

        "Left_Y_min":
            float(left_ticks[0]),

        "Left_Y_max":
            float(left_ticks[-1]),

        "Left_Y_step":
            float(
                left_ticks[1]
                - left_ticks[0]
            ),

        "Right_Y_min":
            float(
                SHARED_MNCI_TICKS[0]
            ),

        "Right_Y_max":
            float(
                SHARED_MNCI_TICKS[-1]
            ),

        "Right_Y_step":
            float(
                SHARED_MNCI_TICKS[1]
                - SHARED_MNCI_TICKS[0]
            ),

        "Number_of_Y_ticks":
            N_YTICKS,

        "Valid_annual_MNCI_years":
            int(
                np.isfinite(
                    annual_mnci
                ).sum()
            ),

        "Valid_rolling_MNCI_years":
            int(
                np.isfinite(
                    rolling_mnci
                ).sum()
            )

    })

    # ------------------------------------------
    # Final clipping check
    # ------------------------------------------

    check_figure_clipping(
        fig,
        panel_name
    )

    plt.show()
    plt.close(fig)


# ==================================================
# 15. Fig. 8(b–e) — Temporal impact profiles
# ==================================================

panel_sizes = [
    FIGSIZE_B,
    FIGSIZE_C,
    FIGSIZE_D,
    FIGSIZE_E
]

generated_panels = []

for category, panel, figsize in zip(

    CATEGORY_ORDER,

    PANEL_NAMES,

    panel_sizes

):

    selected = (
        representative_data.loc[
            representative_data[
                "Momentum_impact_category"
            ].eq(category)
        ]
    )

    if selected.empty:

        print(
            f"\nFig. 8({panel}) skipped: "
            f"{category}"
        )

        continue

    representative = (
        selected.iloc[0]
    )

    print(
        f"\nFig. 8({panel}) — "
        f"{category}"
    )

    print(
        f"{representative['Topic_ID']}: "
        f"{representative['Topic_label']}"
    )

    plot_temporal_impact_profile(

        representative=representative,

        panel_name=f"Fig. 8({panel})",

        figsize=figsize
    )

    generated_panels.append(panel)


# ==================================================
# 16. Temporal axis settings
# ==================================================

df_temporal_axis_settings = (
    pd.DataFrame(
        temporal_axis_records
    )
)

print("\n[Temporal profile axis settings]")

display(
    df_temporal_axis_settings
)


# ==================================================
# 17. Matrix axis settings
# ==================================================

df_matrix_axis_settings = pd.DataFrame([{

    "Figure": "Fig. 8(a)",

    "X_min": float(
        MATRIX_X_TICKS[0]
    ),

    "X_max": float(
        MATRIX_X_TICKS[-1]
    ),

    "X_step": float(
        MATRIX_X_STEP
    ),

    "Y_min": float(
        MATRIX_Y_TICKS[0]
    ),

    "Y_max": float(
        MATRIX_Y_TICKS[-1]
    ),

    "Y_step": float(
        MATRIX_Y_TICKS[1]
        - MATRIX_Y_TICKS[0]
    ),

    "Maximum_bubble_area":
        MAX_BUBBLE_AREA,

    "Number_of_topics":
        len(matrix_data),

    "Label_adjustment":
        LABEL_ADJUSTMENT

}])

print("\n[Momentum-impact matrix settings]")

display(
    df_matrix_axis_settings
)


# ==================================================
# 18. Save numerical source data only
# ==================================================

# No figure files are saved.

matrix_data.to_csv(
    CITATION_DIR
    / "Fig_8a_Momentum_Impact_Source.csv",
    index=False,
    encoding="utf-8-sig"
)

representative_data.to_csv(
    CITATION_DIR
    / "Fig_8_Representative_Topics.csv",
    index=False,
    encoding="utf-8-sig"
)

profile_data.to_csv(
    CITATION_DIR
    / "Fig_8_Temporal_Profiles_Source.csv",
    index=False,
    encoding="utf-8-sig"
)

df_matrix_axis_settings.to_csv(
    CITATION_DIR
    / "Fig_8a_Axis_Settings.csv",
    index=False,
    encoding="utf-8-sig"
)

df_temporal_axis_settings.to_csv(
    CITATION_DIR
    / "Fig_8_Temporal_Axis_Settings.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# 19. Final validation
# ==================================================

assert len(
    df_momentum_impact
) == 77

assert len(
    df_topic_annual_impact
) == 1232

assert np.array_equal(

    df_topic_final[
        "Topic"
    ].to_numpy(),

    final_topics
)

assert len(generated_panels) == len(
    representative_data
)

if not df_temporal_axis_settings.empty:

    assert (
        df_temporal_axis_settings[
            "Right_Y_max"
        ].nunique()
        == 1
    )

    assert (
        df_temporal_axis_settings[
            "Number_of_Y_ticks"
        ].eq(N_YTICKS).all()
    )


# ==================================================
# 20. Final report
# ==================================================

print("\n" + "=" * 75)
print("FIG. 8 GENERATION COMPLETED")
print("=" * 75)

print("Fig. 8(a): 10 × 4 inches")
print("Fig. 8(b–e): 5 × 3 inches each")

print("\nResolution: 200 dpi")

print("\nCanvas dimensions:")
print("Fig. 8(a): 2000 × 800 px")
print("Fig. 8(b–e): 1000 × 600 px")

print("\nPlanned combined layout:")
print("10 × 10 inches")

print(
    f"\nMomentum-impact topics: "
    f"{len(matrix_data)}/77"
)

print(
    f"Representative panels generated: "
    f"{len(generated_panels)}/4"
)

print(
    f"Matrix label adjustment: "
    f"{LABEL_ADJUSTMENT}"
)

print(
    f"Shared temporal MNCI axis: "
    f"{SHARED_MNCI_TICKS[0]:.2f} "
    f"to {SHARED_MNCI_TICKS[-1]:.2f}"
)

print(
    f"Y-axis tick count: "
    f"{N_YTICKS}"
)

print("\n[Momentum-impact correlation]")

display(
    df_momentum_correlation.round(5)
)

print("\nOriginal citation metrics preserved.")
print("Original slope estimates preserved.")
print("Original topic assignments preserved.")

print("Exact axis boundaries applied.")
print("Dual Y-axis tick positions aligned.")
print("Shared temporal MNCI scale applied.")

print("\nNumerical source data saved.")
print("No model retraining.")
print("No figure files saved.")

if len(generated_panels) == 4:

    print("\nAll five Fig. 8 panels generated.")

    print(
        "\nALL PLANNED RESULT FIGURES "
        "HAVE BEEN COMPLETED."
    )

else:

    print(
        "\nSome representative categories "
        "were unavailable."
    )

    print(
        "Review the missing categories "
        "before finalizing Fig. 8."
    )

