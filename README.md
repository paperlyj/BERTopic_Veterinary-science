# Veterinary Science: 34-Journal Bibliometric and BERTopic Analysis

Code and reference results for a bibliometric and BERTopic study of **34 selected journals, 2010–2025**. The workflow compares three embedding strategies, evaluates eight BERTopic configurations, characterizes the selected topics, and integrates temporal research trends with normalized citation impact.

This directory is intended to be added as `34_journals/` inside the existing [`paperlyj/BERTopic_Veterinary-science`](https://github.com/paperlyj/BERTopic_Veterinary-science) repository. It is self-contained and does not require replacing the earlier analysis at the repository root.

## What this release contains

- A cleaned, portable [Jupyter notebook](notebooks/KMJ_Topic.ipynb) and a [Python companion](scripts/KMJ_Topic.py).
- Installation requirements, environment checks, shared path configuration, and a release validation script.
- The explicit [journal list](data/selected_journals.csv) and [input-column schema](data/input_columns.csv).
- [Aggregate reference outputs](reference_outputs/) extracted from the uploaded notebook's saved outputs, with provenance.
- [Methods](docs/METHODS.md), [reproducibility notes](docs/REPRODUCIBILITY.md), and [Korean upload instructions](docs/GITHUB_UPLOAD_KO.md).

The source notebook's outputs were cleared from the runnable copy. The obsolete E3 recovery cell was integrated into the main embedding cell, leaving **37 code cells**. Raw Scopus exports, document-level text, fitted models, and embedding arrays are not bundled. Figures are displayed during notebook execution; **figure-file saving is disabled**.

> **Validation scope:** this package was prepared from the supplied notebook and its saved outputs. The full 113,737-document GPU analysis was not rerun during packaging. Reference tables are extracted historical results, not newly computed results, and retain only the precision available in the original display. See [provenance](provenance/source_manifest.json).

## Study snapshot

| Item | Recorded result |
| --- | ---: |
| Selected journals | 34 |
| Publication years | 2010–2025 |
| Initial merged records | 293,392 |
| Records after eligibility filtering | 124,764 |
| Deduplicated bibliometric documents | 117,449 |
| Topic-modeling documents | 113,737 |
| Selected embedding | MiniLM-512 / E2 |
| Selected configuration | M3: `min_cluster_size=300` |
| Research topics, excluding noise | 77 |
| Assigned documents | 79,798 |
| Unassigned documents | 33,939 |
| Selected superordinate clusters | 6 |

The reported Scopus retrieval date is **30 November 2026**, supplied by the researcher in project correspondence; it is not a timestamp recovered from the notebook. Journal inclusion follows the explicit 34-title list. A quartile-based selection rule has not been independently established by this package. Counts and model results above are supported by the source notebook's Cells 7, 19, and 21-A and the [reference outputs](reference_outputs/).

## Installation

The recorded run used Windows, Python **3.13.12**, an NVIDIA GeForce RTX 4050 Laptop GPU, PyTorch **2.7.1+cu128**, BERTopic **0.17.4**, umap-learn **0.6.0**, and hdbscan **0.8.44**. Only versions evidenced by the source are pinned; this is **not a complete environment lock**. See [observed environment](environment/observed_environment.json).

From the `34_journals` directory:

```bash
conda create -n vet-topic python=3.13
conda activate vet-topic

python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
python -m ipykernel install --user --name vet-topic --display-name "Python (vet-topic)"
```

Install the CUDA-enabled PyTorch build **before** the general requirements. The command follows the official [PyTorch 2.7.1 installation instructions](https://pytorch.org/get-started/previous-versions/#v271). The complete embedding workflow requires an NVIDIA GPU visible to this Python environment. The original code explicitly checks CUDA; a CPU-only PyTorch installation is insufficient for the complete notebook.

Optional packages are listed separately:

```bash
python -m pip install -r requirements-optional.txt
```

Optional Parquet and label-adjustment features do not define the fitted model. In the recorded run, unavailable PyArrow caused CSV fallback, and unavailable `adjustText` limited Fig. 8 labels to representative topics.

## Input files and paths

Place your Scopus CSV exports in:

```text
34_journals/
  data/
    raw/
      your_scopus_export_01.csv
      your_scopus_export_02.csv
```

Exports must contain the fields required by [data/input_columns.csv](data/input_columns.csv). Use the Scopus CSV format, including bibliographic fields, abstracts, author/index keywords, affiliations, and citation counts. The loader reads UTF-8-compatible CSV files as strings and merges them in sorted filename order. Preserve the original export set and ordering for study reproduction.

Default generated files go under `outputs/`. [project_config.py](project_config.py) supports these environment overrides:

| Variable | Purpose |
| --- | --- |
| `VET_PROJECT_ROOT` | Override the project root |
| `VET_RAW_DIR` | Override the input CSV directory |
| `VET_OUTPUT_DIR` | Override the generated-output directory |

Relative overrides resolve against the project root. For example, in PowerShell:

```powershell
$env:VET_RAW_DIR = "D:\vet_scopus"
$env:VET_OUTPUT_DIR = "D:\vet_outputs"
```

A short output path is useful on Windows because the workflow creates nested model and analysis directories. Raw exports, generated outputs, and caches are excluded by `.gitignore`.

## Run the analysis

Check the environment and input data first:

```bash
python scripts/check_environment.py --check-data
```

For a bibliometric-only environment check, which does not require running the embedding analysis:

```bash
python scripts/check_environment.py --bibliometric-only --check-data
```

An optional JSON report can be written with `--output`:

```bash
python scripts/check_environment.py --check-data --output outputs/environment_check.json
```

Launch Jupyter from this directory:

```bash
python -m jupyter lab
```

Open **`notebooks/KMJ_Topic.ipynb`**, select **Python (vet-topic)**, and run the notebook **from top to bottom in a fresh kernel**. The notebook is the preferred execution interface. The `.py` companion follows the same analysis order and is useful for inspection and scripting; it is not a collection of independent cell-level entry points.

The first run needs access to the Sentence Transformers model files and, where not already cached, the Natural Earth geography data. The workflow writes substantial CSV, embedding, and model artifacts and can take considerable time. It reuses compatible caches where the original code validates dataset and model metadata.

### Analysis order

| Notebook section | Purpose |
| --- | --- |
| Cells 1–7 | Merge, filter, deduplicate, clean text, construct and export corpora |
| Cells 8–15, including keyword refinements and network subcells | Journal/annual/country/keyword statistics and network analysis |
| Cells 16, 16-A, 16-B and diagnostics | Generate E1–E3 and evaluate embedding strategies |
| Cells 17–19, including plotting subcells | Construct/evaluate M1–M8 and select M3 |
| Cells 20-A–20-B | Extract representatives and apply the study's semantic topic labels |
| Cells 21-A–21-B and redraw subcells | Hierarchical clustering, topic distribution, MDS, and similarity |
| Cells 22-A–22-B | Temporal topic trends and Hot/Cold classification |
| Cells 23-A–23-B | Citation impact, momentum–impact integration, and representative trajectories |

The section names are retained from the research notebook; they are not the physical JSON cell indices.

## Interpreting the results

The final study model preserves its original HDBSCAN noise assignments. Annual topic proportions use **all topic-eligible documents in the relevant year**, including unassigned documents, as the main denominator. Assigned-only proportions are a sensitivity analysis. Hot/Cold labels are based on the sign of the OLS slope and **BH-adjusted q < 0.05**, separately for 2010–2025 and 2016–2025.

Citation normalization uses the bibliometric corpus as the reference: citations divided by the mean for the corresponding **publication year × document type** group. MNCI is the topic-level mean of those normalized values. It is corpus-normalized impact, not a database-provided field-normalized citation metric. The temporal citation panels describe publication-year cohorts using citation counts available at retrieval, not citations received during each plotted calendar year.

The semantic label dictionary is tied to the selected 77-topic study model. Source metadata marks domain-expert verification as pending and flags nine topics for additional review. Different inputs or software behavior can change topic identities; reusing the dictionary on changed topics requires review. The source's explicit study-count assertions remain in place to prevent silently treating a different model as the reported one.

## Release checks and data provenance

```bash
python scripts/validate_release.py
```

The release checks inspect packaging and source consistency; they do not replace a full computational reproduction. See [reproducibility notes](docs/REPRODUCIBILITY.md) for the historical recovery fix, remaining assumptions, and limits of the saved-output evidence.

Before uploading a notebook after running it locally, clear its new execution outputs:

```bash
python scripts/strip_notebook_outputs.py
```

The script preserves analysis source and removes displayed records, figures, execution counts, and widget state from the upload copy.

The researcher's planned repository is the existing repository linked above. This package does not define a new license, manuscript DOI, or author list. Retain repository-level attribution and licensing decisions separately, and add a formal paper citation when the bibliographic record is finalized.
