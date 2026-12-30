# Veterinary and animal science research across 34 journals, 2010–2025

This repository accompanies a study of publication trends, thematic structure and citation attention in a journal-defined Scopus corpus. The revision snapshot covers 117,449 articles and reviews. Of 113,737 eligible texts, M3 assigned 79,798 to 77 topics and left 33,939 unassigned. The six higher-level clusters summarize the assigned documents.

## Explore the results

- [Figure 6 at full resolution](figures/Figure_6.png) · [Topic labels and terms](results/topic_terms.csv) · [Cluster membership](results/clusters.csv)
- [All main and supplementary figures](figures/) · [CSV inventory and provenance](results/index.csv)
- [Embedding comparison](results/embedding_comparison.csv) · [Model selection](results/model_selection.csv) · [Random seeds](results/seed_results.csv)
- [Sensitivity analyses](results/S7_sensitivity.csv) · [Unassigned documents](results/S8_unassigned.csv) · [Stability](results/S9a_stability.csv) · [Coverage](results/S9b_consistency.csv)
- [Metadata](results/metadata.csv) · [Text lengths](results/S10_lengths.csv) · [Token coverage](results/S10_coverage.csv)
- [Topic diagnostics](results/S11_topics.csv) · [Nine flagged topics](results/S12a_review.csv) · [Illustrative DOI references](results/S12b_examples.csv)

## Check the public files

Run from the repository root with Python 3.13. The first command needs only the standard library. The second needs NumPy and Matplotlib and writes S4_redrawn.png in the current directory.

    python scripts/verify.py
    python scripts/plot_s4.py

The verification script checks the distributed snapshot. It does not fit models. The redraw uses rounded topic summaries and stored adjusted q values. Point positions and styling can differ from the archived image.

## Run the analysis with your own Scopus exports

1. Create a clean virtual environment. The recorded run used Python 3.13.12, PyTorch 2.7.1+cu128 and CUDA 12.8. Install a compatible CUDA build of PyTorch first, then run python -m pip install -r requirements.txt. The dependency list includes selected recorded versions and is only partially pinned. GPU cells require CUDA. Model weights and Natural Earth map data require downloads or a populated cache.
2. Use authorized Scopus CSV exports covering the [34 journals](docs/journals.csv), 2010–2025, English articles and reviews. Include full bibliographic, author, affiliation, citation, abstract and keyword fields, with original Scopus headers and EIDs. Place only the source CSV batches in a new folder named private_work/# Raw Data under the repository root. VET_WORKDIR can point to an alternative empty working directory containing that same input subfolder.
3. Run jupyter lab from the root. Open [analysis.ipynb](notebooks/analysis.ipynb) and execute sequentially in a fresh kernel. The cells share variables and write intermediate files under the working directory. Use a separate working directory per run because model caches can be replaced. Keep executed notebooks and generated document-level files private.
4. Review the [analysis guide](docs/workflow.md) before interpreting results. The notebook includes manuscript-specific checks that may stop when input counts or fitted topics differ. A new search can change indexing, citation counts and document order.

## Data availability and scope

The public package contains analysis code, selected aggregate results, example publication identifiers and figure images. Scopus exports, article text, individual assignments, fitted models and embedding arrays are excluded. Full replication requires the corresponding source records and computational environment. The portable notebook was syntax-checked without rerunning the full licensed-data and GPU workflow. The original query history and a complete environment lockfile are not included.
