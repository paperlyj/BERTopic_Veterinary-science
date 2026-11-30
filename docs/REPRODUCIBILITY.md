# Reproducibility and release notes

## Evidence and validation scope

The release was prepared from the uploaded `KMJ_Topic.ipynb`. The original has **38 code cells**, saved figures/tables/logs, and one historical E3 encoding error. The cleaned notebook has **37 code cells** after integrating the successful recovery into its main embedding cell.

The original file identity and transformation provenance are recorded in [source_manifest.json](../provenance/source_manifest.json). [Reference outputs](../reference_outputs/) were extracted from saved notebook outputs. They are not regenerated analysis outputs, may be rounded or limited by the original display, and should not be treated as substitutes for the full document-level corpus or model artifacts.

Packaging validation is distinct from computational reproduction. No complete rerun of the 113,737-document GPU workflow was performed while preparing this release. Use [validate_release.py](../scripts/validate_release.py) to inspect package consistency and [check_environment.py](../scripts/check_environment.py) to inspect the intended local execution environment. Passing these checks does not establish equality of regenerated research results.

## Packaging changes

1. Personal Windows drive paths are replaced by [shared path configuration](../project_config.py). Both original path initialization sites are covered.
2. Runnable notebook outputs and execution counters are cleared. Aggregate historical results are retained separately with provenance.
3. The obsolete `tokenizer.prepare_for_model()` chunk encoder is replaced by the successful direct BERT token/mask construction from the original recovery cell.
4. The duplicate recovery cell is removed. Its special-token initialization, numerical encoding-equivalence check, and encoding implementation metadata are retained in the integrated workflow.
5. Installation guidance, input schema, journal list, environment checks, and documentation are added. Generated data and caches are excluded from Git by default.

The recovery integration retains non-overlapping 254-content-token chunks, raw chunk embeddings, content-token-weighted aggregation, and final document-level L2 normalization. E1 and E2 strategies, topic assignments, candidate configurations, trend calculations, and citation definitions are not intentionally changed by this packaging work.

The main Cell 16-A contains extra QC exports for document length, year, journal, and computing performance that were not reached in the historical failing execution. Their presence after a successful run is expected.

## Environment evidence

The source records:

| Component | Recorded value |
| --- | --- |
| Python | 3.13.12 |
| PyTorch | 2.7.1+cu128 |
| CUDA runtime | 12.8 |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU |
| BERTopic | 0.17.4 |
| umap-learn | 0.6.0 |
| hdbscan | 0.8.44 |

See [observed_environment.json](../environment/observed_environment.json). The supplied requirements preserve evidenced core versions but do not reconstruct a complete original `pip freeze`. Unpinned dependencies can change behavior. A new installation should record its own environment before execution.

The complete embedding stage requires CUDA and includes explicit device assertions. Running bibliometric cells on a CPU is possible, but this does not make the complete notebook a tested CPU workflow. The recorded 6-GB-class GPU configuration is evidence of one successful run, not a guaranteed hardware minimum. Host RAM, file sizes, driver compatibility, and library versions also affect execution.

## Required data and downloads

You must supply the original or equivalently exported Scopus CSV records. The package does not bundle the raw exports, abstract corpus, document-level datasets, embedding arrays, or trained models. The original run merged 25 CSV files, with a reported raw size of approximately 1.12 GB. Its processed bibliometric and topic CSV exports together exceeded 1.6 GB; additional model and cache files require further disk space.

The first model load can download `sentence-transformers/all-MiniLM-L6-v2`. Geography plotting uses Natural Earth; when the older GeoPandas bundled dataset is unavailable, the notebook reads the source's remote Natural Earth ZIP. These external files may be cached locally after download.

CSV filenames are sorted before merging. Document order affects generated identifiers and is checked against embedding/cache metadata. Changing an export, renaming files in a way that changes order, replacing the model weights, or updating software may require rebuilding dependent caches. Do not combine outputs from different corpus versions.

## Execution order and caches

Run the cleaned notebook top to bottom in a fresh kernel. Section labels such as “Cell 16-A” are research workflow labels, not notebook JSON indices. The source's saved execution counters were nonsequential because some cells were rerun and the kernel was restarted during development.

Primary candidate models use the selected E2 embedding and shared baseline UMAP coordinates. Seed stability analyses use seeds 42, 123, and 2026. Cache records include corpus/model checks in the places implemented by the source. Preserve those checks rather than bypassing them to load an incompatible cache.

Random seeds improve repeatability but do not guarantee identical clusters across all package versions, hardware, input orderings, or numerical implementations. Topic numbers are labels of a fitted solution, not stable scientific identifiers across arbitrary refits.

## Study-specific semantic labels and assertions

The semantic dictionary contains 77 labels associated with the study's selected model. The source checks the topic-ID set and counts, including 79,798 assigned and 33,939 unassigned documents. These guards intentionally remain in the packaged analysis.

The source records **“Pending domain-expert verification”** and flags nine topics for additional review. Their existence must not be represented as completed expert validation. A changed dataset or fitted solution needs renewed review of keywords, representative documents, labels, and figures, even if its total topic count happens to remain 77.

The hierarchical procedure permits singleton superordinate clusters. The recorded six-cluster solution includes two singletons. The label “superordinate cluster” therefore does not imply that every cluster combines multiple topics.

## Statistical interpretation

- `C_v` values depend on the implemented unigram/bigram reference corpus and window settings. They are comparison diagnostics, not a universal threshold of topic validity.
- Common-assigned-document ARI excludes documents unassigned in either compared run. Report the associated coverage when interpreting this conditional agreement.
- The three pairwise ARIs from three seeds are dependent comparisons. Their reported dispersion is descriptive, not a conventional confidence interval from independent replications.
- Trend slopes use annual proportions, not raw annual publication counts. The main denominator includes all topic-eligible documents for each year, including unassigned documents.
- BH-FDR correction controls the implemented family of topic trend tests. Conventional OLS is used; an autocorrelation-adjusted trend model is not added by the package.
- “Non-significant” does not establish the absence of change or prove stability.
- MNCI is relative to the study corpus's publication-year/document-type groups. It is not an official field-weighted metric.
- The citation series are publication-year cohorts evaluated at retrieval. The rolling mean pools documents across three years.

The full implementation and thresholds are described in [METHODS.md](METHODS.md).

## Figures, optional features, and reference tables

Figures are displayed and closed without saving image files. Redraw cells retain the study's chosen layouts. They can follow earlier diagnostic figures, so a complete execution can display more figures than the final manuscript contains.

Parquet export is optional; CSV remains available. `adjustText` availability can change label placement and the number of displayed topic labels without changing the underlying numerical analyses. Arial must be available locally to reproduce the intended font; otherwise Matplotlib may choose a replacement font.

Reference tables extracted from displayed outputs have the precision and coverage of those outputs. They should be cited as saved-output reference material, with [provenance](../provenance/source_manifest.json). For a computational reproduction, compare the newly generated numerical files and model diagnostics against the appropriate corpus and environment records.

## Repository integration

Add this directory as `34_journals/` in the existing repository. Keep any earlier analysis intact unless you separately decide to replace it. This package contains no newly assigned license, authorship list, manuscript DOI, or claim that repository publication has already occurred. Uploading or pushing to GitHub remains a separate user action.
