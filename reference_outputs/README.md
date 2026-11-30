# Recorded aggregate outputs

These CSV files were extracted from the saved HTML table displays in the supplied
KMJ_Topic.ipynb. They are reference results of the researcher's recorded execution,
not results produced by a new execution of this packaged release.

Only selected aggregate tables are included. Raw Scopus records, titles/abstracts,
document-level assignments, large embeddings, model files and figure images are
not included. Some columns contain manually proposed topic labels or keywords.

Numeric precision is limited to the values visible in the stored tables. These
files are not substitutes for the full-precision CSV exports from the original
analysis directory. Do not reconstruct hidden precision from rounded values.

Source notebook cell/output indices and HTML hashes are recorded in
../provenance/reference_tables_manifest.json. The 77-topic label table and review
flags are model-specific; expert verification is recorded as pending in the source.

Files:
- embedding_comparison.csv (3 rows)
- candidate_model_summary.csv (8 rows)
- candidate_evaluation.csv (8 rows)
- candidate_stability.csv (8 rows)
- topic_assignment_by_year.csv (16 rows)
- topic_assignment_by_journal.csv (34 rows)
- table4_topic_labels.csv (77 rows)
- topic_label_review.csv (9 rows)
- hierarchical_candidates.csv (11 rows)
- hierarchical_clusters.csv (6 rows)
- trend_counts.csv (2 rows)
- citation_baseline.csv (32 rows)
- citation_normalization_validation.csv (32 rows)
- citation_top10_reference.csv (32 rows)
- citation_impact_summary.csv (2 rows)
- momentum_impact_counts.csv (6 rows)
- momentum_impact_correlation.csv (1 rows)
- representative_topics.csv (4 rows)
- representative_temporal_profiles.csv (64 rows)
