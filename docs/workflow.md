# Analysis guide

## Workflow

- Initial cells import the CSV batches, harmonize journals, filter and deduplicate records, evaluate text eligibility and summarize bibliometric, geographic and keyword patterns.
- Embedding cells compare MiniLM input limits of 256 and 512 tokens (254 and 510 content tokens) with chunked input. Cell 16-A computes E2. The following cell runs the working E3 implementation. The failed earlier E3 attempt was removed.
- Model comparison, seed analysis and topic characterization follow. The selected solution uses MiniLM-512 and M3 with seed 42. Seed comparisons also use 123 and 2026. Similarity among commonly assigned documents must be interpreted with coverage.
- Topic IDs and author-supplied labels refer to the original fitted solution. Check correspondence before applying labels to a new fit. The nine flags describe an exploratory review. Centroid proximity and lexical coverage provide internal diagnostics. No independent ratings or inter-rater reliability estimates were obtained. The unused sampling exercise was omitted.
- Cells 24–28 examine journal composition, unassigned documents, denominator choice, metadata and token coverage, and topic interpretation. Trends use all eligible documents in each year by default. The assigned-only analysis changes this denominator. Citation normalization uses the bibliometric corpus by publication year and document type.

## Reading the snapshot

The CSV inventory points to the original notebook's zero-based cell and HTML table positions. Source cell IDs in the portable notebook retain those numbers. Plus signs indicate combined tables. Display precision, thousands separators and placeholders are retained. Some outputs contain only selected rows. S7 includes the assigned-only comparison. S12b omits article titles and retains publication identifiers. The archived figures come from the manuscript (1–8), supplementary document (S1–S3) and notebook (S4, without panel letters). Manuscript layout and annotations may require manual assembly.

The checksum manifest covers the original distributed analysis, scripts, figures and CSV files. Regenerate it after intentional changes to those files.
