# Methods represented by the notebook

This document describes the implementation in [KMJ_Topic.ipynb](../notebooks/KMJ_Topic.ipynb). It is a code-oriented methods guide, not an independent reanalysis or a replacement for the manuscript. Historical numerical results are available under [reference_outputs/](../reference_outputs/); their provenance is recorded in [source_manifest.json](../provenance/source_manifest.json).

## 1. Data collection and preprocessing

The study uses an explicit [allowlist of 34 journal titles](../data/selected_journals.csv), publication years **2010–2025**, English-language records, and document types **Article** and **Review**. The researcher reported a Scopus retrieval date of **2026-11-30** in project correspondence. The notebook itself does not independently verify that date or establish a journal-quartile selection rule.

Scopus CSV exports are merged in sorted filename order. Journal titles are standardized before inclusion filtering. Duplicate identification uses the notebook's EID, DOI, and normalized title/year/journal checks. The recorded run began with 293,392 merged records, retained 124,764 eligible records, and yielded **117,449 deduplicated bibliometric documents**.

Text preparation combines title and abstract for embedding. The topic corpus requires at least **three title words** and **20 abstract words**, leaving **113,737 topic-eligible documents**. Bibliometric and topic-modeling corpora are kept distinct. Document identifiers and row order provide the linkage between metadata, text, embeddings, and assignments. See notebook Cells 1–7.

## 2. Bibliometric analyses

### Publication, citation, and geography

Journal and annual statistics describe the bibliometric corpus. Citation values are the cumulative counts in the Scopus export at retrieval.

Affiliation parsing identifies unique countries per document. Full counting credits each participating country once per document; fractional counting assigns each country `1 / number of unique countries`. International collaboration is based on documents with more than one identified country. The analysis retains diagnostics for missing or unmatched country information. See Cells 8–11.

### Keywords and networks

Author Keywords and Index Keywords are combined, standardized, and harmonized through the notebook's explicit exclusion and synonym rules. A normalized keyword is counted at most once in each document. Overall and period-specific frequency tables use the intervals **2010–2014**, **2015–2019**, and **2020–2025**. See Cells 12, 12-1, 12-2, and 13.

The international network uses the top 20 countries and up to 80 edges. The keyword network uses the top 40 keywords, a minimum co-occurrence count of 80, and up to 120 edges. The edge-selection procedure preserves a maximum spanning forest before adding stronger remaining edges. Weighted Louvain communities use seed 42 and resolution 1.0. Layout distances are derived from edge strength.

Degree, closeness, betweenness, and eigenvector centralities are calculated on the selected networks using the unweighted definitions implemented in Cell 15. Consequently, centrality values describe the retained network, rather than every possible edge in the full corpus. See Cells 14-A, 14-B, and 15.

## 3. Stage I: embedding-strategy comparison

All strategies use `sentence-transformers/all-MiniLM-L6-v2` and yield **384-dimensional, float32, L2-normalized document vectors**:

| Strategy | Implementation |
| --- | --- |
| E1: MiniLM-256 | Conventional input truncation at 256 tokens |
| E2: MiniLM-512 | Extended input limit of 512 tokens, checked against the model's positional capacity |
| E3: MiniLM-Chunked | Non-overlapping 254-content-token chunks plus two special tokens; content-token-weighted mean of raw chunk embeddings, followed by document-level L2 normalization |

The E3 implementation constructs BERT input IDs and masks directly. This integrates the successful historical recovery from the uploaded notebook into the main embedding cell. It avoids decoding and retokenizing chunks and verifies agreement with standard encoding on a small input check.

Recorded mean content-token coverage was approximately **65.87%**, **97.47%**, and **100%** for E1, E2, and E3, respectively. E2 was selected as the study's coverage/stability compromise; it was not the best strategy on every individual metric.

Embedding evaluation uses UMAP with 15 neighbors, five components, cosine distance, and `min_dist=0`; HDBSCAN uses Euclidean distance, EOM selection, `min_cluster_size=300`, and `min_samples=10`. The vectorizer uses unigrams/bigrams, `min_df=5`, `max_df=0.95`, and the supplied stopword set. Class-based TF-IDF reduces frequent words. Stability is evaluated with seeds **42, 123, and 2026**. See Cells 16, 16-A, 16-B, and its diagnostics.

## 4. Stage II: BERTopic-configuration comparison

Eight configurations use the selected E2 embeddings and vary HDBSCAN's minimum cluster size:

| Model | Minimum cluster size |
| --- | ---: |
| M1 | 100 |
| M2 | 200 |
| M3 | 300 |
| M4 | 500 |
| M5 | 750 |
| M6 | 1000 |
| M7 | 1500 |
| M8 | 2000 |

The primary comparison reuses the fitted baseline UMAP representation so changes in the candidate configurations do not arise from separately refitted primary projections. M3 reuses the E2 baseline model. Stability analysis evaluates the specified random seeds separately.

Diagnostics include topic count, `C_v` coherence, top-word diversity, noise fraction, sampled silhouette, topic-size coefficient of variation, cosine similarity of topic centroids, stability ARI, and largest-topic share. The coherence implementation constructs an ordered reference sequence containing unigrams and adjacent bigrams and uses a window of 110. These values should be compared within the implemented evaluation, rather than against an assumed universal coherence threshold.

Silhouette evaluation uses a common sample initially drawn from 5,000 documents and excludes unassigned observations for each model; a common-assigned-document comparison is also retained. ARI is reported both for all documents and for documents assigned in both runs. Common-assigned ARI is conditional on that subset and should be interpreted with its coverage. The three pairwise seed comparisons do not provide independent confidence-interval replicates.

The selected **M3** model has **77 topics**, **79,798 assigned documents**, and **33,939 unassigned documents**. Original noise assignments are preserved. Candidate selection is a documented study choice across multiple metrics, not an assertion of a uniquely optimal solution. See Cells 17–19.

## 5. Topic identification and semantic structure

Topic characterization combines the top representative terms with five centroid-nearest documents per topic. The semantic labels are supplied explicitly for this fitted model's topic IDs. Source metadata records **pending domain-expert verification**, with nine topics flagged for further review. See Cells 20-A and 20-B.

Semantic relationships use L2-normalized mean document-embedding centroids. Hierarchical clustering applies **average linkage to cosine distances**, evaluating cluster counts 2–12 by silhouette. The final structural constraint allows singleton clusters (`MIN_TOPICS_PER_CLUSTER=1`). The recorded selected solution contains **six superordinate clusters**, with **15, 36, 12, 12, 1, and 1 topics**. Its silhouette is approximately **0.2380** and cophenetic correlation **0.7263**.

Inter-topic mapping uses metric multidimensional scaling of the centroid distance matrix, with seed 42. Projection stress and distance correspondence are recorded. The two-dimensional map is a representation of the higher-dimensional relationships, not an exact preservation of every distance. The cosine-similarity heatmap uses the hierarchical leaf order. See Cells 21-A, 21-B, and the redraw cells.

## 6. Temporal evolution and Hot/Cold topics

Annual topic counts include explicit zeros for absent topic-year combinations. The primary topic proportion divides a topic's annual count by **all topic-eligible documents in that year**, including unassigned documents. An assigned-document denominator is evaluated as a sensitivity analysis.

Ordinary least squares estimates the slope of annual percentage share against publication year. Slope units are **percentage points per year**. The notebook records slope standard errors, 95% confidence intervals, R², and p-values. Benjamini–Hochberg correction is applied across the 77 topics separately for each period and denominator.

- **Hot:** positive slope and adjusted `q < 0.05`.
- **Cold:** negative slope and adjusted `q < 0.05`.
- **Non-significant:** all remaining topics; this label does not establish temporal stability.

The periods are **2010–2025** and **2016–2025**. Spearman trend analysis provides an additional sensitivity check. The recorded classifications were 18 Hot / 30 Cold / 29 non-significant for the full period and 12 Hot / 24 Cold / 41 non-significant for the recent period. The implementation uses conventional OLS inference; it does not add an autocorrelation-adjusted trend model. See Cells 22-A and 22-B.

## 7. Citation impact and research momentum

The normalization reference is the full **117,449-document bibliometric corpus**, including documents not eligible for topic modeling and documents unassigned by HDBSCAN. For each valid observation:

```text
NCI = document citations / mean citations of its publication-year × document-type group
MNCI = mean NCI of valid documents belonging to the relevant topic and analysis period
```

Missing, negative, or nonfinite citation counts are excluded from citation calculations; missing values are not converted to zero. Genuine zero citations remain valid. Groups with zero reference means have unavailable NCI. MNCI is normalized to this study's corpus, not to a database-wide field benchmark.

The momentum–impact matrix combines the **2016–2025 topic-share slope** with the topic's **2016–2025 MNCI**. Geometric impact categories use MNCI 1 as the reference; being above or below 1 is a descriptive comparison, not a significance test. Hot/Cold status retains the trend analysis's BH-adjusted classification.

Representative topics require at least 100 valid NCI observations in the recent period, at least 90% NCI coverage, at least ten reliable annual observations, and a significant Hot/Cold trend. Eligible topics are ordered by absolute slope, distance from the impact reference, valid-document count, and topic ID. One topic is selected from each eligible Hot/Cold × High/Low category. The recorded representatives are T1, T4, T2, and T5.

Annual display requires at least ten valid NCI observations and 90% coverage. Three-year rolling MNCI pools document-level NCI sums and valid-document counts across the trailing window; it is not the unweighted average of three annual means. Rolling display requires a full three-year window, at least 30 valid observations, and 90% coverage.

Temporal citation profiles group papers by **publication year** and use cumulative citations at retrieval. They do not measure citations received in each calendar year. Fractional handling of ties supports supplementary top-10%-cited metrics. The recorded momentum–impact Spearman association across topics is **0.07774**, with **p=0.50158**. See Cells 23-A and 23-B.
