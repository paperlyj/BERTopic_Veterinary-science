# Local Scopus inputs

Place the original Scopus CSV exports for this study here, preserving their
filenames and column names. The notebook merges files in sorted filename order.
Raw data are not included in this code package.

Use the complete original export fields when available. See
../input_columns.csv for required and supporting fields. Both Author Keywords
and Index Keywords are needed to reproduce the combined-keyword analysis.

To keep the CSV files elsewhere, set VET_RAW_DIR before starting the notebook.
This folder's CSV files are excluded from Git by the project .gitignore.
When using a browser upload rather than Git, upload only the release files;
the browser does not apply .gitignore rules to files you explicitly select.
