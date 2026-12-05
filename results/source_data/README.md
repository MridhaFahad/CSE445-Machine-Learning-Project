# Supplemental original result exports

These CSVs were converted from original Excel/CSV artifacts in the supplied archive. They are retained as source artifacts for comparison and traceability.

Important: not every source workbook agrees with the corresponding values printed in the PDF report. In particular:
- `table_04_nlp_baseline_source.csv` differs from the report on at least the FastText row.
- The Qwen/TinyLlama result workbooks and `foundation_models_results.csv` also contain values that differ from report Tables 5, 7, and 11. Those mismatching files were not copied here as if they were the report's table data.
- `table_02_machine_learning_default_source.csv`, `table_03_machine_learning_tuned_source.csv`, `table_06_nlp_tuning_source.csv`, and the CatBoost augmentation CSV were selected as supporting sources for their corresponding tables.
- `bert_external_metrics.csv`, `bert_external_classification_report.csv`, and `bert_external_confusion_matrix.csv` were exported from `BERT_New_HairFall_Metrics.xlsx` for the external dataset comparison.

For the report's authoritative printed values, use `../tables/table_XX.csv`.
