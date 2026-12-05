# From Tabular Data to Text: Comparing Machine Learning, BERT, and Lightweight LLMs for Baldness Prediction

Research code and supporting results for comparing traditional machine learning, NLP/transformer models, lightweight LLMs, and pretrained tabular foundation models for baldness prediction.

## Abstract

This study compares conventional machine learning, natural language processing (NLP), lightweight large language models (LLMs), and tabular foundation models for binary baldness classification. The primary Kaggle dataset contains 10,000 records and 11 predictors. Structured inputs are compared with serialized text and knowledge-augmented representations using a 70:30 train--test split. Among the main reported model comparisons, BERT achieves 99.03\% accuracy and 99.04\% weighted F1, compared with 98.70\% accuracy for TF-IDF with SVM and 98.25\% for TabICLv2. Feature ablation and SHAP identify strong dependence on genetics and hormonal changes. BERT achieves 82.41\% accuracy when separately trained and tested on a second dataset of 716 records. Dataset provenance, evaluation independence and inconsistent experimental outputs remain limitations; these results are exploratory and do not establish clinical validity.

## Dataset

The supplied `baldness_dataset.csv` is included in [`data/`](data/). The report describes 10,000 records, 11 predictive features after removing `Id`, and `Baldness` as the binary target. `Age` is numerical; the other ten predictors are categorical.

See [`data/DATASET_PREPARATION.md`](data/DATASET_PREPARATION.md) for the report-based dataset description and preprocessing steps. The report cites the public Kaggle source: https://www.kaggle.com/datasets/dari4510/baldness-risk-factor-dataset

## Experimental scope

The project archive contains code/notebooks and result artifacts for:
- Traditional machine-learning baseline comparisons and hyperparameter optimization.
- NLP baselines and BERT/transformer experiments using serialized tabular rows.
- Lightweight LLM experiments, including Qwen2.5-0.5B-Instruct and TinyLlama.
- Pretrained tabular model experiments, including iLTM, TabPFN, TabICL, and CARTE.
- Data augmentation, ablation studies, and explainability results.

The report's main abstract identifies BERT at 99.03% accuracy and 99.04% F1-score in its main comparison. Results from separate experiments and ablations are retained separately; do not combine scores across different experimental settings.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── CITATION.cff
├── docs/
│   └── ABSTRACT.md
├── data/
│   ├── baldness_dataset.csv
│   ├── DATASET.md
│   └── DATASET_PREPARATION.md
├── notebooks/
├── src/
└── results/
    ├── TABLE_CODE_AND_RESULT_MAP.csv
    ├── FIGURE_INDEX.csv
    ├── tables/
    ├── source_data/
    └── figures/
```

## Run the project

1. Clone this repository.
2. Install the dependencies needed by the specific notebook. `requirements.txt` is a starting point; some model notebooks require additional or version-specific packages.
3. Open the relevant notebook in Jupyter, Google Colab, or Kaggle.
4. Set the dataset path to `data/baldness_dataset.csv`.
5. Run the notebook cells in order.

Start with `notebooks/01_complete_ml_nlp_pipeline.ipynb` for the broad ML/NLP workflow. Use the model-specific notebooks for individual LLM and tabular foundation-model experiments.

Some experiments require GPU resources, model downloads, or access permissions for pretrained checkpoints.

## Results and traceability

- `results/tables/` contains CSV versions of the numbered tables in the research report.
- `results/source_data/` contains available original result exports converted to CSV.
- `results/figures/` contains supporting PNG figures.
- `results/TABLE_CODE_AND_RESULT_MAP.csv` maps report tables to available code and result artifacts.
- `results/FIGURE_INDEX.csv` indexes the figures.

The table-to-code map records cases where an exact original implementation was not identifiable in the supplied project archive. A table transcribed from the report is not necessarily an original raw experiment export.

## Reproducibility and limitations

- The reported metrics are preserved from the research materials; this repository does not claim that every experiment has been independently rerun.
- Check each notebook for its exact preprocessing, split, and evaluation implementation before reproducing a result.
- Avoid data leakage: fit imputation, scaling, and encoding steps on training data only; apply augmentation to training data only; keep test data untouched until final evaluation.
- High predictive performance on this dataset does not establish clinical validity or prove that any feature causes hair loss. This is an academic prediction study, not a medical diagnostic tool.


**##Acknowledgement:******
We would like to express our sincere gratitude to **Dr. Riasat Khan,** our instructor for the CSE 445: Machine Learning course at North South University, for his valuable guidance, continuous support, and encouragement throughout this course and project.
We run all the experiment on Kaggle and Colab T4 gpu.

## Contributors

- Mridha Fahad Hossain
- Md. Asif Iqbal Emon
- Nazmus Shakib



