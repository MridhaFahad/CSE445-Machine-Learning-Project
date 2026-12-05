# Dataset and preprocessing

## Dataset

The project uses the public Kaggle dataset named `baldness_dataset.csv`, cited in the research report:

https://www.kaggle.com/datasets/dari4510/baldness-risk-factor-dataset

The supplied CSV is included at `data/baldness_dataset.csv`.

According to the report, the dataset contains 10,000 records. It has an administrative identifier (`Id`), 11 predictive features after excluding that identifier, and the binary target `Baldness`.

### Predictive features

- Genetics
- Hormonal Changes
- Medical Conditions
- Medications & Treatments
- Nutritional Deficiencies
- Stress
- Age
- Poor Hair Care Habits
- Environmental Factors
- Smoking
- Weight Loss

`Age` is the only numerical predictive feature. The other ten predictive features are categorical. `Baldness` is the target variable.

## Preparation described in the report

The report describes the following preparation procedure:

1. Remove the administrative `Id` column from the predictive input.
2. Check for duplicate rows and remove duplicate rows.
3. Impute missing numerical values using the median. This applies to `Age`.
4. Impute missing categorical values using the mode.
5. Apply `StandardScaler` to numerical data.
6. Apply one-hot encoding to categorical data.
7. Split the data into training and testing sets using a 70:30 ratio: 7,000 training records and 3,000 testing records.
8. Use the same split for the ML, NLP, and LLM comparisons to support a more consistent comparison.
9. Apply data augmentation only to the training set; keep the test set unchanged for final evaluation.
10. For NLP and LLM pipelines, serialize the already split tabular rows into text. The report describes terse key-value and human-readable serialization approaches. The LLM experiments reuse the existing `X_train`, `X_test`, `y_train`, and `y_test` variables rather than creating another independent split.

The report states that the training split contains 2,551 class-0 and 4,449 class-1 samples, while the test split contains 1,094 class-0 and 1,906 class-1 samples.

## Dataset file profile

The included CSV has **10,000 rows and 13 columns**, including `Id` and `Baldness`. Its columns match the feature names described in the report. The file currently has no exact duplicate rows. Missing values are present in some categorical columns; the report's imputation procedure should be applied within the training pipeline, with imputation parameters fitted on training data only to avoid leakage.

## Important reproducibility note

This document describes the preprocessing method stated in the report. It does not claim that every notebook implements every step identically. Check each notebook's preprocessing cells before treating a run as an exact reproduction. In particular, fit imputers, scalers, and encoders on training data only, then apply the fitted transformations to validation/test data.
