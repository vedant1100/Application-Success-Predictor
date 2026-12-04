# Smartphone App Success Prediction

A supervised binary-classification project that estimates whether a Google Play Store app reached at least **1,000,000 installs**, using app characteristics.

> This dataset is a historical snapshot. The model predicts historical download-popularity labels, not guaranteed future success.

## 1. Dataset

Download the Google Play Store Apps CSV from:
https://www.kaggle.com/datasets/lava18/google-play-store-apps

Prepare separate training and test CSV files with no overlapping apps, for example:

```text
data/train.csv
data/test.csv
```

The script expects columns commonly found in this dataset, including `App`, `Installs`, `Category`, `Type`, `Price`, `Size`, `Content Rating`, `Genres`, and `Android Ver`.

## 2. Target definition and leakage prevention

- `success = 1`: installs are at least 1,000,000.
- `success = 0`: installs are below 1,000,000.
- `Installs` is used only to create the target.
- `Rating` and `Reviews` are deliberately excluded because they are post-launch popularity signals.
- `App` is excluded as an identifier.
- Predictors: Category, Type, Price, Size, Content Rating, Genres, Android Ver.

The install threshold is a project choice, not a universal definition of success. In the report, justify it and optionally test another threshold as a sensitivity analysis.

## 3. Setup

Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## 4. Run

From the project root, train and select a model using training data and cross-validation:

```bash
python src/train.py train --train-data data/googleplaystore.csv
```

Repeat training or tuning as needed. Do not use the test file to choose features or models.

To tune Random Forest during training:

```bash
python src/train.py train --train-data data/googleplaystore.csv --tune
```

After settling on a model, evaluate it on the test file once:

```bash
python src/train.py evaluate --test-data data/googleplaystore.csv
```

To enter an app's attributes interactively and get a prediction:

```bash
python src/train.py predict
```

Evaluation asks whether to save the classification report to `outputs/baseline_results.txt`.

## 5. Models

Training compares feature sets and these models using stratified 5-fold cross-validation:
1. Logistic Regression
2. Decision Tree
3. Random Forest

With `--tune`, it uses `RandomizedSearchCV` with stratified 5-fold cross-validation to tune a Random Forest. F1-score is used as the selection objective because class distribution may be imbalanced. The test data is used only by the separate evaluation command.

## 6. Evaluation

Report:
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC (where available)
- Confusion matrix
- ROC and precision-recall curves

Do not use accuracy alone. Explain false positives (model predicts popular, but app is below threshold) and false negatives (model misses an app that reached the threshold).

## 7. Outputs

The script creates an `outputs/` directory containing:
- `baseline_results.txt` (when saving is selected at the prompt)
- `final_test_results.csv`
- `feature_engineering_comparison.csv`
- `best_app_success_model.joblib`
- `model_metadata.json`
- `class_distribution.png`
- `success_by_category.png`
- `attribute_contribution.png`
- `best_model_confusion_matrix.png`
- `best_model_roc_curve.png`
- `best_model_precision_recall_curve.png`

## 8. Suggested experiments for the class report

1. **Baseline vs. optimized:** Compare default/baseline models with tuned Random Forest.
2. **Class imbalance:** Compare class-weighted and unweighted models; discuss precision/recall trade-offs.
3. **Threshold sensitivity:** Repeat with 500K, 1M, and 5M installs. The target definition changes the task.
4. **Feature ablation:** Remove one feature group at a time and compare cross-validation F1.
5. **Error analysis:** Inspect false positives and false negatives. Look for categories or app types where errors cluster.
6. **Generalization:** Use a time-based split if reliable app launch/update dates can be established. A random split estimates performance on similar records, not necessarily future apps.

## 9. Important limitations

- Install counts are bucketed/rounded in the source dataset and represent a snapshot.
- Some predictors (such as current Android requirement or current app size) may have been recorded after launch; they are not guaranteed to be known at launch.
- A historical association is not causal evidence: the model does not prove that changing an app's price or category will cause more installs.
- Do not present predictions as investment, business, or launch guarantees.

## 10. Suggested conclusion format

“Among the tested classifiers, [model] achieved the strongest held-out F1-score of [value]. Compared with the baseline, [optimization] changed precision from [x] to [y] and recall from [a] to [b]. The confusion matrix showed [error pattern]. The most influential input features were [features]. Results should be interpreted as classification of historical install popularity within this dataset, not as a guarantee of future app success.”
