# Diabetes Prediction ML Pipeline — IEEE Suez Canal University Competition (1st Place)

A machine learning classification pipeline built for the **IEEE Suez Canal University** competition open to students across the entire university, taking **1st place**. Using `diabetes.csv` (768 records across 8 clinical/demographic features and binary `Outcome`), the pipeline pairs targeted outlier filtering and **SMOTEENN** resampling with a 5-fold cross-validated **Random Forest** wrapped inside a **BaggingClassifier**.

## Competition Story

Organized by **IEEE Suez Canal University** for participants across the university, the challenge centered on building a high-accuracy machine learning model for diabetes prediction. Rather than relying on a single default classifier, the approach focused on cleaning extreme tail outliers, addressing class imbalance before splitting, tuning Random Forest hyperparameters via cross-validation, and ensembling those tuned trees with bagging—achieving **1st place** with **97.22% test accuracy** and **1.0000 recall**.

## Pipeline Steps & Why Each Technique Was Used

1. **Dataset Loading (`diabetes.csv`):**
   - Loads the dataset containing `Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`, and target `Outcome`.

2. **Outlier Filtering (`Pregnancies <= 12.5` and `BMI < 59`):**
   - Filters out extreme upper-tail rows (14 rows with `Pregnancies > 12.5` and 2 rows with `BMI >= 59`, leaving 752 rows prior to resampling).
   - **Why:** Extreme values can distort split thresholds and synthetic sample interpolation; keeping imputation/scaling lines commented out preserves the exact experiment that produced the winning scores.

3. **Class Imbalance & Noisy Boundary Cleaning (`SMOTEENN`):**
   - Applies `SMOTEENN` (`random_state=42`) to `X` and `y`, combining SMOTE oversampling with Edited Nearest Neighbors (ENN) cleaning. After resampling, the dataset contains **538** samples (**308** class `1` and **230** class `0`).
   - **Why:** Standard classifiers can under-predict the minority class or get pulled off-boundary by noisy neighbors; `SMOTEENN` balances classes while pruning ambiguous/noisy points near decision boundaries.

4. **Stratified Train/Test Split (`80/20`):**
   - Splits the resampled dataset using `train_test_split(..., test_size=0.2, random_state=42, stratify=y)` (430 training samples, 108 test samples).
   - **Why:** Preserves class proportions across training and evaluation sets and holds out unseen data for final metrics.

5. **Hyperparameter Tuning (`GridSearchCV` + `RandomForestClassifier`):**
   - Runs 5-fold cross-validation (`cv=5`, `scoring='accuracy'`, `n_jobs=-1`) over `n_estimators` (`[100, 200, 300]`), `max_depth` (`[5, 10, None]`), `min_samples_split` (`[2, 5, 10]`), `min_samples_leaf` (`[1, 2, 4]`), and `max_features` (`['sqrt', 'log2']`) with `class_weight='balanced'` and `random_state=42`.
   - **Why:** Tree ensembles capture non-linear feature interactions well without requiring feature scaling, and grid search selects regularization/depth settings that generalize across folds.

6. **Ensemble Variance Reduction (`BaggingClassifier`):**
   - Wraps `best_rf_model` inside a `BaggingClassifier` (`n_estimators=20`, `random_state=42`, `n_jobs=-1`).
   - **Why:** Bagging additional bootstrap estimators over the tuned Random Forest further reduces prediction variance and stabilizes decision boundaries on the test set.

## Evaluation Results

- **Train Accuracy:** `0.9977` (`0.9976744186046511`)
- **Test Accuracy:** `0.9722`
- **Precision:** `0.9538`
- **Recall:** `1.0000`
- **F1 Score:** `0.9764`
- **Post-SMOTEENN Class Counts:** `Outcome 1`: `308`, `Outcome 0`: `230`

### Confusion Matrix (Test Set, $n = 108$)

| Actual \ Predicted | Predicted `0` | Predicted `1` |
| :--- | :---: | :---: |
| **Actual `0`** | `43` (TN) | `3` (FP) |
| **Actual `1`** | `0` (FN) | `62` (TP) |

## Tech Stack & Dependencies

- **Data & Math:** `pandas`, `numpy`
- **Modeling & Evaluation:** `scikit-learn` (`train_test_split`, `GridSearchCV`, `RobustScaler`, `RandomForestClassifier`, `BaggingClassifier`, accuracy/precision/recall/F1/confusion matrix metrics)
- **Imbalanced Learning:** `imbalanced-learn` (`imblearn.combine.SMOTEENN`)

## Notes & Caveats

- Because `SMOTEENN` is applied before `train_test_split`, synthetic neighbors generated during resampling can share proximity with points that land in the test split—an important detail to note when interpreting high test metrics or comparing against un-resampled holdout splits.
- `RobustScaler` and zero-value replacement on `Insulin` and `SkinThickness` are present as commented-out experiments in the script.

## How to Run

1. Place `diabetes.csv` in the same directory as the script/notebook.
2. Install dependencies:
   ```bash
   pip install pandas numpy scikit-learn imbalanced-learn
