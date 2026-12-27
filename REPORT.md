# Student Performance: Full Report

By Hrishita Babaria

This report has the full method and all the numbers for the project in the [README](README.md). Everything here comes from running `python eda.py` and `python train.py` on the Kaggle dataset "Students Performance in Exams" by spscientist (1,000 students).

## 1. The data
Each row is one student with 8 columns:

| Column | Values |
|---|---|
| gender | female, male |
| race/ethnicity | group A to group E |
| parental level of education | some high school, high school, some college, associate's degree, bachelor's degree, master's degree |
| lunch | standard, free/reduced |
| test preparation course | none, completed |
| math score, reading score, writing score | 0 to 100 |

The dataset has no missing values and all scores are between 0 and 100.

**Target.** The model predicts the average of the three subject scores (`average score`). A student **passes** if the average is at least 60. This pass mark is my choice, not something the dataset defines.

**Inputs.** Only the five background columns are used. The subject scores are not inputs, because the average is calculated from them. Using them would make the prediction trivially easy and would not answer the question of what affects performance.

## 2. Exploratory analysis
Charts are in `images/` (made by `eda.py`).

- **Score spread.** The average score has mean 67.8, standard deviation 14.3, median 68.3, and ranges from 9 to 100. The math score has a minimum of 0, which is unusual and may be a data entry issue. The code keeps those rows, so this is worth checking on the source data.
- **Subject correlation.** The three subject scores are strongly correlated (see `images/score_correlation.png`), which is why averaging them into one target is reasonable.
- **Average score by group** (`images/average_by_group.png`):

| Factor | Group | Mean average score |
|---|---|---|
| Gender | female / male | 69.6 / 65.8 |
| Lunch | standard / free-reduced | 70.8 / 62.2 |
| Test preparation | completed / none | 72.7 / 65.0 |
| Parental education | master's / bachelor's / associate's / some college / high school / some high school | 73.6 / 71.9 / 69.6 / 68.5 / 63.1 / 65.1 |
| Race/ethnicity | group E / D / C / B / A | 72.8 / 69.2 / 67.1 / 65.5 / 63.0 |

The groups differ, but they overlap a lot, so these gaps are averages and do not describe any one student.

## 3. Method
1. **Split.** 80% of students for training, 20% for testing (stratified on pass/fail, random seed 42).
2. **Preprocessing.** One-hot encoding of the five categorical inputs, then standardisation. The encoder ignores unseen categories, so the saved model does not crash on new values.
3. **Regression models.** Six models plus a simple baseline that always predicts the average. Each one is compared with 5-fold cross validation on the training part:
    - baseline (always predicts the average)
    - linear regression
    - ridge regression (alpha = 1.0)
    - PCA (keeping 95% of the variance) + ridge regression
    - random forest (300 trees, minimum 5 students per leaf)
    - gradient boosting
    - neural network (ANN): two hidden layers of 32 and 16 units, with early stopping. The target is also standardised for this model.
4. **Selection.** The model with the lowest cross-validated RMSE is chosen. The test set is only used to check the final choice, not to pick it.
5. **Classification.** Logistic regression for the chance of passing, evaluated with 5-fold stratified cross validation.
6. **Key indicators.** Permutation importance on the test set: each input is shuffled 30 times and the drop in test R² is recorded.
7. **Final model.** The best regressor and the classifier are refit on all 1,000 students and saved as `model.joblib`.

## 4. Results

### Regression
| Model | CV RMSE | CV R² | CV MAE | Test R² | Test RMSE | Test MAE |
|---|---|---|---|---|---|---|
| Ridge regression (chosen) | 12.58 | 0.224 | 10.14 | 0.194 | 12.46 | 10.18 |
| PCA + ridge regression | 12.58 | 0.224 | 10.14 | 0.194 | 12.46 | 10.18 |
| Linear regression | 12.58 | 0.224 | 10.14 | 0.194 | 12.46 | 10.18 |
| Gradient boosting | 13.27 | 0.137 | 10.59 | 0.130 | 12.94 | 10.37 |
| Neural network (ANN) | 13.29 | 0.135 | 10.61 | 0.151 | 12.78 | 10.29 |
| Random forest | 13.39 | 0.121 | 10.72 | 0.134 | 12.91 | 10.43 |
| Baseline (predict the average) | 14.35 | -0.010 | 11.43 | -0.001 | 13.88 | 11.28 |

The baseline always predicts the overall average. Its test R² is about 0, so the background factors add real predictive value: the chosen model's test RMSE is about 10% lower than the baseline's.

The three linear models give identical numbers. The PCA step keeps 95% of the variance, and the ridge penalty made no measurable difference, so these are effectively the same model on this data. The ANN and the tree models did not beat the linear models, which suggests the relationships in this data are mostly simple and additive.

### Pass / fail classifier
| Metric | Cross validation | Test set |
|---|---|---|
| ROC AUC | 0.749 | 0.667 |
| Accuracy | 0.746 | 0.675 |

The test-set figures are lower than cross validation. With 200 test students, a gap of this size can come from chance, so I would expect the true performance to be somewhere between the two.

### Key indicators
Drop in test R² when each input is shuffled (30 repeats, error bars in `images/feature_importance.png`):

| Rank | Input | Drop in R² |
|---|---|---|
| 1 | Lunch type | 0.186 |
| 2 | Test preparation course | 0.127 |
| 3 | Parental level of education | 0.068 |
| 4 | Race/ethnicity | 0.039 |
| 5 | Gender | 0.038 |

Lunch type and test preparation carry most of the predictive signal. Lunch type is commonly used as a rough sign of family income, so it likely reflects circumstances rather than something the school can change directly. Test preparation is the one factor that is clearly actionable.

## 4b. Statistical tests for group differences
`stats_tests.py` asks whether the gaps in average score between groups could be chance. It uses a one-way ANOVA for each factor, a Welch t-test for the two-group factors, and a Bonferroni correction for five tests (so the threshold is 0.01). Results are in `results/group_tests.csv`.

| Factor | F | p-value | Eta squared (share of score variation) |
|---|---|---|---|
| Lunch | 91.7 | < 0.001 | 8.4% |
| Test preparation course | 70.4 | < 0.001 | 6.6% |
| Parental level of education | 10.8 | < 0.001 | 5.1% |
| Race/ethnicity | 9.1 | < 0.001 | 3.5% |
| Gender | 17.4 | < 0.001 | 1.7% |

All five differences are statistically significant even after the correction. Significance only says the gaps are unlikely to be chance. The effect sizes show they are small: each factor alone explains between 2% and 8% of the variation in scores. The factors overlap (for example, lunch and test preparation are not independent of each other), so their shares cannot simply be added together.

## 4c. Robustness checks

**Tuning with nested cross validation** (`tuning.py`). The outer loop has 5 folds, and each held-out fold is never used for tuning. The inner loop (3 folds) picks the settings from the remaining data. Results:

| Model | Nested R² (mean ± SD) | Nested RMSE (mean ± SD) |
|---|---|---|
| Ridge regression | 0.213 ± 0.047 | 12.60 ± 0.51 |
| Gradient boosting | 0.209 ± 0.049 | 12.64 ± 0.52 |
| Random forest | 0.172 ± 0.045 | 12.93 ± 0.60 |

Ridge regression picked the penalty 100 in all five folds, which is inside the search range. Gradient boosting picked the shallowest trees (depth 1) in every fold, which is the edge of its range, so a wider search might improve it. Tuning does not beat the simple linear model, which suggests the relationships in this data are mostly linear.

**Bootstrap confidence intervals** (`uncertainty.py`, 1,000 resamples of the 200 test students, 95% range):

| Metric | Estimate | 95% range |
|---|---|---|
| Regression R² | 0.194 | 0.084 to 0.272 |
| Regression MAE (points) | 10.18 | 9.14 to 11.20 |
| Classifier ROC AUC | 0.667 | 0.582 to 0.739 |
| Classifier accuracy | 0.675 | 0.610 to 0.735 |

The ranges are wide. A test set of 200 students cannot pin the numbers down tightly, so the single values above should be read as rough.

**Ablation without gender and race/ethnicity** (`ablation.py`):

| Inputs | Test R² | Test RMSE | Test MAE |
|---|---|---|---|
| All five inputs | 0.194 | 12.46 | 10.18 |
| Without gender and race/ethnicity | 0.146 | 12.82 | 10.40 |

Removing these two inputs lowers R² by about 0.05 and raises error slightly. They help a little, but the model does not depend on them. Whether to use them is a fairness decision, not only an accuracy one.

## 5. Fairness check
`fairness.py` measures the best regressor's errors for each group, using only the 200 test students (`results/fairness_by_group.csv`).

| Factor | Group | Students | Mean error (predicted minus actual) | MAE |
|---|---|---|---|---|
| Gender | female / male | 99 / 101 | -0.97 / -0.89 | 8.9 / 11.4 |
| Lunch | standard / free-reduced | 124 / 76 | -0.82 / -1.11 | 10.0 / 10.5 |
| Test preparation | completed / none | 78 / 122 | +0.36 / -1.76 | 11.3 / 9.5 |
| Race/ethnicity | largest gap: group D | 56 | -2.46 | 10.0 |
| Parental education | largest gap: some college | 42 | -4.32 | 8.4 |

What this shows:

- **Average error is near zero for most groups**, so the model does not systematically over- or under-predict for any large group.
- **Typical error differs.** For gender, the model is noticeably less accurate for men (MAE 11.4) than for women (8.9), even though the average error is similar.
- **Small groups are unreliable.** Group A has 16 students and the master's degree group has 3. Their error figures could change completely with other students.
- **Race and gender are model inputs.** Section 4c tests what happens when they are removed.

The pass rates in the table use the predicted average against the pass mark, not the classifier. They run higher than the real rates, so the classifier is the better tool for pass predictions.

## 6. Limits
- **Low explanatory power.** The best model has R² around 0.2. Background information explains only a small part of the variation in scores. Effort, teaching, sleep and many other factors are not in the data.
- **Association, not cause.** These are patterns across 1,000 students. They do not show that giving a student a test preparation course would raise their score.
- **Unknown origin.** The Kaggle page does not say how or where the data was collected, and its license is listed as unknown. The results describe this dataset, not any particular school.
- **Zero scores.** Some students have scores of 0 (for example, math minimum 0). These are kept, and they pull averages down. Removing them would change the numbers.
- **Pass mark.** The pass mark of 60 is an assumption. The classifier results change if a different mark is used.

## 7. Possible next steps
- Test the models with a different pass mark and check whether the key indicators stay the same.
- Try a rank-based or group-level model, since the group effects are the main signal.
- Collect data with more inputs (study hours, attendance) to see whether R² improves.
