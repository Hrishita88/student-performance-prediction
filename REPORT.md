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
3. **Regression models.** Six models, each compared with 5-fold cross validation on the training part:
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

## 5. Limits
- **Low explanatory power.** The best model has R² around 0.2. Background information explains only a small part of the variation in scores. Effort, teaching, sleep and many other factors are not in the data.
- **Association, not cause.** These are patterns across 1,000 students. They do not show that giving a student a test preparation course would raise their score.
- **Unknown origin.** The Kaggle page does not say how or where the data was collected, and its license is listed as unknown. The results describe this dataset, not any particular school.
- **Zero scores.** Some students have scores of 0 (for example, math minimum 0). These are kept, and they pull averages down. Removing them would change the numbers.
- **Pass mark.** The pass mark of 60 is an assumption. The classifier results change if a different mark is used.

## 6. Possible next steps
- Test the models with a different pass mark and check whether the key indicators stay the same.
- Try a rank-based or group-level model, since the group effects are the main signal.
- Collect data with more inputs (study hours, attendance) to see whether R² improves.
