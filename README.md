# Machine Learning Model Application on Student Performance

By Hrishita Babaria

![tests](https://github.com/Hrishita88/student-performance-prediction/actions/workflows/tests.yml/badge.svg)

**Live app:** [student-scores-ml.streamlit.app](https://student-scores-ml.streamlit.app)

![Live app](images/app_screenshot_cropped.png)

This project looks at how a student's background affects their exam results, using the Kaggle dataset "Students Performance in Exams". It follows the full machine learning process: loading and cleaning the data, exploring it, training and comparing several models, picking the best one, and serving it in a Streamlit app. Models include linear regression, PCA, random forest, gradient boosting and a neural network (ANN). A logistic regression gives the chance of passing.

**Research question:** how much do a student's background factors (gender, race/ethnicity, parental education, lunch type and test preparation) explain their average exam score, and which of them matter most?

**Summary:** the models predict a student's average score (math, reading and writing) from those background factors. The subject scores are not used as inputs, because the average is made from them. The best model explains about 20% of the variation in scores, and it beats a baseline that always predicts the average.

## What it does
1. Loads the CSV, checks the columns, drops rows with missing values and checks that scores are between 0 and 100.
2. Makes the target: the average of the three scores. A student passes if the average is at least 60.
3. Splits the data into train (80%) and test (20%).
4. Compares 6 regression models and a simple baseline with 5-fold cross validation, then checks them on the test part.
5. Trains a logistic regression for the chance of passing (with ROC AUC and accuracy).
6. Finds the key indicators with permutation importance: how much the test R² drops when one input is shuffled.
7. Refits the best model on all the data and saves it as `model.joblib`.

## Results
Results on the 1,000-student Kaggle dataset (80/20 train/test split, 5-fold cross validation on the training part). RMSE is in points on the 0-100 scale.

| Model | CV RMSE | CV R² | Test R² | Test RMSE |
|---|---|---|---|---|
| Ridge regression (best, saved) | 12.58 | 0.224 | 0.194 | 12.46 |
| PCA + ridge regression | 12.58 | 0.224 | 0.194 | 12.46 |
| Linear regression | 12.58 | 0.224 | 0.194 | 12.46 |
| Gradient boosting | 13.27 | 0.137 | 0.130 | 12.94 |
| Neural network (ANN) | 13.29 | 0.135 | 0.151 | 12.78 |
| Random forest | 13.39 | 0.121 | 0.134 | 12.91 |
| Baseline (predict the average) | 14.35 | -0.010 | -0.001 | 13.88 |

The three linear models give identical scores, so the best model is simply the first one in the sort order. The more complex models (ANN, random forest, gradient boosting) did not beat the linear models on this data. The baseline row shows that the background factors add real predictive value: the best model's test RMSE (12.46) is about 10% lower than the baseline's (13.88).

Pass / fail classifier (logistic regression, pass mark 60): ROC AUC 0.75 in cross validation and 0.67 on the test set. Accuracy 0.75 in cross validation and 0.68 on the test set.

Key indicators (drop in test R² when the input is shuffled, see `images/feature_importance.png`):
1. Lunch type: 0.186
2. Test preparation course: 0.127
3. Parental level of education: 0.068
4. Race/ethnicity: 0.039
5. Gender: 0.038

The exploratory charts are in `images/`: score distributions, average score by group, and how the subject scores relate.

![Model comparison](images/model_comparison.png)

These background factors explain only about a fifth of the variation in average scores (R² around 0.2), so the predictions are rough estimates. The pass / fail classifier is better than a coin toss but not by much on the test set (ROC AUC 0.67).

## Fairness check
`fairness.py` measures the model's errors for each group, using only the test students (200 of 1,000). Full table in `results/fairness_by_group.csv`.

- **Average error (bias)** is close to zero for most groups. The largest is for the 3 students with a master's degree (+9.7 points), which is too few to trust.
- **Typical error (MAE)** is not equal across groups. Men have an MAE of 11.4 and women 8.9, so the model is less accurate for men, even though its average error is similar.
- **Small groups** such as group A (16 students) and master's degree (3) give unreliable numbers. A larger test set would be needed for firm conclusions.

Because race/ethnicity and gender are model inputs, these differences matter. The ablation below tests what happens when they are removed.

## Robustness checks
- **Tuning with nested cross validation** (`tuning.py`). Settings are chosen in an inner loop, and each score is measured on students the tuning never saw. Ridge regression stays the best model (test R² 0.213 ± 0.047). Gradient boosting reaches 0.209 and random forest 0.172. Tuning does not beat the simple linear model. Gradient boosting picked the shallowest trees in the grid, so a wider range might change its result.
- **Confidence intervals** (`uncertainty.py`, 1,000 bootstrap resamples of the 200 test students, 95% range). Regression R² is 0.19 (0.08 to 0.27). Mean absolute error is 10.2 points (9.1 to 11.2). Classifier ROC AUC is 0.67 (0.58 to 0.74). The test set is small, so these ranges are wide.
- **Ablation without gender and race/ethnicity** (`ablation.py`). Test R² drops from 0.19 to 0.15 without these two inputs, and error rises slightly (MAE 10.2 to 10.4). They help a little, but the model does not depend on them.

## Statistical tests
`stats_tests.py` checks whether the differences in average score between groups are larger than chance would explain. It uses one-way ANOVA for each factor, a Welch t-test for two-group factors, and a Bonferroni correction for the five tests (threshold 0.01). Full table in `results/group_tests.csv`.

| Factor | p-value | Share of score variation explained (eta²) |
|---|---|---|
| Lunch | < 0.001 | 8.4% |
| Test preparation course | < 0.001 | 6.6% |
| Parental level of education | < 0.001 | 5.1% |
| Race/ethnicity | < 0.001 | 3.5% |
| Gender | < 0.001 | 1.7% |

All five differences are statistically significant, but each factor is small on its own: between 2% and 8% of the variation in scores. The factors overlap, so their shares cannot simply be added together.

## Files
| File | What it does |
|---|---|
| `stats_tests.py` | ANOVA and t-tests for score differences between groups |
| `tuning.py` | Tuning with nested cross validation |
| `uncertainty.py` | Bootstrap confidence intervals for the test numbers |
| `ablation.py` | Model accuracy with and without gender and race/ethnicity |
| `fairness.py` | Checks the model's errors for each group of students |
| `data.py` | Loads the CSV, checks it, makes the average score and pass label |
| `model.py` | Preprocessing and all the models (regressors, classifier) |
| `train.py` | Compares the models, finds key indicators, saves the model and results |
| `eda.py` | Makes the exploratory charts |
| `predict.py` | Predicts for one student from the command line |
| `app.py` | Streamlit web app |
| `MODEL_CARD.md` | What the model is for, how well it works, its limits and fairness |
| `REPORT.md` | The full report: data, methods, all the numbers and limits |
| `tests/` | Automated tests (run with `python -m pytest`) |
| `results/` | Tables saved by `train.py` |
| `images/` | Charts |

## How to run
Download `StudentsPerformance.csv` from [Kaggle](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams) and put it in the `data/` folder.

```bash
pip install -r requirements.txt
python eda.py
python train.py
python predict.py --gender female --race "group B" --parent "bachelor's degree" --lunch standard --prep completed
```

Web app:
```bash
streamlit run app.py
```
The app needs `model.joblib`, so run `train.py` first.

Tests:
```bash
pip install -r requirements_dev.txt
python -m pytest
```
The tests make up a small dataset with the same columns, so they run without the Kaggle file.

## What I learned
- Using the subject scores as inputs would leak the answer, since the target is their average. The models only use background information.
- Group averages differ, but the groups overlap a lot, so the predictions should be read as estimates, not as a judgement of one student.
- Lunch type and test preparation matter most. Lunch type is a proxy for family income, so it is a clue about circumstances, not a cause.
- The test-set scores are lower than the cross-validation scores for the classifier (accuracy 0.68 vs 0.75). With only 200 test students, that gap is within the noise, so I would not read much into it.
- Accuracy is measured with cross validation on the training part, and the test part is only used for the final check, so the choice of model is not tuned on the test data.
