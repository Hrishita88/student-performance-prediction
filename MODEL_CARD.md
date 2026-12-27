# Model Card: Student Performance Predictor

## Model details
- **Owner:** Hrishita Babaria
- **Model file:** `model.joblib`, created by `python train.py`
- **Regression model (saved):** ridge regression, with standardised one-hot inputs (alpha = 1.0)
- **Classifier (saved):** logistic regression for the chance of passing
- **Version:** first release, trained on the Kaggle dataset "Students Performance in Exams" (spscientist)

## Intended use
- Learning and portfolio use: showing how a complete machine learning workflow fits together.
- Exploring which background factors are linked with exam scores in this dataset.

## Out-of-scope use
- Judging, ranking, or making decisions about any individual student, such as admissions, scholarships, placement or discipline.
- Predicting how a student will do in another school, country or year. The model only reflects the students in this dataset.
- Recommending interventions. The model shows associations, not causes.

## Training data
- 1,000 students, each with gender, race/ethnicity group (A to E), parental education, lunch type, test preparation course, and math, reading and writing scores.
- The target is the average of the three scores. A student passes at an average of 60 or more (a pass mark chosen for this project).
- The subject scores are not model inputs, to avoid leaking the target.
- The source does not explain how the data was collected, and the Kaggle licence is listed as unknown.

## Evaluation data and method
- 80% of students for training, 20% (200 students) for testing, with a fixed random seed.
- Models were compared with 5-fold cross validation on the training part. The test part was used only for the final check.

## Performance
| Measure | Cross validation | Test set |
|---|---|---|
| Regression R² (ridge) | 0.224 | 0.194 |
| Regression RMSE, points | 12.58 | 12.46 |
| Regression MAE, points | 10.14 | 10.18 |
| Classifier ROC AUC | 0.749 | 0.667 |
| Classifier accuracy | 0.746 | 0.675 |

These figures mean the model explains about a fifth of the variation in scores. A typical prediction is off by about 10 points.

## Fairness
- The average error is close to zero for most groups (see `results/fairness_by_group.csv`).
- Typical error is not equal across groups. For men the error is about 11.4 points and for women about 8.9.
- Groups with few students (group A with 16 in the test set, master's degree with 3) give unreliable estimates.
- Gender and race/ethnicity are model inputs. Removing them lowers test R² from 0.19 to 0.15 (see `ablation.py`).

## Limitations
- The model explains only part of the variation in scores. Effort, teaching quality, health and many other factors are not in the data.
- The effect of each background factor is small (2% to 8% of variation each, see `results/group_tests.csv`).
- Missing or zero scores are kept as they are, and they pull averages down.
- The pass / fail classifier is less accurate on the test set than in cross validation, and the gap may be due to chance with 200 test students.

## Ethical considerations
- Predictions based on gender, race or income-related factors can reinforce existing inequalities if used to make decisions about people.
- Lunch type is commonly used as a rough sign of family income, so the model may reflect social circumstances. It should not be read as a measure of ability.
- Results should always be presented with their limits.

## How to update
Replace `data/StudentsPerformance.csv`, run `python train.py`, `python fairness.py` and `python stats_tests.py`, then update the numbers in this card.
