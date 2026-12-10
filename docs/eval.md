# Evaluation

## Protocol

- **Data**: 129,880 passengers, 21 features. Only `Arrival Delay in Minutes` had missing values (393 rows, 0.3%); these rows were dropped, leaving 129,487.
- **Split**: the last 26,000 rows form the validation set, the other 103,487 rows are used for training. The split follows the file order (no shuffling, no rebalancing). It still looks representative: 43.9% satisfied in validation vs 43.3% in training, 69.5% vs 69.0% business travel, similar class mix.
- **Baseline**: always predicting "neutral/dissatisfied" gives 56.1% accuracy on the validation set (14,585 vs 11,415 satisfied). Any model has to beat this.
- **Hyperparameter search**: grid search with 3-fold cross-validation, scored on F1, run on the first 20,000 training rows (`X_small`), then the best configuration is refitted on the full training set. The validation set is never used to choose hyperparameters.
- **Models**: logistic regression (standardised features), decision tree, random forest, XGBoost and CatBoost.
- **Metrics**: accuracy, precision, recall, specificity, F1 (positive class = satisfied), confusion matrix, precision-recall curve and its area (PR-AUC), effect of the decision threshold (0.3 to 0.7), calibration curve.
- **Overfitting check**: training accuracy vs validation accuracy.

## Results

### Final comparison (validation set, threshold 0.5)

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Logistic regression | 0.871 | 0.868 | 0.832 | 0.850 |
| Decision tree | 0.928 | 0.917 | 0.920 | 0.919 |
| Random forest, first version | 0.946 | 0.949 | 0.926 | 0.937 |
| Random forest, grid search | 0.960 | 0.969 | 0.940 | 0.954 |
| XGBoost, grid search | 0.962 | 0.969 | 0.943 | 0.956 |
| CatBoost, grid search | 0.962 | 0.970 | 0.942 | 0.956 |

### Training vs validation accuracy

| Model | Train | Validation | Gap | Fitted on |
|---|---|---|---|---|
| Logistic regression | 0.874 | 0.871 | 0.004 | full train |
| Decision tree (depth 30) | 1.000 | 0.929 | 0.071 | 20,000 rows |
| Random forest, first version (20 trees, depth 20, all features per split) | 0.998 | 0.946 | 0.052 | 20,000 rows |
| Random forest, grid search | not printed | 0.960 | n/a | full train |
| XGBoost (500 trees, lr 0.05) | 0.972 | 0.962 | 0.010 | full train |
| CatBoost (500 iterations, lr 0.05) | 0.964 | 0.962 | 0.003 | full train |

### Random forest: from a single tree to the tuned forest

| Step | Accuracy | F1-score | PR-AUC |
|---|---|---|---|
| Decision tree | 0.928 | 0.919 | not computed |
| Random forest, first version | 0.946 | 0.937 | 0.986 |
| Random forest, grid search | 0.960 | 0.954 | 0.993 |

Best random forest parameters: `n_estimators` 75, `max_depth` 20, `min_samples_split` 2 (cross-validated F1 of 0.941 on the 20,000-row subset). The grid tested 20/50/75 trees, depth 5/20/unlimited and `min_samples_split` 2/5/15.

### Effect of grid search on the boosted models

| Model | Accuracy | F1-score | Best parameters |
|---|---|---|---|
| XGBoost, default | 0.9617 | 0.9557 | 500 trees, lr 0.05, depth 6 |
| XGBoost, grid search | 0.9616 | 0.9556 | 400 trees, lr 0.1, depth 6, min_child_weight 3 |
| CatBoost, default | 0.9615 | 0.9555 | 500 iterations, lr 0.05, depth 6 |
| CatBoost, grid search | 0.9616 | 0.9557 | 400 iterations, lr 0.1, depth 6, l2_leaf_reg 5 |

Cross-validated F1 on the 20,000-row subset: 0.941 (random forest), 0.946 (XGBoost), 0.948 (CatBoost), the same order as on the validation set.

### Precision-recall area (PR-AUC)

| Model | PR-AUC |
|---|---|
| Logistic regression | 0.930 |
| Random forest, first version | 0.986 |
| Random forest, grid search | 0.993 |
| XGBoost | 0.994 |
| CatBoost | 0.994 |

### Effect of the decision threshold

| Threshold | Logistic (precision / recall) | Random forest, tuned | XGBoost, tuned |
|---|---|---|---|
| 0.3 | 0.772 / 0.890 | 0.917 / 0.967 | 0.934 / 0.967 |
| 0.5 | 0.868 / 0.832 | 0.969 / 0.940 | 0.969 / 0.943 |
| 0.7 | 0.937 / 0.737 | 0.991 / 0.899 | 0.988 / 0.914 |

## Interpretation

**Logistic regression underfits.** Train and validation accuracy are almost the same (0.874 vs 0.871) but they are still quite low. This is because a linear model cannot capture the non-linear effects and interactions between features. It misses about 17% of satisfied passengers (roughly 1,900 people in the validation set). Though, it stays useful as an interpretable baseline.

**A single decision tree overfits strongly.** It reaches 100% on its training data but only 92.9% on validation. It memorises the training rows, which is the reason to move to forests.

**The random forest improves substantially with averaging and tuning.** Our first forest (20 trees) still overfits (0.998 train vs 0.946 validation) but already beats the single decision tree by almost 2 points. After tuning, the forest reaches 0.960. This jump comes from two sources: better hyperparameters, and more data. The first forest and the tree were trained on 20,000 rows, while the tuned forest was refitted on the full 103,487 training rows and uses the default number of features per split instead of all features. We therefore credit the gain to both the combination of tuning and more data, not only to the grid search.

**The three best models perform at the same level.** The tuned random forest (0.960), XGBoost (0.962) and CatBoost (0.962) differ by about 0.002 in accuracy, roughly 50 passengers out of 26,000. We treat this gap as too small to really declare a winner. However, the boosted models have a slightly better recall (0.942 to 0.943 vs 0.940) and a higher PR-AUC (0.994 vs 0.993), while the random forest is the fastest to tune and the easiest to explain. Overall, we do tend to lean more towards the boosted models.

**Grid search brings nothing to the boosted models.** Default and tuned versions are identical up to the fourth decimal. Both were trained on the full training set, so this comparison is clean. We conclude that the defaults were already close to optimal and that the remaining errors come from the data (information the features do not capture), not from the hyperparameters.

**Overfitting among boosted models is limited.** CatBoost generalises almost perfectly (gap of 0.003), and XGBoost shows a mild gap (0.010) that does not hurt its validation performance.

**Errors.** For the best models, false positives are rare (false positive rate of about 0.023). The main error is missing satisfied passengers: with a recall of about 0.94, roughly 650 satisfied passengers are labelled as not satisfied. Lowering the threshold trades precision for recall: at 0.3, XGBoost catches 96.7% of satisfied passengers at 93.4% precision, and the tuned random forest catches 96.7% at 91.7%. Accuracy and F1 peak between 0.4 and 0.6. We choose the threshold according to the use case: low if we do not want to miss anyone, high if we want to be very sure of the passengers we label satisfied.

**Which features matter.** The models agree on the main drivers, even though each measures importance differently:
- Logistic regression (coefficients on standardised features): type of travel (+1.25), online boarding (+0.83), customer type (+0.76), inflight wifi (+0.51).
- Random forest, first version: online boarding (0.37), inflight wifi (0.18), type of travel (0.14).
- Random forest, tuned: online boarding (0.17), inflight wifi (0.15), class (0.12), type of travel (0.10).
- XGBoost, tuned: online boarding (0.43), type of travel (0.15), inflight wifi (0.10), customer type (0.06).
- CatBoost, tuned: inflight wifi, type of travel, online boarding, customer type, class.

Online boarding, inflight wifi and type of travel appear in the top 4 of every model, so we treat them as the robust drivers of satisfaction. Beyond that, the ranking varies from one model to another (and even between our two forests), so we base our conclusions only on the top of the list. These importances are model-internal (coefficients, impurity or gain-based), not permutation importances. In the logistic regression, departure delay (+0.18) and arrival delay (-0.37) have opposite signs. The two variables are almost perfectly correlated (0.97 on the cleaned data), so we read them together and not as separate effects.

## Conclusion

- **Retained model**: a tree ensemble. XGBoost and CatBoost give the best scores (96.2% accuracy, precision 0.97, recall 0.94, F1 0.956) against a 56% baseline. The tuned random forest is within 0.002 accuracy, so we can choose between the three on simplicity and training time. We saved the untuned XGBoost for the demo.
- **Logistic regression** serves as our interpretable reference: it is about 9 points less accurate, but it agrees with the tree models on the main drivers, which strengthens our confidence in them.
- **Main drivers of satisfaction**: online boarding, inflight wifi and type of travel, followed by customer type and class.

### Limitations
- We compare the models and explore thresholds on a single validation split, with no separate test set, so the final scores may be slightly optimistic.
- The split follows the file order and is not balanced on purpose, but it is close to the training distribution. We did not run a statistical test between the three best models.
- Our first forest and the decision tree were trained on 20,000 rows, while the tuned models used 103,487, so the earlier steps are not a clean comparison.
- Our objective was a proportion of satisfied customers (leaf share). We evaluate with classification metrics and predicted probabilities, and we did not compute R².

### Possible improvements
- Retrain the decision tree and the first forest on the full training set so the whole progression is comparable, and report the tuned forest's training accuracy.
- Add a separate test set, or use cross-validation, for the final comparison.
- Compute permutation importance to confirm the ranking of the features.
- Check calibration before using the predicted probabilities as scores.