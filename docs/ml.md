# Machine learning models

We use three classification models, in increasing order of complexity. All are built with methods seen in the labs (except for logistic regression which was seen in Statistical Learning).

## 1. Logistic regression (`Logistic_regression`)
- **Why**: a simple, interpretable baseline. Each coefficient shows the direction and strength of a feature's effect.
- **Choices**: scaled features, regularisation, solver.
- **Result**: accuracy 0.871 on validation vs 0.874 on train (gap 0.004)
- **Conclusion**: It is reasonable but limited: it can only capture linear effects, so it likely misses interactions between features. Furthermore, train and validation scores are close, so there is no overfitting, but the performance ceiling is lower than for the tree-based models.

## 2. Random forest (`Random_Forests`)
- **Why**: handles non-linear effects and interactions without much preprocessing. The prediction is the leaf share of satisfied customers, which matches our objective.
- **Choices**: split criterion [gini], then use of grid search to obtain the best results : max_depth': 20, 'min_samples_split': 2, 'n_estimators': 75
- **Result**: (refitted on the full training set): accuracy 0.960, precision 0.969, recall 0.940, F1 0.954, PR-AUC 0.993
- **Conclusion**: It performs clearly better than logistic regression. A large gap between train and validation would indicate some overfitting, which we limited by max depth and min leaf size. The grid search also helped with obtaining no sign of overfitting.

## 3. Boosted trees (`Boosted_trees`)
- **Why**: builds trees sequentially, each one correcting the errors of the previous, which often gives the best accuracy.
- **Choices**: We used two different methods, XGBoost and CatBoost, and used a grid search on both. Overall, they seemed to perform basically the same, with xgb being the smallest bit better.
- **Result**: Train / validation XGBoost 0.972 / 0.962 and CatBoost 0.964 / 0.962
- **Conclusion**: Best validation score, but more sensitive to hyperparameters and more at risk of overfitting if too many trees are used. However, this method is overall the most accurate one on all scales of evaluation.

## Interpretation
- Though boosted trees is the more complex method, it does predict things the best. On all scales, it beats logistic regression and random forests.
- Depending on the model we use, different features matter most however it is clear things like online boarding and inflight wifi service are quite important.

## Challenges
- Understanding the models was quite hard as we did not see logistic regression in this class but rather briefly in statistical learning.
- Up until this class, we were more comfortable with cases of regression rather than classification. However, now, we are comfortable with both.
