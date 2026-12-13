# Project overview

## Objective
Predict whether an airline customer is satisfied or not, using the information we have about the passenger and their flight. Rather than a plain yes/no label, we want each prediction to express a **proportion of satisfied customers** (the share of satisfied passengers in a model leaf, e.g. 3 satisfied out of 10 = 30%). This gives a graded score instead of a hard decision.

## Expected added value
- Understand what drives satisfaction: with feature importance and permutation importance, we can see which factors (service quality, type of travel, delays, class...) matter most.
- Act on it: an airline can prioritise the improvements with the biggest effect on satisfaction.
- Flag at-risk customers: a probability-like score helps identify groups likely to be dissatisfied before they complain.

## Data
- Source: `data.csv` (airline dataset from Kaggle : https://www.kaggle.com/datasets/arseniyshutko/binary-aviation-satisfaction-129k).
- Volume: [129880 rows] x [22 columns]. 
- Features: [types: numeric / categorical, e.g. travel type, class, service ratings, delays].
- Target: satisfaction ([satisfied / neutral or dissatisfied]).
- Quality: [only one column contained missing values, see `data preprocessing.md`].

## Approach 
1. Preprocessing: handle missing values, numericalise categorical variables, keep only meaningful columns.
2. Validation set: the last 26,000 rows of the cleaned data (file order, no shuffling); we checked that it is representative of the training set (satisfaction rate, type of travel, class); models are trained on the remaining 103,487 rows.
3. Three classification models, built from the course labs: **logistic regression**, **random forest**, **boosted trees (using two different methods)**.
4. Evaluation on the validation set, then interpretation (feature and permutation importance).

## Structure of the documentation
- `data preprocessing.md`: challenges and choices on the data
- `ml.md`: the models, their behaviour and what we conclude on each
- `eval.md`: protocol, results, interpretation, conclusion
