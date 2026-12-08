from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from xgboost import XGBClassifier
from catboost import CatBoostClassifier

param_grid_rf = {
    "n_estimators": [20, 50, 75],
    "max_depth": [5, 20, None],
    "min_samples_split": [2, 5, 15],
}

param_grid_xgb = {
    "n_estimators": [200, 400],
    "learning_rate": [0.03, 0.1],
    "max_depth": [4, 6],
    "min_child_weight": [1, 3],
}

param_grid_cat = {
    "iterations": [200, 400],
    "learning_rate": [0.03, 0.1],
    "depth": [4, 6],
    "l2_leaf_reg": [3, 5],
}


def _grid_search_and_refit(base_model, param_grid, X_small, y_small, X_train, y_train, cv=3, scoring="f1", verbose=0, return_search=False):
    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        verbose=verbose,
        n_jobs=-1,
    )

    grid_search.fit(X_small, y_small)

    # Train the best model on the full training set
    best_model = grid_search.best_estimator_
    best_model.fit(X_train, y_train)

    if return_search:
        return best_model, grid_search
    return best_model

def fit_logistic_regression(X_train, y_train, max_iter=2000, random_state=42):
    """Scaled logistic regression fitted on the full training set."""
    logistic_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=max_iter,
            random_state=random_state,
            class_weight=None,
        ),
    )
    logistic_model.fit(X_train, y_train)
    return logistic_model

def grid_search_random_forest(X_small, y_small, X_train, y_train, param_grid=None, cv=3, scoring="f1", verbose=0, return_search=False):
    """
    Grid search on (X_small, y_small), then refit the best Random Forest on
    (X_train, y_train). Returns the best model
    (or `(best_model, grid_search)` if return_search=True).
    """
    rf_base = RandomForestClassifier(random_state=42)

    return _grid_search_and_refit(
        rf_base,
        param_grid or param_grid_rf,
        X_small, y_small, X_train, y_train,
        cv=cv, scoring=scoring, verbose=verbose, return_search=return_search,
    )

def grid_search_xgboost(X_small, y_small, X_train, y_train, param_grid=None, cv=3, scoring="f1", verbose=0, return_search=False):
    """
    Grid search on (X_small, y_small), then refit the best XGBoost on
    (X_train, y_train). Returns the best model
    (or `(best_model, grid_search)` if return_search=True).
    """
    xgb_base = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=42,
        n_jobs=1, 
    )

    return _grid_search_and_refit(
        xgb_base,
        param_grid or param_grid_xgb,
        X_small, y_small, X_train, y_train,
        cv=cv, scoring=scoring, verbose=verbose, return_search=return_search,
    )

def grid_search_catboost(X_small, y_small, X_train, y_train, param_grid=None, cv=3, scoring="f1", verbose=0, return_search=False):
    """
    Grid search on (X_small, y_small), then refit the best CatBoost on
    (X_train, y_train). Returns the best model
    (or `(best_model, grid_search)` if return_search=True).
    """
    cat_base = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=42,
        verbose=0,
        allow_writing_files=False,
        thread_count=1,
    )

    return _grid_search_and_refit(
        cat_base,
        param_grid or param_grid_cat,
        X_small, y_small, X_train, y_train,
        cv=cv, scoring=scoring, verbose=verbose, return_search=return_search,
    )
