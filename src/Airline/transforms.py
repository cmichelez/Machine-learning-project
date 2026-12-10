import copy
import re
from typing import Callable

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_string_dtype
from sklearn import metrics


def base_classif_perf(y_true, y_pred, neg_label, pos_label) -> None:
    """
    Evaluate the performance of a binary classification model.
    """   
    print("Accuracy : {:.3f}".format(metrics.accuracy_score(y_true, y_pred)))
    print("Recall : {:.3f}".format(metrics.recall_score(y_true, y_pred, pos_label=pos_label)))
    print("Precision : {:.3f}".format(metrics.precision_score(y_true, y_pred, pos_label=pos_label)))
    print("F1 score : {:.3f}".format(metrics.f1_score(y_true, y_pred, pos_label=pos_label)))
    return

def add_date_columns(df: pd.DataFrame, fields: list[str], drop: bool = True) -> pd.DataFrame:
    """
    Convert a column of df from a datetime64 to many columns containing
    the information from the date.
    """
    df = copy.deepcopy(df)

    for field in fields:
        fld = df[field]
        fld_dtype = fld.dtype

        if isinstance(fld_dtype, pd.core.dtypes.dtypes.DatetimeTZDtype):
            fld_dtype = np.datetime64

        if not np.issubdtype(fld_dtype, np.datetime64):
            df[field] = fld = pd.to_datetime(fld, infer_datetime_format=True)
        targ_pre = re.sub("[Dd]ate$", "", field)
        attr = [
            "Year",
            "Month",
            "Day",
            "Dayofweek",
            "Dayofyear",
            "Is_month_start",
            "Is_month_end",
            "Is_quarter_start",
            "Is_quarter_end",
            "Is_year_start",
            "Is_year_end",
        ]
        for n in attr:
            df[targ_pre + n] = getattr(fld.dt, n.lower())

        df[targ_pre + "Elapsed"] = fld.astype(np.int64) // 10**9

    if drop:
        df.drop(columns=fields, inplace=True)
    return df


def change_columns_from_str_to_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """
    Change any columns of strings in a panda's dataframe to a column of
    categorical values.
    """
    df = copy.deepcopy(df)

    for n, c in df.items():
        if is_string_dtype(c):
            df[n] = c.astype("category").cat.as_ordered()
    return df


def split_vals(df: pd.DataFrame, n: int) -> pd.DataFrame:
    return df[:n].copy(), df[n:].copy()

def rf_feat_importance(m, df):
    """Impurity-based feature importance of a fitted forest (or tree), sorted by decreasing importance."""
    return pd.DataFrame({'cols': df.columns, 'imp': m.feature_importances_}
                       ).sort_values('imp', ascending = False)
