# base modules
from pathlib import Path
import math

# for manipulating data
import numpy as np
import pandas as pd


from Airline.transforms import (
    change_columns_from_str_to_categorical,
    split_vals,
)

def preprocess_data(df_raw, n_valid=26000, n_small=20000):
    """
    Preprocess the airline satisfaction dataset and split it
    into training, validation and smaller training datasets to avoid
    redoing it in every notebook for the different models.

    Parameters:
        df_raw: Original pandas DataFrame
        n_valid: Number of validation observations (set by us)
        n_small: Number of observations in the smaller training set (set by us)

    Returns:
        X_train, X_valid, y_train, y_valid, X_small, y_small
    """

    # Convert data types
    df = df_raw.copy()
    df = df.convert_dtypes()

    # Convert string columns into categorical columns
    df = change_columns_from_str_to_categorical(df)

    # Numericalize categorical variables

    df["Class"] = df["Class"].cat.set_categories(
        ["Eco", "Eco Plus", "Business"], ordered=True
    ).cat.codes

    df["Gender"] = df["Gender"].cat.set_categories(
        ["Male", "Female"], ordered=True
    ).cat.codes

    df["Customer Type"] = df["Customer Type"].cat.set_categories(
        ["disloyal Customer", "Loyal Customer"], ordered=True
    ).cat.codes

    df["Type of Travel"] = df["Type of Travel"].cat.set_categories(
        ["Personal Travel", "Business travel"], ordered=True
    ).cat.codes

    # Remove rows containing missing values (the arrival delay column in this case)
    df = df.dropna().copy()

    # Separate features (X) and target (y)
    y = df["satisfaction"]
    X = df.drop(columns=["satisfaction"])

    # Split into training and validation datasets (also using n_small and n_valid)
    n_total = len(X)
    n_train = n_total - n_valid

    if n_train <= 0: # this should never return an error because we set it but in case
        raise ValueError("The validation size must be smaller than the dataset.")

    if n_small > n_train:
        raise ValueError("The small training size cannot exceed the training size.")

    X_train, X_valid = split_vals(X, n_train)
    y_train, y_valid = split_vals(y, n_train)

    # Create a smaller training dataset
    X_small, _ = split_vals(X, n_small)
    y_small, _ = split_vals(y, n_small)

    return X_train, X_valid, y_train, y_valid, X_small, y_small
