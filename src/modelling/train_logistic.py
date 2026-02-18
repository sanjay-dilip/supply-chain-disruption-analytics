from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

def build_logistic_pipeline(numeric: list[str], categorical: list[str], random_state: int = 42) -> Pipeline:
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("num", num_pipe, numeric),
        ("cat", cat_pipe, categorical),
    ])
    model = LogisticRegression(
        solver="liblinear",
        max_iter=500,
        class_weight="balanced",
        random_state=random_state,
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])

def coefficient_table(pipe: Pipeline, top_n: int = 20, drop_state_block: bool = True) -> dict[str, pd.DataFrame]:
    """
    Returns top positive/negative coefficient tables with odds ratios.
    drop_state_block=True gives a more readable summary (order_state has huge one-hot width).
    """
    pre = pipe.named_steps["preprocess"]
    model = pipe.named_steps["model"]
    names = pre.get_feature_names_out()
    coef = model.coef_.ravel()
    df = pd.DataFrame({"feature": names, "coef": coef})
    df["odds_ratio"] = np.exp(df["coef"])
    if drop_state_block:
        df = df[~df["feature"].str.contains("cat__order_state_")]
    out = {
        "top_positive": df.sort_values("coef", ascending=False).head(top_n).reset_index(drop=True),
        "top_negative": df.sort_values("coef", ascending=True).head(top_n).reset_index(drop=True),
    }
    return out

def filtered_coefficient_table(
    pipe: Pipeline,
    X_train: pd.DataFrame,
    categorical_cols: list[str],
    top_n: int = 15,
    min_count: int = 500,
    drop_state_block: bool = True,
) -> dict[str, pd.DataFrame]:
    """
    Builds a coefficient table like coefficient_table(), but filters out
    rare one-hot levels based on training data counts.

    Filtering applies only to displayed one-hot features.
    It does NOT change training.

    Rules:
      - For each categorical col, only keep levels with count >= min_count in X_train
      - Optionally drop order_state block for readability
    """
    pre = pipe.named_steps["preprocess"]
    model = pipe.named_steps["model"]

    names = pre.get_feature_names_out()
    coef = model.coef_.ravel()

    df = pd.DataFrame({"feature": names, "coef": coef})
    df["odds_ratio"] = np.exp(df["coef"])

    # Optionally drop order_state block entirely
    if drop_state_block:
        df = df[~df["feature"].str.contains(r"cat__order_state_", regex=True)].copy()

    # Build allowed one-hot tokens for each categorical column based on min_count
    allowed_tokens = set()
    for col in categorical_cols:
        if col not in X_train.columns:
            continue
        vc = X_train[col].astype(str).value_counts(dropna=False)
        allowed_levels = set(vc[vc >= min_count].index.astype(str))

        # one-hot feature name pattern from ColumnTransformer:
        # cat__<col>_<level>
        # note: levels get converted to strings inside OneHotEncoder
        for level in allowed_levels:
            allowed_tokens.add(f"cat__{col}_{level}")

    # Keep:
    # - all numeric features
    # - categorical one-hot features that are in allowed_tokens
    is_cat_feature = df["feature"].str.startswith("cat__")
    keep_cat = df["feature"].isin(allowed_tokens)
    df = pd.concat(
        [
            df[~is_cat_feature],
            df[is_cat_feature & keep_cat],
        ],
        axis=0,
        ignore_index=True,
    )

    out = {
        "top_positive": df.sort_values("coef", ascending=False).head(top_n).reset_index(drop=True),
        "top_negative": df.sort_values("coef", ascending=True).head(top_n).reset_index(drop=True),
    }
    return out