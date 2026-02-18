from __future__ import annotations
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
def build_rf_pipeline(numeric: list[str], categorical: list[str], random_state: int = 42) -> Pipeline:
    """
    Note: RF can be slow with very wide one-hot matrices (like order_state).
    In run_training.py we drop order_state for RF by default.
    """
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("num", num_pipe, numeric),
        ("cat", cat_pipe, categorical),
    ])
    model = RandomForestClassifier(
        n_estimators=120,
        max_depth=16,
        min_samples_leaf=10,
        max_features="sqrt",
        n_jobs=-1,
        class_weight="balanced_subsample",
        random_state=random_state,
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])
def feature_importance(pipe: Pipeline, top_n: int = 20) -> pd.DataFrame:
    pre = pipe.named_steps["preprocess"]
    model = pipe.named_steps["model"]
    names = pre.get_feature_names_out()
    imp = model.feature_importances_
    df = pd.DataFrame({"feature": names, "importance": imp})
    return df.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)