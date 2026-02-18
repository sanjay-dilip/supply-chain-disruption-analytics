from __future__ import annotations
from dataclasses import dataclass
import pandas as pd
LEAKAGE_COLS = [
    "days_for_shipping_real",
    "delay_days",
    "delivery_status",
    "late_delivery_risk",
    "shipping_date",
]
PII_COLS = [
    "customer_email",
    "customer_fname",
    "customer_lname",
    "customer_password",
    "customer_street",
    "customer_zipcode",
]
HIGH_CARD_TEXT_COLS = [
    "order_city",
    "customer_city",
    "product_name",
    "product_description",
    "product_image",
]
ID_LIKE_COLS = [
    "order_id",
    "order_item_id",
    "order_customer_id",
    "customer_id",
    "product_card_id",
    "product_category_id",
    "order_item_cardprod_id",
    "category_id",
    "department_id",
]
@dataclass(frozen=True)
class FeatureSpec:
    features: list[str]
    numeric: list[str]
    categorical: list[str]
def build_feature_spec(df: pd.DataFrame) -> FeatureSpec:
    features = [
        "days_for_shipment_schedule",
        "shipping_mode",
        "order_region",
        "market",
        "order_country",
        "order_state",
        "category_name",
        "department_name",
        "order_item_quantity",
        "sales",
        "order_item_total",
        "order_item_discount",
        "order_item_discount_rate",
        "order_item_product_price",
        "product_price",
        "order_profit_per_order",
        "order_item_profit_ratio",
        "order_month",
        "order_dow",
        "is_weekend",
        "order_year",
    ]
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected feature columns: {missing}")
    categorical = [
        "shipping_mode",
        "order_region",
        "market",
        "order_country",
        "order_state",
        "category_name",
        "department_name",
    ]
    numeric = [c for c in features if c not in categorical]
    return FeatureSpec(features=features, numeric=numeric, categorical=categorical)
def dropped_features_report(df: pd.DataFrame, kept: list[str]) -> dict[str, list[dict[str, str]]]:
    """
    Returns a structured report:
      - leakage
      - pii
      - high_card_text
      - id_like
      - other_not_used
    """
    cols = set(df.columns)
    kept_set = set(kept) | {"order_date", "is_delayed"}
    def present(xs): return [x for x in xs if x in cols]
    report = {
        "leakage": [{"col": c, "reason": "leakage/outcome or future info"} for c in present(LEAKAGE_COLS)],
        "pii": [{"col": c, "reason": "PII"} for c in present(PII_COLS)],
        "high_card_text": [{"col": c, "reason": "high-cardinality/text baseline exclusion"} for c in present(HIGH_CARD_TEXT_COLS)],
        "id_like": [{"col": c, "reason": "identifier-like key (overfit risk)"} for c in present(ID_LIKE_COLS)],
    }
    explicit = set([d["col"] for group in report.values() for d in group])
    other_not_used = sorted(list(cols - kept_set - explicit))
    report["other_not_used"] = [{"col": c, "reason": "not used in baseline"} for c in other_not_used]
    return report