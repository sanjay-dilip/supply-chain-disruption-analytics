# Supply Chain Disruption Analytics: Azure Pipeline to Predictive Delay Risk
End-to-End Azure Data Engineering, BI, and Predictive Modeling

- An end-to-end Azure-based supply chain analytics system that progresses from operational monitoring to predictive delay risk scoring.
- It integrates cloud-native ELT pipelines, disciplined BI modeling, statistical validation, and time-aware machine learning.
- Model outputs are translated into capacity-based prioritization policies to support proactive decision-making.

## Downloads
- Power BI dashboard (.pbix): [**Download by clicking on this**](https://github.com/sanjay-dilip/supply-chain-disruption-analytics/releases/tag/pbix-v1.0.0)

## Overview

This project builds a layered supply chain analytics system using Azure, Python, and Power BI. It begins with structured monitoring of shipment delays, validates operational patterns using statistical methods, and evolves into a predictive risk-scoring framework designed to prioritize intervention capacity.

The objective was not just to train a model, but to design a complete analytics lifecycle:

Data Ingestion → Data Engineering → Monitoring → Statistical Validation → Predictive Modeling → Operational Policy

## Business Context

Shipment delays directly affect inventory availability, supplier evaluation, and revenue. In many organizations, delays are detected only after they occur.

This project addresses that gap by:

- Creating reliable visibility into shipment performance

- Validating delay drivers statistically

- Transitioning toward order-time delay prediction

The predictive layer is framed as a ranking tool to help prioritize intervention under limited operational capacity.

## Architecture

The [system](https://github.com/sanjay-dilip/supply-chain-disruption-analytics/blob/main/docs/architecture_diagram.png) follows a clean, layered lake pattern:

Raw CSV
→ Azure Blob Storage (raw layer)
→ Azure Data Factory transformation
→ Curated Parquet dataset
→ Analytics & modeling layers

### Design Decisions

- Raw data preserved to maintain lineage and reproducibility.
- Curated Parquet layer used for performance and standardized schema.
- Transformation in Azure Data Factory to demonstrate cloud-native ELT.
- Separation of compute and reporting to avoid coupling analytics with visualization.

## How to run

1) Local Setup
```pip install -r requirements.txt```
2) Data validation (pre-ingestion)
```python src/sanity_checks/run_all_checks.py```
3) Statistical Validation
```python src/actionable_insights/all_insights.py```
4) Predictive Modelling
``` 
cd src
python -m modelling.run_training
```
- All Statistical Validation and Predictive Modelling outputs are stored in `outputs`

## Cost controls
- Azure Data Factory trigger is currently paused to conserve credits.
- **To resume**: enable the trigger (or run pipeline manually), then refresh the Power BI dataset.

## Data Validation & Governance

Before cloud ingestion, automated Python scripts validated:

- Schema integrity
- Row/column counts
- Null distributions
- Date parsing consistency

Quality reports are generated in structured formats.

**Design choice**: Validation occurs before Azure ingestion to prevent propagating data issues into cloud pipelines and to mirror enterprise governance practices.

## Azure Data Engineering Layer

The cloud layer implements a structured ELT pipeline using Azure services to separate ingestion, transformation, and analytics consumption.

Raw CSV data was uploaded to Azure Blob Storage as a landing layer to preserve lineage and maintain source fidelity. No transformations were applied at this stage.

Azure Data Factory was used to orchestrate transformations, including:

- Column standardization
- Data type enforcement
- Feature preparation
- Consistent label construction
- Export to columnar Parquet format

![A data flow was created to perform the operations on the CSV data and convert it into Parquet](docs/Azure%20Data%20Flow.png)

The curated Parquet dataset serves as the analytics-ready source of truth used by Power BI, statistical validation scripts, and predictive modeling.

Parquet was selected for:

- Columnar compression
- Faster analytical reads
- Schema consistency
- Production-aligned storage design
- This separation mirrors enterprise lakehouse design principles and ensures reproducibility between BI and ML layers.

## Power BI Monitoring Layer

A structured Power BI report was built on the curated dataset.
- Power BI dashboard download: [Release pbix-v1.0.0](https://github.com/sanjay-dilip/supply-chain-disruption-analytics/releases/tag/pbix-v1.0.0)

### Report Pages

- ![Executive overview (KPIs and trends)](dashboards/Overview.png)
- ![Delay drivers (shipping mode, region, category)](dashboards/Delay%20Drivers.png)
- ![Order Details](dashboards/Order%20Details.png)

### Modeling Safeguards

- Dedicated Date dimension for clean time intelligence
- DISTINCTCOUNT at order level to avoid item-level inflation
- Reusable DAX measures for consistent KPI definitions
- Synced slicers for coherent filtering

**Design choice**: The BI model was structured intentionally to ensure mathematically correct aggregations rather than relying on default behavior.

This layer answers:
What is happening?

## Statistical Validation

Observed visual patterns were formally tested using reproducible Python scripts:

- Two-proportion z-test (shipping mode impact)
- Chi-square test (regional association)
- OLS regression (monthly trend analysis)

### Key findings:

- Shipping mode significantly affects delay probability.
- Delay rates vary across regions.
- No statistically significant improvement over time.

**Design choice**: Statistical testing was added to prevent narrative bias from visual dashboards and to establish defensible insight before moving to prediction.

This layer answers:
Are the observed differences statistically meaningful?

## Predictive Modeling — Delay Risk at Order Time

The objective here is to predict whether an order will be delayed (is_delayed) using only information available at order creation time, then convert predicted risk into a capacity-based prioritization policy.

### Target Definition
```
delay_days = days_for_shipping_real - days_for_shipment_schedule
is_delayed = 1 if delay_days > 0 else 0
```

### Label distribution:

- Delayed: 57.28%
- On-time: 42.72%

**Design choice**: The label is defined explicitly to eliminate ambiguity from earlier versions and ensure a single source of truth.

`days_for_shipping_real` and `delay_days` are removed immediately after label construction.

### Train–Test Split (Deployment Simulation)

Chronological split:

- **Train**: 2015–2016
- **Test**: 2017–2018

No shuffle.

**Design choice**: Time-based splitting simulates real deployment and prevents temporal leakage that would inflate metrics.

### Feature Design (Order-Time Safe)

Only variables known at order creation were used.

**Included**:-

- Planned logistics (scheduled shipping days, shipping mode)
- Geography (region, market, country, state)
- Product hierarchy (category, department)
- Order economics (sales, quantity, discount, profit ratios)
- Time features derived from order_date

**Excluded**:-

Leakage / outcome encoders such as:

- `days_for_shipping_real`
- `delay_days`
- `delivery_status`
- `late_delivery_risk`
- `shipping_date`

PII fields and identifier-like keys were also removed.

**Design choice**: Strict leakage control ensures performance reflects real predictive ability rather than hidden outcome signals.

### Models

Two models were trained and evaluated on the held-out test window.

#### 1) Logistic Regression (Interpretable Baseline)

- Pipeline + ColumnTransformer
- Numeric scaling and imputation
- One-hot encoding
- class_weight="balanced"

**Test metrics**:

- ROC-AUC: 0.7445
- Precision: 0.8614
- Recall: 0.5503

**Design choice**: Logistic regression provides coefficient interpretability and establishes a strong baseline before introducing nonlinear models.

#### 2) Random Forest (Nonlinear Comparison)

- One-hot encoding
- class_weight="balanced_subsample"

**Test metrics**:

- ROC-AUC: 0.7430
- Precision: 0.8808
- Recall: 0.5368

Feature importance confirms planned logistics variables drive most signal.

**Design choice**: A tree model captures nonlinear interactions and validates whether additional complexity improves performance.

### Ranking Diagnostics & Capacity Policy

Rather than using a fixed threshold alone, the model is treated as a ranking tool.

Artifacts generated:
- Decile lift tables
- Top-K summaries
- Capacity policy tables

#### Walk-Forward Policy Selection (Train-Only)

Policy chosen:
Act on top 20% highest-risk orders.

Held-out test results (logistic, top 20%):
- Delay rate in top 20%: 95.04%
- Baseline delay rate: 57.27%
- Lift: 1.659
- Coverage of delayed orders: 33.19%

**Design choice**: Capacity policy was selected using walk-forward validation inside the training window to avoid tuning on the test set.

### No-Leakage Controls

- Explicit label construction
- Removal of outcome encoders
- Removal of future information
- Time-based split
- Preprocessing fit only on training data

### Reproducibility

All modeling code is modularized under `src/modelling/`.

Outputs include:
- Model metrics (JSON)
- Lift tables
- Top-K summaries
- Capacity policy outputs

The repository is structured for repeatable execution from raw ingestion to predictive artifacts.

## What This Project Demonstrates

- Azure-based ELT pipeline design
- Clean lake architecture
- Data validation discipline
- BI modeling best practices
- Statistical hypothesis testing
- Time-aware predictive modeling
- Operational policy framing from model outputs
- Modular, reproducible engineering workflow
