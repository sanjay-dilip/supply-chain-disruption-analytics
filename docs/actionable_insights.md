# Actionable Insights and Recommendations
(With Statistical Evidence Framework)

This section translates observed delivery performance patterns into actionable recommendations.
All recommendations are supported by quantitative comparisons, contribution analysis, and statistical validation.

## Methodology and Evidence Standards

A recommendation is included only if it meets all of the following criteria:

- Effect size: measurable difference in late rate or delay duration
- Sufficient sample size: minimum order volume threshold
- Stability: consistent across time or multiple segments
- Statistical support: validated using hypothesis testing or confidence intervals

All statistical tests are reproducible using Python.

## Insight 1: First Class Shipping Is Associated With Higher Late Delivery Rates
### Observation

First Class shipments show a higher late delivery rate compared to Standard Class shipments.

### Evidence (Descriptive)

- Late Rate (First Class) > Late Rate (Standard Class)
- Difference persists across years and major regions
- First Class contributes a disproportionate share of total late shipments

### Statistical Validation

**Test used**
Two-proportion z-test (difference in late delivery rates)

**Why this test**
- Outcome is binary (delayed vs on-time)
- Comparing proportions between two independent groups

**Null hypothesis (H0)**
Late rate (First Class) = Late rate (Standard Class)

**Alternative hypothesis (H1)**
Late rate (First Class) ≠ Late rate (Standard Class)

### What we tested

We tested whether the late delivery rate differs between First Class and Standard Class shipments using a two-proportion z-test.

### Results

- Late rate (First Class): 0.9532 (95.32%)
- Late rate (Standard Class): 0.3807 (38.07%)
- Difference in late rates: 0.5725 (57.25 percentage points)
- Z-statistic: 170.25
- P-value: ~0 (effectively p < 1e-16)

### Interpretation

There is an extremely strong statistical and practical difference in late delivery rates between First Class and Standard Class. First Class shipments in this dataset are late far more often, and this is not explainable by random variation.

### Recommendations

- **Audit First Class routing and carrier lanes**: identify where First Class shipments are being fulfilled from and which carriers or paths dominate delays.

- **Validate the business rule for “First Class”**: a 95% late rate is unusually high, confirm it is not a labeling or schedule-days definition issue.

- **Treat First Class as a risk segment**: add monitoring and escalation (weekly late rate tracking, carrier SLA review, lane-level breakdown).

### Correctness check

Yes, the conclusion is correct. A massive z-statistic with p ~ 0 confirms the late-rate gap is statistically real, and the 57-point difference is operationally large.

## Insight 2: Delay Risk Is Concentrated in a Small Set of Regions
### Observation

A subset of regions accounts for a disproportionate share of late deliveries.

### Evidence (Descriptive)

- Top regions contribute a large percentage of all late shipments
- Late rates remain above global average across time
- Pattern holds across multiple product categories

### Statistical Validation

**Test used**
Chi-square test of independence (Region vs Delay Flag)

**Why this test**

- Both variables are categorical
- Tests whether delay status is independent of region

**Null hypothesis (H0)**
Delay occurrence is independent of region

**Alternative hypothesis (H1)**
Delay occurrence depends on region

### What we tested

We tested whether delay status (delayed vs on-time) is independent of region using a chi-square test of independence.

### Results

- Chi-square statistic: 74.93
- Degrees of freedom: 22
- P-value: 1.08e-07

### Interpretation

- Delay likelihood is not independent of region. In other words, region is statistically associated with whether a shipment is delayed.

Important nuance: the dataset is large, so even modest regional differences can show strong statistical significance. To judge how strong the effect is, you should also compute an effect size (Cramers V).

### Recommendations

- **Prioritize regions by impact (volume + late rate)**: focus on regions that contribute the most late shipments, not just the highest late rate.

- **Create a regional watchlist**: track monthly late rate for the worst-performing regions and investigate carrier capacity, handoff points, and fulfillment centers serving those regions.

- **Add a follow-up effect-size check**: compute Cramers V to quantify whether the relationship is weak or strong (significant does not always mean large).

### Correctness check

Yes, the conclusion is correct. With p = 1.08e-07, the data strongly rejects independence between region and delays, so region matters in predicting delays.

## Insight 3: Late Delivery Rates Are Structurally Stable Over Time
### Observation

Late delivery rates remain consistently high over the observed time period with no sustained improvement trend.

### Evidence (Descriptive)

- Monthly late rate fluctuates around a stable mean
- No downward trend across years

### Statistical Validation

**Test used**
- Linear regression trend test on monthly late rate
- Slope significance test

**Why this test**
Determines whether late rate is improving, worsening, or flat over time

**What we tested**

We tested whether late delivery rate shows a meaningful upward or downward trend over time by running an OLS regression on monthly late rate:

- Outcome: late_rate (late shipments / total shipments per month)
- Predictor: time index (month order)

## Results and interpretation

- Baseline late rate (intercept): 0.5714
**Interpretation**: the dataset’s monthly late rate sits around 57% on average. The 95% CI for the intercept is [0.565, 0.578], which is tight, meaning the average level is estimated precisely.

- Trend (slope): 8.929e-05 per month
**Interpretation**: the estimated month-to-month change is about 0.0089 percentage points per month (basically flat). Over a year, that’s roughly 0.11 percentage points, which is negligible.

- **Statistical significance**
- Slope mention: p = 0.544
**Interpretation**: this trend is not statistically significant. We cannot reject the null that the trend is zero.

- **Model fit**
- R-squared = 0.011
**Interpretation**: time explains about 1.1% of the variation in monthly late rate. In plain terms, the late rate moves around month to month, but not in a consistent direction over time.

### Conclusion

Late delivery performance appears structurally stable over the observed window, meaning delays are persistent rather than improving over time. This supports treating delays as a process and planning issue, not a short-term anomaly.

### Recommendations

- **Reassess scheduled delivery targets**
Since late rates show no meaningful downward trend, delivery timelines may be systematically optimistic. Revisit buffer assumptions and promise dates.
- **Treat delays as a structural KPI**
Late performance appears persistent rather than temporary. Track monthly late rate as a core operational metric and set measurable reduction targets.
- **Prioritize high-impact segments**
Instead of reacting to individual bad months, focus on regions and shipping modes that consistently contribute the largest share of late shipments.

### Correctness check

These recommendations are directly supported by the regression results:

- Non-significant slope (p = 0.544) → no improvement trend
- Very low R² → time does not explain variation
- Stable intercept (~57%) → consistently elevated baseline late rate

They are aligned with the statistical evidence and do not overstate causality