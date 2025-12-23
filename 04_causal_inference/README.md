# Causal Inference for Policy Evaluation

This folder contains the causal inference analysis evaluating the impact of carbon pricing policies on power plant emissions.

## Files

- `04_causal_inference_production.py` - Main analysis script
- `04_causal_inference_article.md` - Medium article explaining the analysis
- `04_causal_inference_results.png` - Visualization of causal inference results

## Description

This analysis uses three causal inference methods (Difference-in-Differences, Synthetic Control, Propensity Score Matching) to estimate the causal effect of carbon pricing policies implemented in certain states. The analysis constructs counterfactuals to determine what would have happened in the absence of treatment.

## Running the Analysis

```bash
# From the root directory
python 04_causal_inference/04_causal_inference_production.py
```

Note: The script references the parquet file in the parent directory (`../egrid_all_plants_1996-2023.parquet`).

## Key Results

The analysis evaluates hypothetical carbon pricing policies (assuming implementation in CA, NY, MA, WA, OR in 2018) and finds statistically significant effects, though results reveal complex policy impacts that vary by method and outcome measure.

