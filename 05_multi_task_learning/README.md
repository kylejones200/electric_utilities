# Multi-Task Learning for Emissions Prediction

This folder contains the multi-task learning analysis that simultaneously predicts multiple pollutants using shared neural network representations.

## Files

- `05_multi_task_production.py` - Main analysis script
- `05_multi_task_learning_article.md` - Medium article explaining the analysis
- `05_multi_task_results.png` - Results visualization (generated when script runs)

## Description

This analysis develops a multi-task learning neural network architecture that simultaneously predicts CO₂, NOₓ, and SO₂ emissions. By learning shared representations across pollutants, the model improves prediction accuracy for all pollutants compared to training separate single-task models.

## Running the Analysis

```bash
# From the root directory
python 05_multi_task_learning/05_multi_task_production.py
```

Note: The script references the parquet file in the parent directory (`../egrid_all_plants_1996-2023.parquet`).

## Key Results

The multi-task learning model demonstrates:
- Improved prediction accuracy across all three pollutants simultaneously
- Leverages strong pollutant correlations (>0.8 for CO₂-NOₓ and CO₂-SO₂)
- More efficient use of data through shared representation learning
- Superior performance compared to single-task baselines

