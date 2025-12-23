# Time Series Forecasting for Power Plant Emissions

This folder contains the time series forecasting analysis for predicting CO₂ emissions from U.S. power plants.

## Files

- `01_time_series_production.py` - Main analysis script
- `01_time_series_article.md` - Medium article explaining the analysis
- `01_time_series_results.png` - Results visualization (generated when script runs)

## Description

This analysis compares multiple forecasting models (LSTM/Neural Network, XGBoost, SARIMA) and creates an ensemble model to predict future CO₂ emissions from power plants. The analysis uses historical data from 1996-2020 for training and evaluates on 2021-2023.

## Running the Analysis

```bash
# From the root directory
python 01_time_series_forecasting/01_time_series_production.py
```

Note: The script references the parquet file in the parent directory (`../egrid_all_plants_1996-2023.parquet`).

## Key Results

The analysis compares model performance and demonstrates that ensemble methods outperform individual models.

