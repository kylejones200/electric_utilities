# Anomaly Detection for Power Plant Emissions

This folder contains the anomaly detection analysis identifying suspicious emission patterns in U.S. power plants.

## Files

- `02_anomaly_detection_production.py` - Main analysis script
- `02_anomaly_detection_article.md` - Medium article explaining the analysis
- `02_anomaly_detection_results.png` - Comprehensive visualization of results
- `anomalies_flagged.csv` - List of 76 plants flagged as anomalous

## Description

This analysis uses an ensemble of three anomaly detection algorithms (Isolation Forest, Local Outlier Factor, Robust Covariance) to identify power plants with suspicious emission profiles. Plants flagged by at least two methods are identified as anomalies requiring regulatory investigation.

## Running the Analysis

```bash
# From the root directory
python 02_anomaly_detection/02_anomaly_detection_production.py
```

Note: The script references the parquet file in the parent directory (`../egrid_all_plants_1996-2023.parquet`).

## Key Results

- 76 anomalous plants identified (2.3% of analyzed plants)
- Anomalous plants show 5.2x higher carbon intensity on average
- Results enable data-driven inspection prioritization for regulators

