# Clustering Analysis for Power Plant Segmentation

This folder contains the unsupervised learning analysis that identifies natural operational archetypes in the U.S. power plant fleet.

## Files

- `03_clustering_production.py` - Main analysis script
- `03_clustering_article.md` - Medium article explaining the analysis
- `03_clustering_results.png` - Comprehensive visualization of clustering results
- `plant_clusters.csv` - Cluster assignments for all 3,273 analyzed plants

## Description

This analysis uses three clustering algorithms (K-Means, Gaussian Mixture Models, HDBSCAN) to discover natural groupings of power plants based on their emissions and operational characteristics. Five distinct operational archetypes are identified, enabling targeted policy interventions.

## Running the Analysis

```bash
# From the root directory
python 03_clustering_analysis/03_clustering_production.py
```

Note: The script references the parquet file in the parent directory (`../egrid_all_plants_1996-2023.parquet`).

## Key Results

Five operational archetypes identified:
- **Cluster 0 - Efficient Workhorses** (1,633 plants): Moderate emissions, high capacity factors
- **Cluster 1 - Low-Utilization, High-Emissions** (1,227 plants): Problematic peaker plants
- **Cluster 2-3 - Extreme Outliers** (2 plants): Data errors or specialized facilities
- **Cluster 4 - Clean Champions** (411 plants): Zero-emission renewable facilities

