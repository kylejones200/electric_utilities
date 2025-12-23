# Machine Learning Analysis of U.S. Power Plant Emissions

A machine learning framework for analyzing, characterizing, and predicting emissions from U.S. power plants using data from the EPA's eGRID database.

## Overview

This repository contains five integrated machine learning analyses that provide comprehensive insights into power plant emissions:

1. **Time Series Forecasting** - Multi-model ensemble for predicting future CO₂ emissions
2. **Anomaly Detection** - Ensemble methods to identify suspicious emission patterns
3. **Clustering Analysis** - Unsupervised learning to discover operational plant archetypes
4. **Causal Inference** - Evaluating policy impacts using difference-in-differences, synthetic control, and propensity score matching
5. **Multi-Task Learning** - Simultaneous prediction of multiple pollutants (CO₂, NOₓ, SO₂)

## Project Structure

```
electric_utilities/
├── 01_time_series_forecasting/      # Time series forecasting analysis
├── 02_anomaly_detection/            # Anomaly detection analysis
├── 03_clustering_analysis/          # Clustering and segmentation
├── 04_causal_inference/             # Policy impact evaluation
├── 05_multi_task_learning/          # Multi-pollutant prediction
├── manuscripts/                     # Academic papers
├── egrid_all_plants_1996-2023.parquet  # Main data file
└── requirements.txt                 # Python dependencies
```

## Data

The analyses use the U.S. Environmental Protection Agency's Emissions & Generation Resource Integrated Database (eGRID), which provides comprehensive annual data on power plant emissions, generation, and operational characteristics.

**Data Source**: [EPA eGRID Database](https://www.epa.gov/egrid)

**Data File**: `egrid_all_plants_1996-2023.parquet` (1996-2023 annual data)

## Installation

### Prerequisites

- Python 3.12+ (recommended for TensorFlow compatibility)
- pip package manager

### Setup

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd electric_utilities
   ```

2. **Create a virtual environment**:
   ```bash
   python3.12 -m venv venv312
   source venv312/bin/activate  # On Windows: venv312\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

   Or install from pyproject.toml:
   ```bash
   pip install -e .
   ```

## Usage

Each analysis is self-contained in its own folder. Navigate to the desired analysis folder and run the script:

### Time Series Forecasting

```bash
cd 01_time_series_forecasting
python 01_time_series_production.py
```

### Anomaly Detection

```bash
cd 02_anomaly_detection
python 02_anomaly_detection_production.py
```

### Clustering Analysis

```bash
cd 03_clustering_analysis
python 03_clustering_production.py
```

### Causal Inference

```bash
cd 04_causal_inference
python 04_causal_inference_production.py
```

### Multi-Task Learning

```bash
cd 05_multi_task_learning
python 05_multi_task_production.py
```

**Note**: All scripts reference the parquet file in the parent directory (`../egrid_all_plants_1996-2023.parquet`), so run them from within their respective folders.

### Data Leakage Prevention

All supervised learning models follow strict train/test separation to prevent data leakage:
- **Time Series**: Lag features are created on concatenated train+test data, then split by year to ensure test predictions use actual training context (not future information)
- **Multi-Task Learning**: A single aligned train/test split ensures the same plants never appear in both training and testing across all pollutants


## Key Results

### Clustering Analysis
- Identifies 5 distinct operational archetypes among 3,273 power plants
- Efficient workhorses (49.9%), low-utilization high-emitters (37.5%), clean champions (12.5%), and extreme outliers

### Anomaly Detection
- Identifies 76 anomalous plants (2.3%) with suspicious emission profiles
- Enables data-driven regulatory inspection prioritization
- Anomalous plants show 5.2x higher carbon intensity on average

### Multi-Task Learning
- Simultaneously predicts CO₂, NOₓ, and SO₂ emissions
- Leverages pollutant correlations to improve accuracy
- Outperforms single-task baselines across all pollutants

### Time Series Forecasting
- Ensemble model combining LSTM/Neural Network, XGBoost, and SARIMA
- Forecasts future emissions for policy planning and target setting

### Causal Inference
- Evaluates policy impacts using multiple causal inference methods
- Provides robust estimates of treatment effects

## Outputs

Each analysis generates:

- **Visualizations**: PNG files with comprehensive results plots
- **Data Exports**: CSV files with identified anomalies, cluster assignments, etc.
- **Medium Articles**: Detailed explanations of each analysis (in each folder)
- **Academic Manuscripts**: Integrated research papers (in `manuscripts/` folder)

## Dependencies

Core dependencies include:

- **Data Processing**: pandas, numpy, pyarrow
- **Machine Learning**: scikit-learn, xgboost, tensorflow, hdbscan
- **Statistics**: statsmodels, scipy
- **Visualization**: matplotlib
- **Utilities**: joblib

See `requirements.txt` or `pyproject.toml` for complete dependency list.

## Academic Publications

The `manuscripts/` folder contains academic papers synthesizing the analyses:

- **Machine Learning Framework Paper**: Integrates clustering, anomaly detection, and multi-task learning into a unified framework

See `manuscripts/README.md` for details on target journals and submission information.

## Troubleshooting

### Parquet File Issues with tad/DuckDB

If you encounter duplicate column errors when opening the parquet file with `tad`:

```bash
python fix_parquet_for_tad.py egrid_all_plants_1996-2023.parquet
```

This creates a cleaned version compatible with DuckDB-based tools. See `FIX_DUPLICATE_COLUMNS.md` for details.

### TensorFlow Installation

If TensorFlow installation fails, ensure you're using Python 3.12 and have sufficient disk space. The virtual environment requires several GB.

### Memory Issues

Some analyses process large datasets. If you encounter memory errors:
- Ensure sufficient RAM (8GB+ recommended)
- Consider processing subsets of the data
- Use the cleaned parquet file which may be more memory-efficient

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## Citation

If you use this code or analysis in your research, please cite:

```bibtex
@software{electric_utilities_ml,
  title = {Machine Learning Framework for Power Plant Emissions Analysis},
  author = {Kyle Jones},
  year = {2025},
  url = {https://github.com/kylejones200/electric_utilities}
}
```

## License

MIT

## Acknowledgments

- U.S. Environmental Protection Agency for providing the eGRID database
- [Add other acknowledgments]

## Contact

For questions or issues, please open a GitHub issue or contact [your email].

---

## Quick Start Example

```bash
# Setup
python3.12 -m venv venv312
source venv312/bin/activate
pip install -r requirements.txt

# Run clustering analysis
cd 03_clustering_analysis
python 03_clustering_production.py

# View results
open 03_clustering_results.png
```

This will generate cluster assignments and visualizations showing the five operational archetypes in the U.S. power plant fleet.

