# ExtractAI

PMU event feature selection framework for embedded multicore systems. Reduces high-dimensional PMU data to essential events for performance interference analysis.

## Quick Start

```bash
git clone https://github.com/GMItaliano/ExtractAI.git
cd ExtractAI
pip install -r Instructions/requirements.txt
python run_extractai.py
```

## What It Does

**Problem**: Embedded multicore systems generate thousands of PMU events, making performance analysis complex and time-consuming.

**Solution**: ExtractAI automatically identifies the most relevant PMU events that capture performance interference patterns, reducing analysis complexity from hundreds of events to 4-8 critical ones.

**Input**: CSV files with PMU event data from interference scenarios  
**Output**: Ranked list of most relevant PMU events for performance analysis

## Why ExtractAI?

- **Dimensionality Reduction**: From 100+ PMU events to 4-8 essential ones
- **Interference Detection**: Identifies events that best capture performance degradation
- **Automation**: No manual feature selection or domain expertise required
- **Validated Approach**: Combines statistical analysis with machine learning

## Framework Architecture

ExtractAI uses a 5-stage pipeline to systematically reduce PMU event dimensionality:

```
Raw PMU Data → Feature Engineering → Correlation Filtering → ML Selection → PCA Ranking → Selected Events
```

### Stage Details

1. **Data Collection & Scaling**: Load interference scenario data, normalize features
2. **Feature Engineering**: Extract statistical features (mean, std, skewness, kurtosis) from time-series PMU data
3. **Correlation Analysis**: Remove redundant events using graph-based clustering (correlation > 0.8)
4. **ML Feature Selection**: Apply Mutual Information and Sequential Forward Selection for relevance ranking
5. **PCA Analysis**: Final ranking based on principal component contribution weights

### Key Algorithms

- **Mutual Information**: Measures non-linear dependencies between PMU events and performance
- **Sequential Forward Selection**: Greedy algorithm for optimal feature subset selection
- **Graph Clustering**: Groups correlated events to eliminate redundancy
- **PCA Weighting**: Ranks events by their contribution to variance explanation

## Key Features

- **Automated Feature Selection**: MI, SFS, and PCA-based ranking
- **Correlation Analysis**: Removes redundant events using graph clustering  
- **Multi-benchmark Support**: Process multiple datasets simultaneously
- **Configurable Pipeline**: YAML-based configuration system

## Configuration

Edit `config.yaml`:

```yaml
Framework: True  # Process multiple directories
Paths:
  root_dir: "/path/to/ExtractAI"
  wrk_dir: ["/data/benchmark1", "/data/benchmark2"]
  
ExtractAI:
  corr_threshold: 0.80           # Correlation threshold
  machine_learning:
    use_sfs: True                # Sequential Forward Selection
    sfs_feats: 4                 # Number of features to select
  pca:
    pca_feats: 4                 # PCA components
    pca_ev_extract: 8            # Top events to extract
```

## Installation

```bash
git clone https://github.com/GMItaliano/ExtractAI.git
cd ExtractAI
pip install -r Instructions/requirements.txt
```

**Prerequisites**: Python 3.8+, 1GB RAM

## Usage

1. **Setup**: Configure `config.yaml` with your data paths
2. **Run**: `python run_extractai.py`
3. **Results**: Check `results/` directory for outputs

### Input Data Format
```
data/
├── benchmark_name/
│   ├── solo_sum.csv           # Baseline performance
│   ├── interf_*_sum.csv       # Interference scenarios
│   └── ...
```

### Output Files
```
results/
├── benchmark_complete_selected_evs.csv  # Final selected events
├── benchmark_feature_extract.json       # Complete results
├── plots/                               # Correlation heatmaps
└── logs/                               # Execution logs
```

## Project Structure

```
ExtractAI/
├── ExtractAI/                   # Core framework
│   ├── extractai.py            # Main pipeline
│   ├── data_feats.py           # Feature engineering
│   ├── algorithms/             # ML algorithms (MI, SFS, PCA)
│   └── helper/                 # Utilities and plotting
├── Instructions/               # Documentation
├── config.yaml                # Configuration
├── run_extractai.py           # Entry point
└── results/                   # Generated outputs
```

## Documentation

- **Instructions/instructions.md**: Detailed configuration guide
- **Instructions/normalization_analysis.md**: Normalization strategy analysis
- **Generated plots**: Correlation heatmaps and event graphs in `results/plots/`

For advanced configuration and troubleshooting, see `Instructions/instructions.md`.

