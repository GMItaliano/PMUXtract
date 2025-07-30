# ExtractAI Setup Instructions

This guide provides detailed instructions for configuring and running the ExtractAI feature extraction framework. The framework uses a configuration-driven design to ensure modularity and adaptability across different workloads, sampling setups, and feature configurations.

## Prerequisites

- Python 3.8 or higher
- Git (for cloning the repository)

## Installation

### Step 1: Clone the Repository
```bash
git clone https://github.com/GMItaliano/ExtractAI.git
cd ExtractAI
```

### Step 2: Install Dependencies
```bash
# Install all required packages from requirements.txt
pip install -r Instructions/requirements.txt
```

Alternatively, you can install dependencies manually:
```bash
pip install numpy>=1.21.0 pandas>=1.3.0 scipy>=1.7.0 scikit-learn>=1.0.0 matplotlib>=3.5.0 seaborn>=0.11.0 networkx>=2.6.0 PyYAML>=5.4.0
```

### Step 3: Verify Installation
```bash
# Test the framework
python -c "from ExtractAI.extractai import feature_extraction; print('ExtractAI installed successfully!')"
```

> **Note**: The `requirements.txt` file includes all necessary dependencies:
> - Core libraries: numpy, pandas, scipy
> - Machine learning: scikit-learn  
> - Visualization: matplotlib, seaborn
> - Graph analysis: networkx
> - Configuration: PyYAML
> 
> See `Instructions/requirements.txt` for complete version specifications.

## Getting Started

After successful installation, follow these steps to run your first feature extraction:

### Quick Test Run
```bash
# Navigate to ExtractAI directory
cd ExtractAI

# Create a basic config file
cat > config.yaml << EOF
Paths:
  framework: True
  root_dir: $(pwd)
  wrk_dir: /path/to/your/organized_data
  res_dir: $(pwd)/results

ExtractAI:
  clean_files: True
  corr_threshold: 0.9
  machine_learning:
    use_sfs: True
    sfs_feats: 5
  pca:
    use_pca: True
    pca_feats: 3
EOF

# Run the framework
python run_extractai.py
```

### Expected Output
After successful execution, you'll find:
- `results/plots/` - Correlation matrices and event graphs
- `results/logs/` - Detailed execution logs
- `results/*.json` - Feature extraction results
- `results/*.csv` - Processed event data

> **Next Steps**: Read the sections below for detailed configuration and data organization requirements.

## 1. Configure the Framework

### Configuration Methods

You can configure ExtractAI in two ways:

#### Option A: YAML Configuration File (Recommended)
Create a `config.yaml` file in the same directory as `run_extractai.py`:

```yaml
Paths:
  framework: True                          # Enable framework mode
  root_dir: /path/to/ExtractAI            # Root directory of ExtractAI
  wrk_dir: /path/to/organized_data        # Input data directory
  res_dir: /path/to/results               # Output directory (optional)

ExtractAI:
  clean_files: True                       # Clean previous results
  use_expanded_feats: False               # Use extended statistical features
  corr_threshold: 0.9                     # Correlation threshold for event grouping
  corr_method: "spearman"                 # Correlation method (spearman/pearson)
  normalization_method: "partial"        # Scaling strategy (total/partial/none)

  machine_learning:
    use_mi: False                         # Enable Mutual Information
    use_sfs: True                         # Enable Sequential Forward Selection
    mi_feats: 4                           # Features to select with MI
    sfs_feats: 7                          # Features to select with SFS

  pca:
    use_pca: True                         # Enable PCA analysis
    pca_feats: 5                          # Number of principal components
    pca_threshold: 0.9                    # Cumulative variance threshold
    pca_ev_extract: 8                     # Top events to extract from PCA
```

#### Option B: Direct Python Configuration
You can also configure directly in your Python script:

```python
from ExtractAI.extractai import feature_extraction

paths = {
    "framework": True,
    "root_dir": "/path/to/ExtractAI",
    "wrk_dir": "/path/to/organized_data/benchmark_name",
    "res_dir": "/path/to/results"  # Optional
}

config = {
    "clean_files": True,
    "use_expanded_feats": False,
    "corr_threshold": 0.9,
    "corr_method": "spearman",
    "normalization_method": "partial",
    "machine_learning": {
        "use_mi": False,
        "use_sfs": True,
        "mi_feats": 4,
        "sfs_feats": 7,
    },
    "pca": {
        "use_pca": True,
        "pca_feats": 5,
        "pca_threshold": 0.9,
        "pca_ev_extract": 8
    }
}

# Initialize and run
fe = feature_extraction()
fe.init_feat_extraction(paths, config)
fe.fe_main()
```

### Configuration Parameters Explained

#### Path Configuration
- `framework`: Set to `True` when using the full ExtractAI framework structure
- `root_dir`: Absolute path to ExtractAI root directory
- `wrk_dir`: Directory containing organized input data (must be absolute path)
- `res_dir`: Output directory (defaults to `ExtractAI/results` if not specified)

#### Normalization Strategy
- `normalization_method`: Data scaling approach (`"total"`, `"partial"`, or `"none"`)
  - **Recommended**: `"total"` - applies scaling before correlation analysis
  - **Alternative**: `"none"` - for exploratory analysis or similar-scale events  
  - **Avoid**: `"partial"` - poor variance distribution in most cases
  - **📊 See detailed analysis**: [normalization_analysis.md](normalization_analysis.md)
  - **🔬 Analysis tools**: [analysis_scripts/](analysis_scripts/) - Python scripts for empirical evaluation

#### Processing Configuration
- `clean_files`: Remove previous results before processing
- `use_expanded_feats`: Enable extended statistical features (22 features vs 12 basic)
- `corr_threshold`: Correlation threshold for grouping similar events (0.0-1.0)
- `corr_method`: Statistical correlation method (`"spearman"` or `"pearson"`)

#### Machine Learning Configuration
- `use_mi`: Enable Mutual Information feature selection
- `use_sfs`: Enable Sequential Forward Selection
- `mi_feats`: Number of features to retain with MI (if enabled)
- `sfs_feats`: Number of features to retain with SFS (if enabled)

#### PCA Configuration
- `use_pca`: Enable Principal Component Analysis
- `pca_feats`: Maximum number of principal components to compute
- `pca_threshold`: Cumulative variance threshold (0.0-1.0)
- `pca_ev_extract`: Number of top events to extract based on PCA contribution

## 2. Organize Input Data

### Data Structure Requirements

ExtractAI expects organized CSV files containing PMU event data. The framework can work with different directory structures:

#### Option A: Direct Benchmark Directory (Recommended)
Point `wrk_dir` directly to the benchmark directory containing CSV files:

```
wrk_dir/
├── solo_sum.csv                    # Baseline performance data
├── interf_cc_2_6_sum.csv          # Interference scenario 1
├── interf_cc_3_5_sum.csv          # Interference scenario 2
├── interf_cc_4_4_sum.csv          # Interference scenario 3
└── ...                            # Additional interference scenarios
```

#### Option B: Hierarchical Structure
For complex datasets with multiple benchmarks:

```
wrk_dir/
└── benchmark/                     # e.g., mibench
    └── vm_profile/               # e.g., linux_ps_1000_s_10000
        └── workload/             # e.g., qsort_small
            ├── solo_sum.csv
            ├── interf_cc_2_6_sum.csv
            ├── interf_cc_3_5_sum.csv
            └── ...
```

### CSV File Format

Each CSV file must contain PMU event data with the following structure:

```csv
ev_number,ev_name,ev_value,[additional_columns...]
0,INST_RETIRED,1234567
1,CPU_CYCLES,2345678
2,CACHE_MISSES,123456
...
```

**Required columns:**
- `ev_number`: Event identifier (integer)
- `ev_name`: Event name (string)
- `ev_value`: Event count/value (numeric)

**Optional columns:**
- Any additional statistical features will be preserved
- Unnamed columns will be automatically removed

### File Naming Convention

The framework uses filename parsing to identify scenarios:

- **Baseline files**: Must contain "solo" in filename (e.g., `solo_sum.csv`)
- **Interference files**: Should follow pattern like `interf_cc_X_Y_sum.csv` where:
  - `interf`: Indicates interference scenario
  - `cc`: Core configuration
  - `X_Y`: Interference parameters
  - `sum`: Indicates aggregated data

### Supported Interference Scenarios

The framework automatically detects and processes various interference types:
- `solo`: Baseline performance (no interference)
- `interf_cc_X_Y`: Core-to-core interference patterns
- Custom interference types (automatically parsed from filenames)

## 3. Run the Feature Extraction

### Method 1: Using the Runner Script (Recommended)

If you have a `config.yaml` file configured:

```bash
python run_extractai.py
```

### Method 2: Direct Execution

You can also run the framework directly:

```bash
python ExtractAI/extractai.py
```

### Method 3: Programmatic Usage

For integration into larger pipelines:

```python
from ExtractAI.extractai import feature_extraction

# Initialize
fe = feature_extraction()
fe.init_feat_extraction(paths, config)

# Run extraction pipeline
fe.fe_main()
```

### Execution Process

The framework executes the following pipeline:

1. **Step 0 - Data Collection**
   - Reads and parses CSV files from `wrk_dir`
   - Groups data by interference scenarios
   - Applies initial scaling (if `normalization_method = "total"`)

2. **Step 1-2 - Feature Processing**
   - Filters out zero-valued events
   - Computes statistical features for each event
   - Stores processed data as intermediate CSV files

3. **Step 3 - Correlation Analysis**
   - Computes correlation matrix between events
   - Creates event similarity graph
   - Selects representative events from clusters
   - Generates correlation visualizations

4. **Step 4 - ML-based Feature Selection**
   - Applies Mutual Information and/or SFS
   - Selects most predictive statistical features
   - Uses performance difference from baseline as target

5. **Step 5 - PCA Analysis**
   - Reduces dimensionality while preserving variance
   - Ranks events by contribution to principal components
   - Identifies top-N most important events

### Expected Outputs

After successful execution, you'll find:

```
results/
├── logs/
│   └── feature_extraction_[timestamp].log    # Detailed execution log
├── plots/
│   ├── [benchmark]_correlation_[scaled].png  # Correlation heatmap
│   └── nx_event_graph_[scaled].png          # Event relationship graph
├── [benchmark]/
│   ├── solo_sum.csv                          # Processed baseline data
│   ├── interf_*_sum.csv                      # Processed interference data
│   └── *_sum-scaled.csv                      # Scaled versions
├── [benchmark]_complete_selected_evs.csv     # Selected representative events
└── [benchmark]_[method]_feature_extract.json # Final extraction results
```

### Monitoring Progress

The framework provides detailed logging:

- **Console output**: Real-time progress and key results
- **Log files**: Complete execution details in `results/logs/`
- **Error handling**: Descriptive error messages for troubleshooting

### Common Issues and Solutions

1. **Missing files**: Ensure CSV files exist in `wrk_dir` and follow naming conventions
2. **Path errors**: Use absolute paths in configuration
3. **Memory issues**: Reduce `pca_feats` or enable `clean_files` for large datasets
4. **No events selected**: Lower `corr_threshold` or check data quality

No additional manual configuration is required beyond the initial setup. All behavior is controlled via the configuration parameters.

## 4. Understanding the Output

### Feature Extraction Results

The main output file `[benchmark]_[method]_feature_extract.json` contains:

```json
{
  "representative_events": [
    "CPU_CYCLES",
    "INST_RETIRED",
    "CACHE_MISSES"
  ],
  "ml_feat_indices": [0, 3, 7, 9],
  "ml_feat_names": [
    "ev_value",
    "ev_min", 
    "ev_variance",
    "ev_median"
  ],
  "pca_explained_var": [0.45, 0.23, 0.15, 0.10],
  "pca_top_events": [
    {"ev_name": "CPU_CYCLES", "frequency": 8, "avg_contribution": 0.89},
    {"ev_name": "CACHE_MISSES", "frequency": 6, "avg_contribution": 0.72}
  ]
}
```

### Statistical Features

When `use_expanded_feats: False` (default), the framework computes:
- `ev_value`: Original event value
- `ev_mean`: Mean across samples
- `ev_variance`: Variance across samples
- `ev_std_dev`: Standard deviation
- `ev_min`, `ev_max`: Minimum and maximum values
- `ev_median`: Median value
- `ev_skewness`: Distribution skewness
- `ev_kurtosis`: Distribution kurtosis
- `ev_IQR`: Interquartile range

When `use_expanded_feats: True`, additional features include:
- `ev_mode`: Mode of distribution
- `ev_range`: Maximum - minimum
- `ev_mad`: Median absolute deviation
- `ev_cv`: Coefficient of variation
- `ev_q1`, `ev_q3`: First and third quartiles
- `ev_p10`, `ev_p90`: 10th and 90th percentiles
- `ev_geometric_mean`: Geometric mean
- `ev_harmonic_mean`: Harmonic mean

### Visualization Outputs

1. **Correlation Heatmap**: Shows relationships between events
2. **Event Graph**: Network visualization of event clusters
3. **PCA Plots**: Principal component analysis results

## 5. Advanced Configuration Examples

### Memory-Intensive Workloads
```yaml
ExtractAI:
  corr_threshold: 0.85          # Stricter correlation
  use_expanded_feats: True      # All statistical features
  normalization_method: "total" # Early scaling
  
  machine_learning:
    use_mi: True               # Enable hybrid selection
    use_sfs: True
    mi_feats: 6               # More features for MI
    sfs_feats: 4              # Refined SFS selection
    
  pca:
    pca_feats: 8              # More components
    pca_threshold: 0.95       # Higher variance retention
    pca_ev_extract: 12        # More top events
```

### CPU-Bound Workloads
```yaml
ExtractAI:
  corr_threshold: 0.95          # Very strict correlation
  use_expanded_feats: False     # Basic features only
  normalization_method: "partial"
  
  machine_learning:
    use_mi: False
    use_sfs: True
    sfs_feats: 5              # Moderate selection
    
  pca:
    pca_feats: 3              # Few components
    pca_threshold: 0.85       # Lower threshold
    pca_ev_extract: 6         # Fewer events
```

### Large-Scale Analysis
```yaml
ExtractAI:
  clean_files: True             # Always clean for consistency
  corr_threshold: 0.8           # Relaxed for discovery
  normalization_method: "none"  # No scaling for speed
  
  machine_learning:
    use_mi: True               # Fast initial selection
    use_sfs: False             # Skip expensive SFS
    mi_feats: 10
    
  pca:
    pca_feats: 10             # Comprehensive analysis
    pca_threshold: 0.9
    pca_ev_extract: 15
```

## 6. Troubleshooting

### Common Errors

1. **"Work directory does not exist"**
   - Solution: Verify `wrk_dir` path exists and is accessible
   - Use absolute paths in configuration

2. **"No CSV files found"**
   - Solution: Check file extensions and naming conventions
   - Ensure files follow required format

3. **"Insufficient data for analysis"**
   - Solution: Lower `corr_threshold` or verify data quality
   - Check that events have non-zero values

4. **Memory errors with large datasets**
   - Solution: Enable `clean_files`, reduce `pca_feats`
   - Process smaller subsets of data

5. **No representative events selected**
   - Solution: Lower correlation threshold
   - Check if baseline (`solo`) scenario exists

### Performance Optimization

- Use `normalization_method: "none"` for faster processing
- Disable `use_expanded_feats` for basic analysis
- Set `clean_files: True` to manage disk space
- Reduce `pca_feats` for large datasets

### Debugging

Enable detailed logging by checking the log files in `results/logs/`. The framework provides comprehensive information about:
- Data loading and preprocessing steps
- Correlation analysis results
- ML feature selection decisions
- PCA component analysis
- Final event rankings

## 7. Integration with Other Tools

### Using Results in ML Pipelines

```python
import json
import pandas as pd

# Load extraction results
with open('results/benchmark_partial_feature_extract.json', 'r') as f:
    results = json.load(f)

# Get selected events for downstream modeling
selected_events = results['representative_events']
selected_features = results['ml_feat_names']

# Load processed data
data = pd.read_csv('results/benchmark_complete_selected_evs.csv')
model_features = data[data['ev_name'].isin(selected_events)]
```

### Batch Processing Multiple Benchmarks

```python
import os
from ExtractAI.extractai import feature_extraction

benchmarks = ['qsort_small', 'basicmath_small', 'susanc_small']

for benchmark in benchmarks:
    paths = {
        "framework": True,
        "root_dir": "/path/to/ExtractAI",
        "wrk_dir": f"/path/to/data/{benchmark}",
        "res_dir": f"/path/to/results/{benchmark}"
    }
    
    fe = feature_extraction()
    fe.init_feat_extraction(paths, config)
    fe.fe_main()
```

## 8. Analysis Tools and Validation

### Normalization Method Analysis

The `analysis_scripts/` directory provides comprehensive tools for evaluating normalization methods and validating ExtractAI configurations:

#### Quick Analysis
For a rapid overview of normalization methods:
```bash
cd ExtractAI/
python3 Instructions/analysis_scripts/simple_normalization_analysis.py
```

#### Comprehensive Evaluation
For detailed analysis and production recommendations:
```bash
# Run all analysis scripts in sequence
python3 Instructions/analysis_scripts/run_all_analyses.py

# Or run individual analyses:
python3 Instructions/analysis_scripts/comprehensive_normalization_analysis.py
python3 Instructions/analysis_scripts/cross_benchmark_stability.py
python3 Instructions/analysis_scripts/configuration_impact_analysis.py
```

#### Data Validation
Always validate your analysis data before making decisions:
```bash
python3 Instructions/analysis_scripts/validation_reproducibility.py
```

### Analysis Script Overview

- **`simple_normalization_analysis.py`**: Basic comparison of normalization methods
- **`comprehensive_normalization_analysis.py`**: Detailed metrics and statistical analysis  
- **`cross_benchmark_stability.py`**: Stability assessment across workloads
- **`configuration_impact_analysis.py`**: Parameter optimization guidance
- **`validation_reproducibility.py`**: Data integrity and reproducibility checks
- **`run_all_analyses.py`**: Master script to run complete analysis suite

### Using Analysis Results

The analysis scripts provide data-driven recommendations for:
- **Normalization method selection** (empirically validates "total" as optimal)
- **Configuration parameter tuning** (identifies impactful parameters)
- **Cross-benchmark consistency** (ensures reliable results across workloads)
- **Production deployment readiness** (validates stability and reproducibility)

For detailed methodology and findings, see [normalization_analysis.md](normalization_analysis.md) and [analysis_scripts/README.md](analysis_scripts/README.md).

This completes the comprehensive setup and usage guide for ExtractAI. For additional support, refer to the main README.md or submit issues to the project repository.
