# PMUXtract Configuration Guide

## Quick Setup

```bash
git clone https://github.com/GMItaliano/ExtractAI.git PMUXtract
cd PMUXtract
pip install -r Instructions/requirements.txt
python run_pmuxtract.py
```

## Configuration File

Copy `config.yaml.example` to `config.yaml`, then edit it to configure paths and parameters:

```yaml
Framework: True  # Process multiple directories
DEBUG: False     # Enable debug output

Paths:
  root_dir: "/path/to/PMUXtract"
  wrk_dir: ["/data/bench1", "/data/bench2"]  # List for multiple benchmarks
  res_dir: ""  # Auto-generated if empty

PMUXtract:
  clean_files: True
  use_expanded_feats: False               # Extended statistical features
  normalization_method: "None"           # "None", "partial", "total"
  extract_high_variance_events: True
  events_variance_tolerance: 0.05
  
  CorrelationAnalysis:
    corr_threshold: 0.80                  # Correlation threshold (0.7-0.9)
    corr_method: "spearman"               # "spearman" or "pearson"
    grouping_method: "complete"
    k_mutual: 4
    
  machine_learning:
    use_mi: True                          # Mutual Information
    use_sfs: True                         # Sequential Forward Selection
    mi_feats: 8                           # MI feature count
    sfs_feats: 4                          # SFS feature count
    
  pca:
    pca_type: "timeseries"                # PCA type
    workload_impact: True
    pca_feats: 4                          # Number of components
    pca_threshold: 0.98                   # Variance threshold
    pca_ev_extract: 8                     # Events to extract
```
cd PMUXtract

# Create a basic config file
cat > config.yaml << EOF
Paths:
  framework: True
  root_dir: $(pwd)
  wrk_dir: /path/to/your/organized_data
  res_dir: $(pwd)/results

PMUXtract:
  clean_files: True
  corr_threshold: 0.9
  machine_learning:
    use_sfs: True
    sfs_feats: 5
  pca:
    use_pca: True
    pca_feats: 3
## Input Data Structure

**Required Files**: CSV files with PMU event data

```
benchmark_directory/
├── solo_sum.csv              # Baseline performance (no interference)
├── interf_cc_2_6_sum.csv     # Interference scenario 1
├── interf_cc_3_5_sum.csv     # Interference scenario 2
└── ...                       # Additional interference scenarios
```

**CSV Format**: Columns = PMU events, Rows = time samples

## Running the Framework

### Single Benchmark
```yaml
Framework: False
Paths:
  wrk_dir: "/data/benchmark_name"
```

### Multiple Benchmarks
```yaml
Framework: True
Paths:
  wrk_dir: ["/data/bench1", "/data/bench2", "/data/bench3"]
```

### Execution
```bash
python run_pmuxtract.py
```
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
python run_pmuxtract.py
```

### Method 2: Direct Execution

You can also run the framework directly:

```bash
python run_pmuxtract.py
```

### Method 3: Programmatic Usage

For integration into larger pipelines:

```python
from PMUXtract.pmuxtract import feature_extraction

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

## Output Files

### Main Results
- `benchmark_complete_selected_evs.csv`: Final selected events with rankings
- `benchmark_feature_extract.json`: Complete analysis results
- `results/plots/`: Correlation heatmaps and event graphs
- `results/logs/`: Detailed execution logs

### Key JSON Fields
```json
{
  "representative_events": ["CPU_CYCLES", "CACHE_MISSES"],
  "ml_feat_indices": [0, 3, 7],
  "pca_top_events": [{"ev_name": "CPU_CYCLES", "frequency": 8}],
  "pca_explained_var": [0.45, 0.23, 0.15]
}
```

## Statistical Features

**Basic Features** (default): mean, variance, std_dev, min, max, median, skewness, kurtosis, IQR

**Expanded Features** (`use_expanded_feats: True`): + geometric_mean, harmonic_mean, percentiles, coefficient of variation

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Missing files | Check CSV files in `wrk_dir`, verify naming |
| Path errors | Use absolute paths in config |
| Memory issues | Reduce `pca_feats`, enable `clean_files` |
| No events selected | Lower `corr_threshold`, check data quality |

## Configuration Examples

### High-Performance Analysis
```yaml
PMUXtract:
  corr_threshold: 0.85
  use_expanded_feats: True
  machine_learning:
    use_mi: True
    use_sfs: True
    mi_feats: 6
    sfs_feats: 4
  pca:
    pca_feats: 8
    pca_threshold: 0.95
```

### Quick Analysis
```yaml
PMUXtract:
  corr_threshold: 0.90
  use_expanded_feats: False
  machine_learning:
    use_sfs: True
    sfs_feats: 3
  pca:
    pca_feats: 3
```

For detailed normalization analysis, see `normalization_analysis.md`.
  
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
PMUXtract:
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
from PMUXtract.pmuxtract import feature_extraction

benchmarks = ['qsort_small', 'basicmath_small', 'susanc_small']

for benchmark in benchmarks:
    paths = {
        "framework": True,
        "root_dir": "/path/to/PMUXtract",
        "wrk_dir": f"/path/to/data/{benchmark}",
        "res_dir": f"/path/to/results/{benchmark}"
    }
    
    fe = feature_extraction()
    fe.init_feat_extraction(paths, config)
    fe.fe_main()
```

## 8. Analysis Tools and Validation

### Normalization Method Analysis

The `analysis_scripts/` directory provides comprehensive tools for evaluating normalization methods and validating PMUXtract configurations:

#### Quick Analysis
For a rapid overview of normalization methods:
```bash
cd PMUXtract/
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

This completes the comprehensive setup and usage guide for PMUXtract. For additional support, refer to the main README.md or submit issues to the project repository.
