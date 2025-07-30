# ExtractAI

## Overview

**ExtractAI** is a performance analysis and feature selection framework for embedded multicore platforms. It provides a structured methodology to identify, reduce, and prioritize PMU (Performance Monitoring Unit) events based on their relevance to performance interference in mixed-criticality systems. 

ExtractAI was developed to support performance analysis pipelines running atop Static Partitioning Hypervisors, such as Bao, and can operate independently of guest OSes. The framework combines hypervisor-level data collection, statistical feature augmentation, correlation-based filtering, and relevance-driven dimensionality reduction to output a compact, interpretable set of high-impact PMU events.

---

## Motivation

Modern embedded systems are increasingly composed of heterogeneous processing elements, consolidated into a single platform to meet strict SWaP-C constraints. In such systems, isolating performance-critical behavior becomes difficult due to shared resource interference (e.g., caches, memory bus, IOMMU). While PMUs offer visibility into hardware-level events, the sheer volume of available counters—and the correlations between them—make it impractical to identify meaningful signals manually.

**ExtractAI addresses this problem by:**
- Reducing the dimensionality of PMU traces without loss of relevance.
- Selecting only the most informative events for interference detection.
- Enabling scalable, platform-agnostic feature extraction pipelines.

The result is a reusable and extensible toolset for performance modeling, system optimization, and ML-based prediction pipelines in embedded systems.

---

## Key Components

### 📊 Hypervisor-Level PMU Profiling
- Implemented directly inside the Bao hypervisor.
- Collects PMU event traces from each CPU core using minimal overhead.
- Sampling frequency is user-defined (e.g., 1µs).
- Output includes timestamps, event values, and CPU identifiers.

### 🔍 Feature Extraction Pipeline
- Parses and organizes raw profiling data by scenario, frequency, and period.
- Discards null events and augments remaining counters with statistical descriptors (e.g., standard deviation, kurtosis, skewness).
- Uses a correlation matrix to eliminate redundant features.

### 🧠 Feature Selection Strategies
- **MI-only**: Ranks features by their mutual information with a performance metric.
- **SFS-only**: Applies a model-based forward selection procedure (e.g., decision tree regressor).
- **Hybrid**: Combines MI for pruning and SFS for refined selection.

### 📐 PCA-Based Ranking
- PCA reduces the feature space and highlights key patterns.
- Euclidean distance in PC space is used to rank events by contribution.
- Final Top-N selection reflects events most sensitive to interference.

---

## Example Use Cases

- Identifying dominant interference sources in cache- and memory-bound workloads.
- Generating reduced input sets for ML-based performance prediction.
- Automating event selection in real-time monitoring pipelines.
- Performance characterization of embedded systems under different interference scenarios.

---

## 🏗️ Architecture

ExtractAI follows a modular pipeline architecture with five main processing steps:

### Step 0: Data Collection
- **Input**: Organized CSV files containing PMU event data
- **Process**: Collects and groups data by interference scenarios (solo, various interference patterns)
- **Output**: Raw and scaled datasets using RobustScaler

### Step 1-2: Feature Processing
- **Filtering**: Removes zero-valued events and handles missing data
- **Feature Engineering**: Augments events with statistical descriptors:
  - Basic features: mean, variance, std_dev, min, max, median, skewness, kurtosis, IQR
  - Expanded features: geometric_mean, harmonic_mean, percentiles, coefficient of variation
- **Storage**: Exports processed data as structured CSV files

### Step 3: Correlation Analysis
- **Graph Construction**: Creates correlation matrix using Spearman correlation
- **Event Grouping**: Uses NetworkX to identify highly correlated event clusters
- **Representative Selection**: Applies graph algorithms to select representative events from each cluster
- **Visualization**: Generates correlation heatmaps and event relationship graphs

### Step 4: ML-based Statistical Filtering
- **Target Definition**: Uses performance difference from baseline (solo scenario)
- **Feature Selection**: 
  - Mutual Information (MI) for relevance ranking
  - Sequential Forward Selection (SFS) for optimal feature combinations
  - Hybrid approach combining both methods
- **Output**: Reduced set of most predictive statistical features

### Step 5: PCA-based Event Ranking
- **Dimensionality Reduction**: Applies PCA while preserving configurable variance threshold
- **Event Contribution**: Ranks events by their contribution to principal components
- **Final Selection**: Identifies top-N events most sensitive to performance interference

---

## 🔧 Configuration

ExtractAI uses a comprehensive configuration system supporting three normalization strategies:

### Normalization Methods
- **"total"**: Apply scaling before correlation analysis (🏆 **RECOMMENDED**)
- **"partial"**: Apply scaling after filtering but before ML analysis
- **"none"**: No scaling applied (for homogeneous event types)

> 📊 **For detailed analysis and empirical comparison of normalization methods, see [Instructions/normalization_analysis.md](Instructions/normalization_analysis.md)**

### Key Configuration Parameters
```python
fe_config = {
    "clean_files": True,                # Clean previous results
    "use_expanded_feats": False,        # Enable extended statistical features
    "corr_threshold": 0.85,             # Correlation threshold (optimized)
    "corr_method": "spearman",          # Correlation method (recommended)
    #"normalization_method": "total",    # 🏆 BEST: Scale before correlation
    "machine_learning": {
        "use_mi": False,                # Enable Mutual Information
        "use_sfs": True,                # Enable Sequential Forward Selection
        "mi_feats": 4,                  # Features to select with MI
        "sfs_feats": 7,                 # Features to select with SFS
    },
    "pca": {
        "pca_feats": 5,                 # Number of principal components
        "pca_threshold": 0.9,           # Cumulative variance threshold
        "pca_ev_extract": 8             # Top events to extract
    }
}
```

---

## 📦 Installation & Setup

### Prerequisites
- Python 3.8+ 
- Git
- Minimum 1GB RAM (for processing large datasets)
- Linux/macOS/Windows (tested on Linux)

### Installation

#### Option 1: Quick Install
```bash
# Clone the repository
git clone https://github.com/GMItaliano/ExtractAI.git
cd ExtractAI

# Install all dependencies
pip install -r Instructions/requirements.txt

# Verify installation
python -c "from ExtractAI.extractai import feature_extraction; print('✅ ExtractAI installed successfully!')"
```

#### Option 2: Manual Dependencies
```bash
git clone https://github.com/GMItaliano/ExtractAI.git
cd ExtractAI

# Install individual packages
pip install numpy>=1.21.0 pandas>=1.3.0 scipy>=1.7.0 scikit-learn>=1.0.0 matplotlib>=3.5.0 seaborn>=0.11.0 networkx>=2.6.0 PyYAML>=5.4.0
```

#### Option 3: Virtual Environment (Recommended)
```bash
# Clone and setup isolated environment
git clone https://github.com/GMItaliano/ExtractAI.git
cd ExtractAI

# Create virtual environment
python -m venv extractai_env
source extractai_env/bin/activate  # On Windows: extractai_env\Scripts\activate

# Install dependencies
pip install -r Instructions/requirements.txt
```

### Quick Start

#### 1. Basic Setup
```bash
# After installation, create your configuration
cd ExtractAI

# Create config.yaml (see Instructions/instructions.md for full options)
cat > config.yaml << EOF
Paths:
  framework: True
  root_dir: $(pwd)
  wrk_dir: /path/to/your/data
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
```

#### 2. Run Feature Extraction
```bash
# Execute the framework
python run_extractai.py

# Results will be saved to results/ directory
ls results/  # Check generated files
```

#### 3. Analyze Results
```bash
# View generated plots
ls results/plots/          # Correlation matrices and graphs
cat results/logs/*.log     # Detailed execution logs
python -c "import json; print(json.load(open('results/*_feature_extract.json'))['representative_events'])"
```

> **💡 Next Steps**: For detailed configuration options and data organization requirements, see `Instructions/instructions.md`.
python ExtractAI/extractai.py
```

### Input Data Structure
Your organized data directory should follow this structure:
```
organized_data/
├── benchmark_name/
│   ├── solo_sum.csv           # Baseline performance data
│   ├── interf_cc_2_6_sum.csv  # Interference scenario data
│   ├── interf_cc_3_5_sum.csv
│   └── ...
```

### Configuration Setup
Before running the framework, configure the paths and parameters:

```bash
cd Instructions
less instructions.md  # Detailed setup instructions
```

Key configuration steps:
1. Set input/output directory paths
2. Configure normalization strategy
3. Adjust ML algorithm parameters
4. Set PCA variance thresholds

---

## 📊 Output & Results

ExtractAI generates comprehensive outputs for analysis and downstream processing:

### Generated Files
```
results/
├── logs/
│   └── feature_extraction_YYYY-MM-DD_HH-MM-SS.log
├── plots/
│   ├── correlation_heatmap_scaled.png
│   ├── event_graph_scaled.png
│   └── nx_event_graph.png
├── clean/
│   ├── solo_sum.csv              # Processed baseline data
│   ├── interf_*_sum.csv          # Processed interference scenarios
│   └── *_sum-scaled.csv          # Scaled versions
├── benchmark_complete_selected_evs.csv  # Final selected events
├── benchmark_feature_extract.json       # Complete feature extraction results
├── benchmark_feature_extract_scaled.json
└── benchmark_feature_extract_partial-scaled.json
```

### Key Output Data
- **representative_events**: Selected representative events from correlation analysis
- **ml_feat_indices**: Indices of features selected by ML algorithms
- **ml_feat_names**: Names of selected statistical features
- **pca_explained_var**: Explained variance ratios for each principal component
- **pca_top_events**: Events ranked by PCA contribution scores

---

## 🚀 Usage Examples

### Basic Usage
```python
from ExtractAI.extractai import feature_extraction

# Initialize feature extraction
fe = feature_extraction()

# Configure paths and parameters
paths = {
    "framework": True,
    "root_dir": "/path/to/ExtractAI",
    "wrk_dir": "/path/to/organized_data/benchmark",
    "res_dir": "/path/to/results"
}

config = {
    "clean_files": True,
    "use_expanded_feats": False,
    "corr_threshold": 0.85,            # Optimized threshold
    "normalization_method": "total",   # 🏆 Recommended method
    # ... other parameters
}

# Run feature extraction pipeline
fe.init_feat_extraction(paths, config)
fe.fe_main()
```

### Advanced Configuration Example
```python
# Custom configuration for memory-intensive workloads
advanced_config = {
    "corr_threshold": 0.85,           # Stricter correlation threshold
    "use_expanded_feats": True,       # Enable all statistical features
    "normalization_method": "total",  # Scale before correlation
    "machine_learning": {
        "use_mi": True,               # Enable MI + SFS hybrid
        "use_sfs": True,
        "mi_feats": 6,                # More features for MI
        "sfs_feats": 4,               # Refined SFS selection
    },
    "pca": {
        "pca_feats": 8,               # More PCs for complex patterns
        "pca_threshold": 0.95,        # Higher variance retention
        "pca_ev_extract": 12          # Extract more top events
    }
}
```

---

## 📁 Project Structure

```
ExtractAI/
├── ExtractAI/                    # Main framework package
│   ├── extractai.py             # Core feature extraction engine
│   ├── data_feats.py            # Statistical feature computation
│   ├── helper/
│   │   ├── helper.py            # Utility functions
│   │   └── plots.py             # Visualization utilities
│   └── results/                 # Default output directory
├── arch/                        # Architecture-specific modules
│   └── arm/
│       └── pmuv3.py            # ARM PMUv3 event definitions
├── Instructions/
│   └── instructions.md         # Detailed setup guide
├── Storage/                     # Example datasets
│   ├── basicmath_small/
│   ├── qsort_small/
│   └── susanc_small/
├── config.yaml                 # Main configuration file
├── run_extractai.py            # Entry point script
└── README.md                   # This file
```

---

## 🔬 Technical Details

### Algorithms & Methods

#### Correlation-based Event Selection
- Uses graph theory to identify event clusters
- Applies importance scoring based on activity, variance, and connectivity
- Selects representative events using connected component analysis

#### ML Feature Selection
- **Mutual Information**: Measures statistical dependency with target variable
- **Sequential Forward Selection**: Greedy feature selection with cross-validation
- **Target Variable**: Performance difference from baseline scenario

#### PCA Analysis
- Standardizes features before dimensionality reduction
- Retains components up to variance threshold
- Ranks events by Euclidean distance in PC space

### Performance Considerations
- Memory-efficient processing of large event datasets
- Configurable feature complexity (basic vs. expanded)
- Scalable to hundreds of PMU events
- Robust handling of missing or corrupted data

---

<!-- ## 📚 Citation

If you use ExtractAI in your research, please cite:

```bibtex
@article{extractai2025,
  title={ExtractAI: Performance Analysis and Feature Selection Framework for Embedded Multicore Platforms},
  author={Your Name and Contributors},
  journal={Journal Name},
  year={2025},
  doi={10.xxxx/xxxxx}
}
```

--- -->

## 🆘 Support

- **Documentation**: Check the `Instructions/instructions.md` file
- **Issues**: Report bugs and request features via GitHub Issues
- **Discussions**: Join our community discussions for questions and support

---

## 🙏 Acknowledgments

- **Bao Hypervisor Team** for hypervisor-level PMU integration
- **scikit-learn** and **NetworkX** communities for excellent ML and graph libraries

