# ExtractAI Normalization Analysis Scripts

This directory contains Python scripts used to perform comprehensive analysis of normalization methods in the ExtractAI framework. These scripts analyze the empirical results stored in the `Storage/` directory and provide data-driven insights for optimal configuration selection.

## Scripts Overview

### 1. `simple_normalization_analysis.py`
**Purpose**: Basic comparison of the three normalization methods (none, total, partial)

**Usage**: 
```bash
python3 simple_normalization_analysis.py
```

**Output**: Console output showing key metrics for each normalization method across all available benchmarks.

**Key Features**:
- Quick overview of PCA variance distribution
- Representative event counts
- Top contributing events
- Basic performance comparison

---

### 2. `comprehensive_normalization_analysis.py`
**Purpose**: Detailed analysis with advanced metrics and aggregated statistics

**Usage**: 
```bash
python3 comprehensive_normalization_analysis.py
```

**Output**: Comprehensive metrics comparison with statistical analysis across all configurations.

**Key Features**:
- PCA variance distribution analysis
- Component significance assessment
- Event contribution patterns
- Cross-configuration aggregation
- Statistical summaries (mean, std, range)
- Evidence-based recommendations

---

### 3. `cross_benchmark_stability.py`
**Purpose**: Analyze stability and consistency of normalization methods across different workloads

**Usage**: 
```bash
python3 cross_benchmark_stability.py
```

**Output**: Stability metrics showing consistency across benchmarks and configurations.

**Key Features**:
- Coefficient of variation calculations
- Cross-benchmark consistency analysis
- Stability rankings
- Production readiness assessment
- Reliability metrics

---

### 4. `configuration_impact_analysis.py`
**Purpose**: Analyze how different ExtractAI configurations affect normalization method performance

**Usage**: 
```bash
python3 configuration_impact_analysis.py
```

**Output**: Configuration parameter impact analysis and optimization recommendations.

**Key Features**:
- Parameter impact assessment
- Configuration optimization
- Cross-method compatibility analysis
- Best configuration identification
- Parameter sensitivity analysis

**Note**: Requires PyYAML for configuration file parsing:
```bash
pip install PyYAML
```

---

### 5. `validation_reproducibility.py`
**Purpose**: Validate analysis data integrity and provide reproducible workflow guidance

**Usage**: 
```bash
python3 validation_reproducibility.py
```

**Output**: Data validation results and reproducibility workflow.

**Key Features**:
- Data integrity checking
- File validation and hash verification
- Consistency assessment
- Reproducibility workflow generation
- Quality assurance metrics

---

## Directory Structure

```
Instructions/analysis_scripts/
├── README.md                              # This file
├── simple_normalization_analysis.py       # Basic analysis script
├── comprehensive_normalization_analysis.py # Detailed analysis
├── cross_benchmark_stability.py           # Stability analysis
├── configuration_impact_analysis.py       # Configuration analysis
└── validation_reproducibility.py          # Validation script
```

## Prerequisites

### Required Python Packages
- `json` (standard library)
- `os` (standard library) 
- `statistics` (standard library)
- `collections` (standard library)
- `hashlib` (standard library)
- `datetime` (standard library)

### Optional Dependencies
- `PyYAML` (for configuration analysis)
  ```bash
  pip install PyYAML
  ```

### Data Requirements
- Populated `Storage/` directory with benchmark results
- ExtractAI results for all three normalization methods:
  - `clean_feature_extract.json` (none)
  - `clean_feature_extract_scaled.json` (total)
  - `clean_feature_extract_partial-scaled.json` (partial)

## Analysis Workflow

### Quick Analysis
For a rapid overview of normalization methods:
```bash
python3 simple_normalization_analysis.py
```

### Complete Analysis
For comprehensive evaluation and decision-making:
```bash
# Run all analysis scripts
python3 simple_normalization_analysis.py
python3 comprehensive_normalization_analysis.py
python3 cross_benchmark_stability.py
python3 configuration_impact_analysis.py
python3 validation_reproducibility.py
```

### Production Deployment
For production environment setup:
```bash
# Validate data first
python3 validation_reproducibility.py

# Analyze stability for production readiness
python3 cross_benchmark_stability.py

# Optimize configuration
python3 configuration_impact_analysis.py
```

## Key Findings

Based on the analysis performed by these scripts:

1. **TOTAL normalization** provides the best overall performance:
   - Most stable across benchmarks
   - Balanced variance distribution
   - Consistent representative event selection

2. **Configuration impact** is significant:
   - Some parameters have major effects on results
   - Cross-benchmark testing is essential
   - Configuration optimization improves performance

3. **Stability metrics** are crucial for production:
   - Coefficient of variation < 0.2 indicates good stability
   - Cross-benchmark consistency is essential
   - Reproducibility validation should be routine

## Customization

### Adding New Benchmarks
To analyze additional benchmarks, modify the `benchmarks` list in each script:
```python
benchmarks = ["basicmath_small", "qsort_small", "susanc_small", "new_benchmark"]
```

### Adding New Metrics
Extend the analysis functions to include additional metrics of interest. All scripts follow a modular design for easy extension.

### Configuration Analysis
Modify `configuration_impact_analysis.py` to analyze specific configuration parameters relevant to your use case.

## Output Interpretation

### Stability Metrics
- **CV < 0.15**: Excellent stability
- **CV 0.15-0.30**: Good stability  
- **CV 0.30-0.50**: Moderate stability
- **CV > 0.50**: Poor stability

### Performance Indicators
- **First PC Variance**: Lower values indicate better distribution
- **Variance Distribution Balance**: Higher values indicate better balance
- **Representative Events**: Consistent counts indicate stability

## Troubleshooting

### Common Issues
1. **Missing files**: Ensure Storage directory is properly populated
2. **Import errors**: Install required dependencies
3. **Configuration errors**: Install PyYAML for config analysis
4. **Path issues**: Run scripts from the ExtractAI root directory

### Data Validation
Always run the validation script first to ensure data integrity:
```bash
python3 validation_reproducibility.py
```

## Contributing

When adding new analysis scripts:
1. Follow the existing naming convention
2. Include comprehensive docstrings
3. Add error handling and validation
4. Update this README with script descriptions
5. Ensure compatibility with existing data structures

## References

- See `Instructions/normalization_analysis.md` for detailed analysis results
- See `Instructions/instructions.md` for general ExtractAI usage
- See main `README.md` for framework overview
