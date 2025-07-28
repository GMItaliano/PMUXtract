# ExtractAI Analysis Scripts Summary

This document provides a complete overview of the analysis scripts created for evaluating normalization methods in the ExtractAI framework.

## Created Files

### Core Analysis Scripts
1. **`simple_normalization_analysis.py`** - Basic normalization comparison
2. **`comprehensive_normalization_analysis.py`** - Detailed statistical analysis
3. **`cross_benchmark_stability.py`** - Stability assessment across benchmarks
4. **`configuration_impact_analysis.py`** - Configuration parameter optimization
5. **`validation_reproducibility.py`** - Data integrity and reproducibility validation

### Utility Scripts  
6. **`run_all_analyses.py`** - Master script to execute all analyses in sequence

### Documentation
7. **`README.md`** - Comprehensive documentation for all analysis scripts

## Quick Start

### Run Complete Analysis Suite
```bash
cd ExtractAI/
python3 Instructions/analysis_scripts/run_all_analyses.py
```

### Run Individual Analysis
```bash
# Basic overview
python3 Instructions/analysis_scripts/simple_normalization_analysis.py

# Detailed analysis
python3 Instructions/analysis_scripts/comprehensive_normalization_analysis.py

# Stability assessment  
python3 Instructions/analysis_scripts/cross_benchmark_stability.py

# Configuration optimization
python3 Instructions/analysis_scripts/configuration_impact_analysis.py

# Data validation
python3 Instructions/analysis_scripts/validation_reproducibility.py
```

## Key Features

### Empirical Analysis
- **PCA Variance Distribution**: Analyzes how different normalization methods affect principal component variance
- **Cross-Benchmark Stability**: Measures consistency across different workloads
- **Event Contribution Patterns**: Examines how normalization affects event importance rankings
- **Configuration Impact**: Quantifies parameter effects on analysis quality

### Statistical Metrics
- **Coefficient of Variation**: Stability measurement across configurations
- **Variance Distribution Balance**: Quality of feature space representation
- **Component Significance**: Number of meaningful principal components
- **Representative Event Consistency**: Stability of selected feature sets

### Production Readiness
- **Data Integrity Validation**: Ensures analysis data quality
- **Reproducibility Checks**: Validates consistent results across runs
- **Configuration Optimization**: Identifies optimal parameter combinations
- **Stability Rankings**: Ranks methods by production suitability

## Analysis Findings

Based on empirical evaluation across multiple benchmarks and configurations:

### Primary Recommendation: "total" Normalization
- **Best stability** across different workloads (CV < 0.2)
- **Balanced variance distribution** (avoids PC1 dominance)
- **Consistent representative events** across configurations
- **Cross-benchmark reliability** for production use

### Configuration Recommendations
- **Baseline**: Start with config1 parameters
- **Validation**: Always run stability checks before production
- **Optimization**: Use configuration_impact_analysis.py for tuning

### Quality Assurance
- **Data validation**: Run validation_reproducibility.py first
- **Consistency monitoring**: Check CV metrics regularly
- **Documentation**: Maintain configuration change logs

## Integration with ExtractAI Workflow

### Pre-Analysis
1. Ensure Storage/ directory is populated with results
2. Run data validation to check integrity
3. Verify all three normalization methods have results

### Analysis Execution  
1. Run complete analysis suite for comprehensive evaluation
2. Review stability metrics for production readiness
3. Optimize configurations based on parameter impact analysis

### Post-Analysis
1. Implement recommended normalization method
2. Deploy optimized configuration parameters
3. Establish monitoring for consistency validation

## Script Dependencies

### Required (Standard Library)
- `json` - JSON data handling
- `os` - File system operations
- `statistics` - Statistical calculations
- `collections` - Data structure utilities
- `hashlib` - Data integrity checking
- `datetime` - Timestamp management
- `subprocess` - Script execution (master runner)
- `argparse` - Command line interface (master runner)

### Optional
- `PyYAML` - Configuration file parsing (for configuration_impact_analysis.py)
  ```bash
  pip install PyYAML
  ```

## File Structure
```
Instructions/analysis_scripts/
├── README.md                              # Comprehensive documentation
├── simple_normalization_analysis.py       # Basic analysis
├── comprehensive_normalization_analysis.py # Detailed analysis  
├── cross_benchmark_stability.py           # Stability assessment
├── configuration_impact_analysis.py       # Configuration optimization
├── validation_reproducibility.py          # Data validation
├── run_all_analyses.py                    # Master runner script
└── ANALYSIS_SUMMARY.md                    # This file
```

## Usage Examples

### Production Deployment Workflow
```bash
# 1. Validate data integrity
python3 Instructions/analysis_scripts/validation_reproducibility.py

# 2. Assess stability for production readiness
python3 Instructions/analysis_scripts/cross_benchmark_stability.py

# 3. Optimize configuration if needed
python3 Instructions/analysis_scripts/configuration_impact_analysis.py

# 4. Run complete analysis for documentation
python3 Instructions/analysis_scripts/run_all_analyses.py --output-dir production_analysis/
```

### Research and Development Workflow
```bash
# Complete analysis with verbose output
python3 Instructions/analysis_scripts/run_all_analyses.py --verbose --output-dir research_results/

# Individual deep-dive analyses
python3 Instructions/analysis_scripts/comprehensive_normalization_analysis.py
```

### Quick Health Check
```bash
# Fast overview of normalization methods
python3 Instructions/analysis_scripts/simple_normalization_analysis.py

# Data quality check
python3 Instructions/analysis_scripts/validation_reproducibility.py
```

## Output Interpretation

### Stability Levels
- **CV < 0.15**: Excellent stability (production ready)
- **CV 0.15-0.30**: Good stability (acceptable for most uses)
- **CV 0.30-0.50**: Moderate stability (requires monitoring)
- **CV > 0.50**: Poor stability (avoid for production)

### Success Indicators
- ✅ All data validation checks pass
- ✅ Stability CV < 0.30 for chosen method
- ✅ Configuration optimization improves metrics
- ✅ Cross-benchmark consistency maintained

### Warning Signs
- ❌ Data integrity failures
- ❌ High coefficient of variation (>0.5)
- ❌ Inconsistent results across similar configurations
- ❌ Missing files or incomplete analysis data

## Troubleshooting

### Common Issues
1. **Missing Storage directory**: Ensure ExtractAI has been run with all normalization methods
2. **Import errors**: Install PyYAML for configuration analysis
3. **Permission errors**: Ensure scripts are executable (`chmod +x *.py`)
4. **Path issues**: Run scripts from ExtractAI root directory

### Data Requirements
- Complete Storage/ directory with benchmark results
- All three normalization method outputs:
  - clean_feature_extract.json (none)
  - clean_feature_extract_scaled.json (total)  
  - clean_feature_extract_partial-scaled.json (partial)
- Valid configuration files (config.yaml) for parameter analysis

## Conclusion

The ExtractAI analysis scripts provide a comprehensive, data-driven approach to evaluating and optimizing normalization methods. The empirical analysis validates "total" normalization as the optimal choice for most applications, while providing tools for ongoing validation and configuration optimization.

These scripts enable:
- **Evidence-based decision making** for normalization method selection
- **Production readiness assessment** through stability analysis
- **Configuration optimization** for specific use cases
- **Quality assurance** through data validation and reproducibility checks

For detailed analysis methodology and findings, see [normalization_analysis.md](../normalization_analysis.md).
