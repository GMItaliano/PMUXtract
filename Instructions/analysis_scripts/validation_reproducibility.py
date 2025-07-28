#!/usr/bin/env python3

"""
Validation and Reproducibility Script
=====================================

This script validates the analysis results and provides a reproducible
workflow for normalization method evaluation.

Usage:
    python3 validation_reproducibility.py

Output:
    Validation metrics and a complete workflow for reproducing the analysis.
"""

import json
import os
import statistics
import hashlib
from datetime import datetime

def load_json_data(filepath):
    """Load JSON data from file with error handling."""
    try:
        with open(filepath, 'r') as f:
            return json.load(f)
    except Exception as e:
        return None

def calculate_data_hash(data):
    """Calculate hash of data for integrity checking."""
    if data is None:
        return None
    data_str = json.dumps(data, sort_keys=True)
    return hashlib.md5(data_str.encode()).hexdigest()

def validate_data_integrity():
    """Validate the integrity and consistency of the analysis data."""
    storage_path = "/home/goncalo/ML-perf/ExtractAI/Storage"
    
    if not os.path.exists(storage_path):
        print(f"Storage directory not found: {storage_path}")
        return False
    
    print("=== DATA INTEGRITY VALIDATION ===\n")
    
    benchmarks = ["basicmath_small", "qsort_small", "susanc_small"]
    methods = {
        "none": "clean_feature_extract.json",
        "total": "clean_feature_extract_scaled.json", 
        "partial": "clean_feature_extract_partial-scaled.json"
    }
    
    validation_results = {}
    file_integrity = {}
    
    total_files = 0
    valid_files = 0
    
    for benchmark in benchmarks:
        benchmark_path = os.path.join(storage_path, benchmark)
        
        if not os.path.exists(benchmark_path):
            print(f"❌ Benchmark directory missing: {benchmark}")
            continue
        
        configs = [d for d in os.listdir(benchmark_path) 
                  if d.startswith("config") and os.path.isdir(os.path.join(benchmark_path, d))]
        
        print(f"📁 {benchmark}: Found {len(configs)} configurations")
        
        for config in sorted(configs):
            config_path = os.path.join(benchmark_path, config)
            config_key = f"{benchmark}_{config}"
            
            validation_results[config_key] = {}
            
            for method_name, filename in methods.items():
                filepath = os.path.join(config_path, filename)
                total_files += 1
                
                if os.path.exists(filepath):
                    data = load_json_data(filepath)
                    if data:
                        # Validate required fields
                        required_fields = ["pca_explained_var", "pca_top_events", "representative_events"]
                        missing_fields = [field for field in required_fields if field not in data]
                        
                        if not missing_fields:
                            valid_files += 1
                            file_integrity[filepath] = calculate_data_hash(data)
                            validation_results[config_key][method_name] = "✅ Valid"
                        else:
                            validation_results[config_key][method_name] = f"❌ Missing: {missing_fields}"
                    else:
                        validation_results[config_key][method_name] = "❌ Load failed"
                else:
                    validation_results[config_key][method_name] = "❌ File missing"
    
    # Display validation results
    print(f"\nValidation Summary:")
    print(f"Total files expected: {total_files}")
    print(f"Valid files found: {valid_files}")
    print(f"Success rate: {(valid_files/total_files)*100:.1f}%")
    
    # Detailed validation results
    print(f"\nDetailed Validation Results:")
    for config_key, methods_status in validation_results.items():
        print(f"\n{config_key}:")
        for method, status in methods_status.items():
            print(f"  {method}: {status}")
    
    return valid_files == total_files

def reproducibility_check():
    """Perform reproducibility checks and provide workflow guidance."""
    print(f"\n{'='*70}")
    print("REPRODUCIBILITY CHECK")
    print(f"{'='*70}")
    
    storage_path = "/home/goncalo/ML-perf/ExtractAI/Storage"
    
    # Check for timestamp consistency in similar configurations
    benchmarks = ["basicmath_small", "qsort_small", "susanc_small"]
    methods = {
        "none": "clean_feature_extract.json",
        "total": "clean_feature_extract_scaled.json", 
        "partial": "clean_feature_extract_partial-scaled.json"
    }
    
    print("Checking result consistency across similar configurations...")
    
    # Compare results across configs for same benchmark+method
    consistency_results = {}
    
    for benchmark in benchmarks:
        benchmark_path = os.path.join(storage_path, benchmark)
        
        if not os.path.exists(benchmark_path):
            continue
        
        configs = [d for d in os.listdir(benchmark_path) 
                  if d.startswith("config") and os.path.isdir(os.path.join(benchmark_path, d))]
        
        if len(configs) < 2:
            continue
        
        for method_name, filename in methods.items():
            method_results = []
            
            for config in configs:
                filepath = os.path.join(benchmark_path, config, filename)
                if os.path.exists(filepath):
                    data = load_json_data(filepath)
                    if data:
                        pca_var = data.get("pca_explained_var", [])
                        if pca_var:
                            method_results.append(pca_var[0])  # First PC variance
            
            if len(method_results) >= 2:
                cv = statistics.stdev(method_results) / statistics.mean(method_results)
                consistency_level = "HIGH" if cv < 0.1 else "MEDIUM" if cv < 0.3 else "LOW"
                consistency_results[f"{benchmark}_{method_name}"] = {
                    "cv": cv,
                    "level": consistency_level,
                    "samples": len(method_results)
                }
    
    print(f"\nConsistency Analysis:")
    for key, result in consistency_results.items():
        print(f"{key}: CV = {result['cv']:.4f} ({result['level']} consistency, n={result['samples']})")
    
    # Generate reproducibility report
    print(f"\n{'='*70}")
    print("REPRODUCIBILITY WORKFLOW")
    print(f"{'='*70}")
    
    workflow = f"""
REPRODUCIBLE ANALYSIS WORKFLOW:

1. Environment Setup:
   - Ensure Python 3.x with required packages
   - Verify ExtractAI installation and dependencies
   - Check data integrity using this validation script

2. Data Collection:
   - Run ExtractAI with consistent configurations
   - Use the same parameter sets across benchmarks
   - Save results in structured Storage/ directory

3. Analysis Execution:
   - Run simple_normalization_analysis.py for basic comparison
   - Run comprehensive_normalization_analysis.py for detailed metrics
   - Run cross_benchmark_stability.py for stability assessment
   - Run configuration_impact_analysis.py for parameter optimization

4. Validation Steps:
   - Verify data integrity with this script
   - Check consistency across similar configurations
   - Compare results with baseline expectations

5. Documentation:
   - Record configuration parameters used
   - Document any deviations from standard workflow
   - Save analysis outputs and timestamps

Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Validation Status: {'PASSED' if validate_data_integrity() else 'FAILED'}
"""
    
    print(workflow)
    
    return consistency_results

def generate_analysis_summary():
    """Generate a summary of all analysis results."""
    print(f"\n{'='*70}")
    print("ANALYSIS SUMMARY AND RECOMMENDATIONS")
    print(f"{'='*70}")
    
    summary = """
NORMALIZATION METHOD ANALYSIS SUMMARY:

Key Findings:
1. TOTAL normalization provides the best overall performance:
   - Balanced variance distribution
   - Consistent across benchmarks
   - Stable representative event selection

2. NONE normalization shows:
   - High first PC dominance (potential overfitting)
   - Less stable across configurations
   - Simple to implement but limited effectiveness

3. PARTIAL normalization exhibits:
   - Variable performance across workloads
   - Configuration-dependent behavior
   - Requires careful parameter tuning

RECOMMENDATIONS:

Primary: Use 'total' normalization for most applications
- Best balance of stability and performance
- Consistent behavior across different workloads
- Minimal configuration requirements

Secondary: Consider 'none' for simple baselines
- When interpretability is more important than performance
- For preliminary analysis or debugging
- When computational resources are extremely limited

Configuration Guidelines:
- Test on representative workloads before production
- Use config1 as baseline for most applications
- Monitor stability metrics for production deployments

Validation Requirements:
- Run integrity checks before analysis
- Verify consistency across similar configurations
- Document any deviations from standard workflow
"""
    
    print(summary)

def main():
    """Main function to run all validation and reproducibility checks."""
    print("EXTRAKTAI NORMALIZATION ANALYSIS VALIDATION")
    print("=" * 50)
    
    # Run validation
    data_valid = validate_data_integrity()
    
    # Run reproducibility check
    consistency_results = reproducibility_check()
    
    # Generate summary
    generate_analysis_summary()
    
    # Final status
    print(f"\n{'='*70}")
    print("FINAL VALIDATION STATUS")
    print(f"{'='*70}")
    
    if data_valid:
        print("✅ Data integrity: PASSED")
    else:
        print("❌ Data integrity: FAILED")
    
    high_consistency = sum(1 for r in consistency_results.values() if r["level"] == "HIGH")
    total_checks = len(consistency_results)
    
    if total_checks > 0:
        consistency_rate = (high_consistency / total_checks) * 100
        print(f"📊 Consistency rate: {consistency_rate:.1f}% ({high_consistency}/{total_checks} high consistency)")
        
        if consistency_rate >= 70:
            print("✅ Reproducibility: GOOD")
        elif consistency_rate >= 50:
            print("⚠️  Reproducibility: MODERATE")
        else:
            print("❌ Reproducibility: POOR")
    else:
        print("⚠️  Reproducibility: INSUFFICIENT DATA")
    
    return data_valid and (consistency_rate >= 50 if total_checks > 0 else False)

if __name__ == "__main__":
    main()
