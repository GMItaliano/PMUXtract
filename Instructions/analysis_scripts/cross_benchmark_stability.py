#!/usr/bin/env python3

"""
Cross-Benchmark Stability Analysis
==================================

This script analyzes the stability and consistency of normalization methods
across different benchmarks and configurations.

Usage:
    python3 cross_benchmark_stability.py

Output:
    Stability metrics showing how consistent each normalization method is
    across different workloads and configurations.
"""

import json
import os
import statistics
from collections import defaultdict

def load_json_data(filepath):
    """Load JSON data from file with error handling."""
    try:
        with open(filepath, 'r') as f:
            return json.load(f)
    except Exception as e:
        return None

def calculate_coefficient_of_variation(values):
    """Calculate coefficient of variation (std/mean) for stability measure."""
    if not values or len(values) < 2:
        return 0
    mean_val = statistics.mean(values)
    if mean_val == 0:
        return 0
    return statistics.stdev(values) / mean_val

def stability_analysis():
    """
    Analyze stability and consistency of normalization methods across benchmarks.
    """
    storage_path = "/home/goncalo/ML-perf/ExtractAI/Storage"
    
    if not os.path.exists(storage_path):
        print(f"Storage directory not found: {storage_path}")
        return
    
    print("=== CROSS-BENCHMARK STABILITY ANALYSIS ===\n")
    
    benchmarks = ["basicmath_small", "qsort_small", "susanc_small"]
    methods = {
        "none": "clean_feature_extract.json",
        "total": "clean_feature_extract_scaled.json", 
        "partial": "clean_feature_extract_partial-scaled.json"
    }
    
    # Collect data for stability analysis
    method_data = defaultdict(lambda: defaultdict(list))
    
    for benchmark in benchmarks:
        benchmark_path = os.path.join(storage_path, benchmark)
        
        if not os.path.exists(benchmark_path):
            continue
        
        # Find all config directories
        configs = [d for d in os.listdir(benchmark_path) 
                  if d.startswith("config") and os.path.isdir(os.path.join(benchmark_path, d))]
        
        for config in configs:
            config_path = os.path.join(benchmark_path, config)
            
            for method_name, filename in methods.items():
                filepath = os.path.join(config_path, filename)
                
                if os.path.exists(filepath):
                    data = load_json_data(filepath)
                    if data:
                        pca_var = data.get("pca_explained_var", [])
                        top_events = data.get("pca_top_events", [])
                        rep_events = data.get("representative_events", [])
                        
                        # Store key metrics for stability analysis
                        method_data[method_name]["first_pc"].append(pca_var[0] if pca_var else 0)
                        method_data[method_name]["total_var"].append(sum(pca_var) if pca_var else 0)
                        method_data[method_name]["components_90"].append(
                            next((i+1 for i, cv in enumerate([sum(pca_var[:i+1]) for i in range(len(pca_var))]) 
                                 if cv >= 0.9 * sum(pca_var)), len(pca_var)) if pca_var else 0
                        )
                        method_data[method_name]["rep_events"].append(len(rep_events))
                        
                        if top_events:
                            contributions = [event.get("avg_contribution", 0) for event in top_events]
                            method_data[method_name]["max_contribution"].append(max(contributions) if contributions else 0)
                        else:
                            method_data[method_name]["max_contribution"].append(0)
    
    # Calculate and display stability metrics
    print("STABILITY METRICS (Lower Coefficient of Variation = More Stable)")
    print("=" * 70)
    
    stability_summary = {}
    
    for method_name in methods.keys():
        if method_name not in method_data:
            continue
            
        print(f"\n{method_name.upper()} NORMALIZATION STABILITY:")
        print("-" * 50)
        
        method_stability = {}
        
        for metric_name, values in method_data[method_name].items():
            if values:
                cv = calculate_coefficient_of_variation(values)
                mean_val = statistics.mean(values)
                std_val = statistics.stdev(values) if len(values) > 1 else 0
                
                method_stability[metric_name] = {
                    "cv": cv,
                    "mean": mean_val,
                    "std": std_val,
                    "count": len(values)
                }
                
                print(f"{metric_name.replace('_', ' ').title()}:")
                print(f"  Mean: {mean_val:.4f}")
                print(f"  Std:  {std_val:.4f}")
                print(f"  CV:   {cv:.4f} ({'STABLE' if cv < 0.2 else 'MODERATE' if cv < 0.5 else 'UNSTABLE'})")
                print(f"  Samples: {len(values)}")
                print()
        
        stability_summary[method_name] = method_stability
    
    # Overall stability ranking
    print("\n" + "=" * 70)
    print("OVERALL STABILITY RANKING")
    print("=" * 70)
    
    # Calculate average coefficient of variation for each method
    method_avg_cv = {}
    
    for method_name, metrics in stability_summary.items():
        cvs = [metric_data["cv"] for metric_data in metrics.values() if metric_data["cv"] > 0]
        if cvs:
            method_avg_cv[method_name] = statistics.mean(cvs)
        else:
            method_avg_cv[method_name] = float('inf')
    
    # Sort by stability (lower CV = more stable)
    ranked_methods = sorted(method_avg_cv.items(), key=lambda x: x[1])
    
    print("\nRanking (1 = Most Stable):")
    for rank, (method_name, avg_cv) in enumerate(ranked_methods, 1):
        stability_level = "EXCELLENT" if avg_cv < 0.15 else "GOOD" if avg_cv < 0.3 else "MODERATE" if avg_cv < 0.5 else "POOR"
        print(f"{rank}. {method_name.upper()}: Average CV = {avg_cv:.4f} ({stability_level})")
    
    # Cross-benchmark consistency analysis
    print("\n" + "=" * 70)
    print("CROSS-BENCHMARK CONSISTENCY")
    print("=" * 70)
    
    # Analyze how methods perform across different benchmarks
    benchmark_method_data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    
    for benchmark in benchmarks:
        benchmark_path = os.path.join(storage_path, benchmark)
        
        if not os.path.exists(benchmark_path):
            continue
        
        configs = [d for d in os.listdir(benchmark_path) 
                  if d.startswith("config") and os.path.isdir(os.path.join(benchmark_path, d))]
        
        for config in configs:
            config_path = os.path.join(benchmark_path, config)
            
            for method_name, filename in methods.items():
                filepath = os.path.join(config_path, filename)
                
                if os.path.exists(filepath):
                    data = load_json_data(filepath)
                    if data:
                        pca_var = data.get("pca_explained_var", [])
                        benchmark_method_data[benchmark][method_name]["first_pc"].append(
                            pca_var[0] if pca_var else 0
                        )
    
    # Display benchmark-specific performance
    for method_name in methods.keys():
        print(f"\n{method_name.upper()} - First PC Variance by Benchmark:")
        benchmark_means = []
        
        for benchmark in benchmarks:
            if benchmark in benchmark_method_data and method_name in benchmark_method_data[benchmark]:
                values = benchmark_method_data[benchmark][method_name]["first_pc"]
                if values:
                    mean_val = statistics.mean(values)
                    benchmark_means.append(mean_val)
                    print(f"  {benchmark}: {mean_val:.4f} (n={len(values)})")
                else:
                    print(f"  {benchmark}: No data")
            else:
                print(f"  {benchmark}: No data")
        
        if len(benchmark_means) > 1:
            cross_benchmark_cv = calculate_coefficient_of_variation(benchmark_means)
            print(f"  Cross-benchmark CV: {cross_benchmark_cv:.4f}")
        print()
    
    # Final recommendations
    print("\n" + "=" * 70)
    print("STABILITY-BASED RECOMMENDATIONS")
    print("=" * 70)
    
    print(f"""
Based on stability analysis across {len(benchmarks)} benchmarks:

1. Most Stable Method: {ranked_methods[0][0].upper()}
   - Lowest coefficient of variation: {ranked_methods[0][1]:.4f}
   - Consistent performance across different workloads
   - Reliable for production use

2. Cross-benchmark consistency is crucial for:
   - Multi-workload analysis
   - Comparative studies
   - Production deployment

3. Consider using the most stable method ({ranked_methods[0][0]}) for:
   - Automated analysis pipelines
   - Cross-benchmark comparisons
   - When consistency is more important than absolute performance

Recommendation: Use '{ranked_methods[0][0]}' normalization for maximum stability.
""")

if __name__ == "__main__":
    stability_analysis()
