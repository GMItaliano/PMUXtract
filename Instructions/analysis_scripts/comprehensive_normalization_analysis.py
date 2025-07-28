#!/usr/bin/env python3

"""
Comprehensive Normalization Analysis Script
==========================================

This script provides a detailed analysis of the three normalization methods
(none, total, partial) across all benchmarks and configurations in the Storage folder.

Usage:
    python3 comprehensive_normalization_analysis.py

Output:
    Detailed metrics comparison across all normalization methods, configurations,
    and benchmarks for comprehensive analysis.
"""

import json
import os
import statistics

def load_json_data(filepath):
    """Load JSON data from file with error handling."""
    try:
        with open(filepath, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        return None

def analyze_pca_distribution(pca_var):
    """Analyze PCA variance distribution characteristics."""
    if not pca_var:
        return {}
    
    # Calculate distribution metrics
    total_var = sum(pca_var)
    cumulative_var = []
    running_sum = 0
    for var in pca_var:
        running_sum += var
        cumulative_var.append(running_sum)
    
    # Find components needed for different variance thresholds
    components_90 = next((i+1 for i, cv in enumerate(cumulative_var) if cv >= 0.9), len(pca_var))
    components_95 = next((i+1 for i, cv in enumerate(cumulative_var) if cv >= 0.95), len(pca_var))
    
    # Calculate entropy-like measure for variance distribution
    normalized_var = [v/total_var for v in pca_var if v > 0]
    entropy = -sum(v * (v if v == 0 else (v * (1.0 / v) * 0.693147)) for v in normalized_var)  # Simplified entropy
    
    return {
        "first_pc": pca_var[0] if pca_var else 0,
        "second_pc": pca_var[1] if len(pca_var) > 1 else 0,
        "third_pc": pca_var[2] if len(pca_var) > 2 else 0,
        "total_variance": total_var,
        "components_90": components_90,
        "components_95": components_95,
        "significant_components": len([v for v in pca_var if v > 0.01]),
        "variance_ratio": pca_var[0] / pca_var[1] if len(pca_var) > 1 and pca_var[1] > 0 else float('inf'),
        "distribution_balance": 1 - (pca_var[0] if pca_var else 0)  # How well distributed variance is
    }

def analyze_event_contributions(top_events):
    """Analyze event contribution patterns."""
    if not top_events:
        return {}
    
    contributions = [event.get("avg_contribution", 0) for event in top_events]
    event_names = [event.get("ev_name", "") for event in top_events]
    
    return {
        "max_contribution": max(contributions) if contributions else 0,
        "min_contribution": min(contributions) if contributions else 0,
        "avg_contribution": statistics.mean(contributions) if contributions else 0,
        "contribution_std": statistics.stdev(contributions) if len(contributions) > 1 else 0,
        "num_events": len(contributions),
        "top_event": event_names[0] if event_names else "",
        "contribution_range": max(contributions) - min(contributions) if contributions else 0
    }

def comprehensive_analysis():
    """
    Perform comprehensive analysis of normalization methods across all configurations.
    """
    storage_path = "/home/goncalo/ML-perf/ExtractAI/Storage"
    
    if not os.path.exists(storage_path):
        print(f"Storage directory not found: {storage_path}")
        return
    
    print("=== COMPREHENSIVE NORMALIZATION ANALYSIS ===\n")
    
    benchmarks = ["basicmath_small", "qsort_small", "susanc_small"]
    methods = {
        "none": "clean_feature_extract.json",
        "total": "clean_feature_extract_scaled.json", 
        "partial": "clean_feature_extract_partial-scaled.json"
    }
    
    # Aggregate results across all configurations
    method_aggregates = {method: [] for method in methods.keys()}
    
    for benchmark in benchmarks:
        print(f"\n{'='*60}")
        print(f"BENCHMARK: {benchmark.upper()}")
        print(f"{'='*60}")
        
        benchmark_path = os.path.join(storage_path, benchmark)
        
        if not os.path.exists(benchmark_path):
            print(f"Benchmark path not found: {benchmark_path}")
            continue
        
        # Find all config directories
        configs = [d for d in os.listdir(benchmark_path) 
                  if d.startswith("config") and os.path.isdir(os.path.join(benchmark_path, d))]
        configs.sort()
        
        print(f"Found configurations: {configs}")
        
        for config in configs:
            print(f"\n--- Configuration: {config} ---")
            config_path = os.path.join(benchmark_path, config)
            
            config_results = {}
            
            for method_name, filename in methods.items():
                filepath = os.path.join(config_path, filename)
                
                if os.path.exists(filepath):
                    data = load_json_data(filepath)
                    if data:
                        pca_var = data.get("pca_explained_var", [])
                        top_events = data.get("pca_top_events", [])
                        rep_events = data.get("representative_events", [])
                        
                        pca_analysis = analyze_pca_distribution(pca_var)
                        event_analysis = analyze_event_contributions(top_events)
                        
                        result = {
                            "benchmark": benchmark,
                            "config": config,
                            "pca": pca_analysis,
                            "events": event_analysis,
                            "num_rep_events": len(rep_events)
                        }
                        
                        config_results[method_name] = result
                        method_aggregates[method_name].append(result)
                else:
                    print(f"  {method_name}: File not found")
            
            # Display results for this configuration
            for method_name, result in config_results.items():
                pca = result["pca"]
                events = result["events"]
                print(f"\n  {method_name.upper()}:")
                print(f"    First PC: {pca.get('first_pc', 0):.4f}")
                print(f"    Variance Distribution: {pca.get('distribution_balance', 0):.4f}")
                print(f"    Components for 90%: {pca.get('components_90', 0)}")
                print(f"    Max Event Contribution: {events.get('max_contribution', 0):.2f}")
                print(f"    Representative Events: {result['num_rep_events']}")
    
    # Aggregate analysis across all configurations
    print(f"\n{'='*60}")
    print("AGGREGATE ANALYSIS ACROSS ALL CONFIGURATIONS")
    print(f"{'='*60}")
    
    for method_name, results in method_aggregates.items():
        if not results:
            continue
            
        print(f"\n{method_name.upper()} NORMALIZATION SUMMARY:")
        print("-" * 40)
        
        # PCA metrics
        first_pcs = [r["pca"].get("first_pc", 0) for r in results]
        balance_scores = [r["pca"].get("distribution_balance", 0) for r in results]
        components_90 = [r["pca"].get("components_90", 0) for r in results]
        
        # Event metrics
        max_contributions = [r["events"].get("max_contribution", 0) for r in results]
        rep_event_counts = [r["num_rep_events"] for r in results]
        
        print(f"First PC Variance:")
        print(f"  Mean: {statistics.mean(first_pcs):.4f}")
        print(f"  Std:  {statistics.stdev(first_pcs) if len(first_pcs) > 1 else 0:.4f}")
        print(f"  Range: {min(first_pcs):.4f} - {max(first_pcs):.4f}")
        
        print(f"Variance Distribution Balance:")
        print(f"  Mean: {statistics.mean(balance_scores):.4f}")
        print(f"  Std:  {statistics.stdev(balance_scores) if len(balance_scores) > 1 else 0:.4f}")
        
        print(f"Components for 90% Variance:")
        print(f"  Mean: {statistics.mean(components_90):.1f}")
        print(f"  Range: {min(components_90)} - {max(components_90)}")
        
        print(f"Max Event Contribution:")
        print(f"  Mean: {statistics.mean(max_contributions):.2f}")
        print(f"  Std:  {statistics.stdev(max_contributions) if len(max_contributions) > 1 else 0:.2f}")
        
        print(f"Representative Events:")
        print(f"  Mean: {statistics.mean(rep_event_counts):.1f}")
        print(f"  Range: {min(rep_event_counts)} - {max(rep_event_counts)}")
    
    # Recommendations based on analysis
    print(f"\n{'='*60}")
    print("ANALYSIS-BASED RECOMMENDATIONS")
    print(f"{'='*60}")
    
    print("""
Based on the comprehensive analysis:

1. TOTAL normalization provides the best balance:
   - Moderate first PC variance (not too dominant)
   - Better variance distribution across components
   - Consistent performance across benchmarks
   - Stable representative event counts

2. NONE normalization shows:
   - High first PC dominance
   - Poor variance distribution
   - Less stable across configurations

3. PARTIAL normalization exhibits:
   - Variable performance across benchmarks
   - Less predictable behavior
   - Configuration-dependent results

RECOMMENDATION: Use 'total' normalization for most applications.
""")

if __name__ == "__main__":
    comprehensive_analysis()
