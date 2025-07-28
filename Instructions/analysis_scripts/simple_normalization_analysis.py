#!/usr/bin/env python3

"""
Simple Normalization Analysis Script
===================================

This script provides a basic analysis of the three normalization methods
(none, total, partial) across different benchmarks in the Storage folder.

Usage:
    python3 simple_normalization_analysis.py

Output:
    Console output showing key metrics for each normalization method
    across all available benchmarks.
"""

import json
import os

def simple_analysis():
    """
    Analyze the three normalization methods across available benchmarks.
    Provides basic metrics comparison for each method.
    """
    storage_path = "/home/goncalo/ML-perf/ExtractAI/Storage"
    
    # Check if directory exists
    if not os.path.exists(storage_path):
        print(f"Storage directory not found: {storage_path}")
        return
    
    print("=== NORMALIZATION METHOD ANALYSIS ===\n")
    
    benchmarks = ["basicmath_small", "qsort_small", "susanc_small"]
    methods = {
        "none": "clean_feature_extract.json",
        "total": "clean_feature_extract_scaled.json",
        "partial": "clean_feature_extract_partial-scaled.json"
    }
    
    for benchmark in benchmarks:
        print(f"BENCHMARK: {benchmark.upper()}")
        print("-" * 40)
        
        config_path = os.path.join(storage_path, benchmark, "config1")
        
        if not os.path.exists(config_path):
            print(f"Config path not found: {config_path}")
            continue
        
        method_results = {}
        
        for method_name, filename in methods.items():
            filepath = os.path.join(config_path, filename)
            
            if os.path.exists(filepath):
                try:
                    with open(filepath, 'r') as f:
                        data = json.load(f)
                    
                    pca_var = data.get("pca_explained_var", [])
                    top_events = data.get("pca_top_events", [])
                    rep_events = data.get("representative_events", [])
                    
                    method_results[method_name] = {
                        "pca_variance": pca_var,
                        "first_pc": pca_var[0] if pca_var else 0,
                        "total_variance": sum(pca_var) if pca_var else 0,
                        "num_components": len([v for v in pca_var if v > 0.01]),
                        "top_event": top_events[0].get("ev_name", "") if top_events else "",
                        "top_contribution": top_events[0].get("avg_contribution", 0) if top_events else 0,
                        "num_rep_events": len(rep_events)
                    }
                    
                except Exception as e:
                    print(f"Error reading {filepath}: {e}")
            else:
                print(f"File not found: {filepath}")
        
        # Display results for this benchmark
        for method_name, results in method_results.items():
            print(f"\n{method_name.upper()} Normalization:")
            print(f"  First PC Variance: {results['first_pc']:.4f}")
            print(f"  Total Variance: {results['total_variance']:.4f}")
            print(f"  Components >1%: {results['num_components']}")
            print(f"  Top Event: {results['top_event']}")
            print(f"  Top Contribution: {results['top_contribution']:.2f}")
            print(f"  Representative Events: {results['num_rep_events']}")
        
        print("\n" + "=" * 50 + "\n")

if __name__ == "__main__":
    simple_analysis()
