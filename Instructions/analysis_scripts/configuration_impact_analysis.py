#!/usr/bin/env python3

"""
Configuration Impact Analysis
============================

This script analyzes how different ExtractAI configurations affect
the performance and behavior of normalization methods.

Usage:
    python3 configuration_impact_analysis.py

Output:
    Analysis of how configuration parameters interact with normalization
    methods and recommendations for optimal configuration selection.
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

def load_config_yaml(filepath):
    """Load configuration YAML data."""
    try:
        import yaml
        with open(filepath, 'r') as f:
            return yaml.safe_load(f)
    except ImportError:
        print("PyYAML not available, skipping config analysis")
        return None
    except Exception as e:
        print(f"Error reading config {filepath}: {e}")
        return None

def configuration_analysis():
    """
    Analyze the impact of different configurations on normalization methods.
    """
    storage_path = "/home/goncalo/ML-perf/ExtractAI/Storage"
    
    if not os.path.exists(storage_path):
        print(f"Storage directory not found: {storage_path}")
        return
    
    print("=== CONFIGURATION IMPACT ANALYSIS ===\n")
    
    benchmarks = ["basicmath_small", "qsort_small", "susanc_small"]
    methods = {
        "none": "clean_feature_extract.json",
        "total": "clean_feature_extract_scaled.json", 
        "partial": "clean_feature_extract_partial-scaled.json"
    }
    
    # Collect configuration and performance data
    config_performance = defaultdict(lambda: defaultdict(list))
    config_details = {}
    
    for benchmark in benchmarks:
        print(f"\nAnalyzing benchmark: {benchmark}")
        benchmark_path = os.path.join(storage_path, benchmark)
        
        if not os.path.exists(benchmark_path):
            continue
        
        # Find all config directories
        configs = [d for d in os.listdir(benchmark_path) 
                  if d.startswith("config") and os.path.isdir(os.path.join(benchmark_path, d))]
        configs.sort()
        
        for config in configs:
            config_path = os.path.join(benchmark_path, config)
            config_file = os.path.join(config_path, "config.yaml")
            
            # Load configuration details
            config_data = load_config_yaml(config_file)
            config_key = f"{benchmark}_{config}"
            
            if config_data:
                config_details[config_key] = config_data
                print(f"  {config}: Loaded configuration")
            else:
                print(f"  {config}: No configuration file")
                continue
            
            # Load performance data for each normalization method
            for method_name, filename in methods.items():
                filepath = os.path.join(config_path, filename)
                
                if os.path.exists(filepath):
                    data = load_json_data(filepath)
                    if data:
                        pca_var = data.get("pca_explained_var", [])
                        rep_events = data.get("representative_events", [])
                        
                        performance_metrics = {
                            "first_pc": pca_var[0] if pca_var else 0,
                            "total_variance": sum(pca_var) if pca_var else 0,
                            "variance_distribution": 1 - (pca_var[0] if pca_var else 0),
                            "num_rep_events": len(rep_events),
                            "components_90": next(
                                (i+1 for i, cv in enumerate([sum(pca_var[:i+1]) for i in range(len(pca_var))]) 
                                 if cv >= 0.9 * sum(pca_var)), len(pca_var)
                            ) if pca_var else 0
                        }
                        
                        config_performance[config_key][method_name] = performance_metrics
    
    # Analyze configuration parameters and their impact
    print(f"\n{'='*70}")
    print("CONFIGURATION PARAMETER ANALYSIS")
    print(f"{'='*70}")
    
    # Extract common configuration parameters
    config_params = set()
    for config_data in config_details.values():
        if config_data:
            config_params.update(config_data.keys())
    
    print(f"Found configuration parameters: {sorted(config_params)}")
    
    # Analyze parameter impact on each normalization method
    for method_name in methods.keys():
        print(f"\n{method_name.upper()} NORMALIZATION - Configuration Impact:")
        print("-" * 60)
        
        # Group configurations by parameter values
        param_groups = defaultdict(lambda: defaultdict(list))
        
        for config_key, config_data in config_details.items():
            if config_key in config_performance and method_name in config_performance[config_key]:
                performance = config_performance[config_key][method_name]
                
                for param in config_params:
                    if param in config_data:
                        param_value = str(config_data[param])
                        param_groups[param][param_value].append(performance)
        
        # Analyze impact of each parameter
        for param, value_groups in param_groups.items():
            if len(value_groups) > 1:  # Only analyze parameters with multiple values
                print(f"\n  Parameter: {param}")
                
                value_means = {}
                for value, performances in value_groups.items():
                    if performances:
                        first_pcs = [p["first_pc"] for p in performances]
                        variance_dists = [p["variance_distribution"] for p in performances]
                        
                        value_means[value] = {
                            "first_pc_mean": statistics.mean(first_pcs),
                            "variance_dist_mean": statistics.mean(variance_dists),
                            "count": len(performances)
                        }
                
                # Display parameter impact
                for value, means in value_means.items():
                    print(f"    {value}: First PC = {means['first_pc_mean']:.4f}, "
                          f"Variance Dist = {means['variance_dist_mean']:.4f} "
                          f"(n={means['count']})")
                
                # Calculate impact strength
                first_pc_values = [means["first_pc_mean"] for means in value_means.values()]
                if len(first_pc_values) > 1:
                    impact_strength = max(first_pc_values) - min(first_pc_values)
                    print(f"    Impact Strength: {impact_strength:.4f}")
    
    # Configuration recommendations
    print(f"\n{'='*70}")
    print("CONFIGURATION RECOMMENDATIONS")
    print(f"{'='*70}")
    
    # Find best performing configurations for each method
    method_best_configs = {}
    
    for method_name in methods.keys():
        best_score = -1
        best_config = None
        
        for config_key, method_data in config_performance.items():
            if method_name in method_data:
                # Score based on variance distribution balance and total variance
                performance = method_data[method_name]
                score = (performance["variance_distribution"] * 0.6 + 
                        performance["total_variance"] * 0.4)
                
                if score > best_score:
                    best_score = score
                    best_config = config_key
        
        method_best_configs[method_name] = (best_config, best_score)
    
    print("\nBest Configuration for Each Method:")
    for method_name, (best_config, score) in method_best_configs.items():
        if best_config:
            print(f"{method_name.upper()}: {best_config} (score: {score:.4f})")
            
            # Show configuration details
            if best_config in config_details and config_details[best_config]:
                config_data = config_details[best_config]
                print(f"  Configuration parameters:")
                for param, value in config_data.items():
                    print(f"    {param}: {value}")
    
    # Cross-method configuration analysis
    print(f"\nCross-Method Configuration Analysis:")
    print("-" * 40)
    
    # Find configurations that work well across multiple methods
    config_scores = defaultdict(list)
    
    for config_key in config_performance.keys():
        for method_name in methods.keys():
            if method_name in config_performance[config_key]:
                performance = config_performance[config_key][method_name]
                score = (performance["variance_distribution"] * 0.6 + 
                        performance["total_variance"] * 0.4)
                config_scores[config_key].append(score)
    
    # Rank configurations by average performance across methods
    config_avg_scores = {
        config: statistics.mean(scores) 
        for config, scores in config_scores.items() 
        if scores
    }
    
    ranked_configs = sorted(config_avg_scores.items(), key=lambda x: x[1], reverse=True)
    
    print("\nTop Configurations (averaged across all methods):")
    for rank, (config, avg_score) in enumerate(ranked_configs[:5], 1):
        print(f"{rank}. {config}: Average score = {avg_score:.4f}")
        
        if config in config_details and config_details[config]:
            key_params = {k: v for k, v in config_details[config].items() 
                         if k in ['n_events', 'min_correlation', 'pca_components']}  # Common important params
            print(f"   Key parameters: {key_params}")
    
    print(f"""

CONFIGURATION RECOMMENDATIONS:

1. For maximum cross-method compatibility:
   Use configuration: {ranked_configs[0][0] if ranked_configs else 'N/A'}

2. Method-specific optimization:
   - TOTAL normalization works best with: {method_best_configs.get('total', ['N/A'])[0]}
   - NONE normalization works best with: {method_best_configs.get('none', ['N/A'])[0]}
   - PARTIAL normalization works best with: {method_best_configs.get('partial', ['N/A'])[0]}

3. Key insights:
   - Configuration choice has significant impact on results
   - Some parameters are more critical than others
   - Cross-benchmark consistency should be considered

Recommendation: Test configurations on representative workloads before production use.
""")

if __name__ == "__main__":
    configuration_analysis()
