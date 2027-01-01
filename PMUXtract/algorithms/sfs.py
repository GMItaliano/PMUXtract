import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import cross_val_score, KFold
import matplotlib.patches as mpatches

# --- Helper Functions ---
def _pretty(name: str):
    """Normalizes and shortens feature names for better plot readability."""
    name = str(name).replace("l1d_", "L1D ").replace("cpu_", "CPU ").replace("cycles", "cycles")
    return name.replace("inst_", "Inst ").replace("_occ", " occ")

def _tag_from_scaled(scaled):
    """Helper for filename tagging based on scaling status."""
    if scaled is True:  return "scaled"
    if scaled is False: return "raw"
    if isinstance(scaled, str) and scaled.strip(): return scaled
    return ""

def _short_ticks(labels, max_chars=16):
    """Truncates long tick labels to prevent crowding."""
    return [lbl if len(lbl) <= max_chars else (lbl[:max_chars-1] + "…") for lbl in labels]

# --- Plotting Functions ---
def plot_sfs_path(sfs_history: list, out_dir: str, bench: str, metric_name='R²'):
    """
    Plots the SFS path showing the marginal gain of each added feature and the cumulative score.
    """
    os.makedirs(out_dir, exist_ok=True)
    if not sfs_history:
        print("SFS history is empty. Cannot generate plot.")
        return

    scores = [d['score'] for d in sfs_history]
    labels = [d.get('added', '') for d in sfs_history]
    ks = [d['k'] for d in sfs_history]
    
    # Calculate the change in score for each step
    score_changes = [scores[0]] + [scores[i] - scores[i-1] for i in range(1, len(scores))]
    
    # Find the top 3 features based on the magnitude of score change
    top_n_highlight = 3
    top_n_indices = np.argsort(np.abs(score_changes))[::-1][:top_n_highlight]
    
    plt.figure(figsize=(12, 8), dpi=300)
    
    # Create the bar graph for score changes
    colors = ['#1f77b4'] * len(labels)
    for i in top_n_indices:
        colors[i] = '#d62728'  # Use a different color for top features
        
    plt.bar(range(len(labels)), score_changes, color=colors, alpha=0.7, label='Change in Score')
    
    # Create a line plot for the cumulative score
    plt.plot(range(len(labels)), scores, marker='o', linestyle='-', color='black', label=f'Cumulative Score ({metric_name})', zorder=5)
    
    # Add annotations and labels
    for i, (change, score, label) in enumerate(zip(score_changes, scores, labels)):
        plt.text(i, change + 0.005 if change >= 0 else change - 0.005, f"{change:+.3f}", ha='center', va='bottom' if change >= 0 else 'top', fontsize=8)
        plt.text(i, score, f"{_pretty(label)}", ha='center', va='bottom', rotation=45, fontsize=8)
    
    plt.xlabel("Step in SFS (Feature Added)", fontsize=12)
    plt.ylabel("Change in Cross-Validation Score", fontsize=12)
    plt.title(f"SFS Path: Impact of Each Feature Added — {bench}", fontsize=14)
    plt.xticks(range(len(labels)), [f'Step {i+1}' for i in range(len(labels))])
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    
    # Create a custom legend
    highlight_patch = mpatches.Patch(color='#d62728', label=f'Top {top_n_highlight} Features')
    base_patch = mpatches.Patch(color='#1f77b4', label='Other Features')
    
    plt.legend(handles=[highlight_patch, base_patch, plt.Line2D([], [], color='black', marker='o', linestyle='-', label=f'Cumulative Score ({metric_name})')])

    plt.tight_layout()
    fn = os.path.join(out_dir, f'{bench}_sfs_path.png')
    plt.savefig(fn, dpi=300)
    plt.close()
    print(f"[PLOTS] SFS path plot saved: {fn}")

# The core SFS application function
def sfs_application(
    data: pd.DataFrame,
    target: np.ndarray,
    n_features_to_select: int = 2,
    estimator=None,
    cv: int = 5,
    out_dir: str = None,
    bench_name: str = None,
):
    """
    Performs Sequential Forward Selection manually to generate a history for plotting.
    This implementation mimics scikit-learn's behavior while logging each step.
    """
    # Validate input data
    if data.shape[1] < n_features_to_select:
        print(f"[FE] Warning: Requested {n_features_to_select} features but only {data.shape[1]} available")
        n_features_to_select = data.shape[1]

    # Check for zero-variance features
    zero_var_cols = data.var() == 0
    if zero_var_cols.any():
        zero_var_names = data.columns[zero_var_cols].tolist()
        print(f"[FE] Error: SFS received zero-variance features: {zero_var_names}")
        raise ValueError(f"Cannot perform SFS with zero-variance features: {zero_var_names}")

    if estimator is None:
        estimator = DecisionTreeRegressor(max_depth=5, random_state=42)
    
    selected_features = []
    remaining_features = list(data.columns)
    history = []
    
    # KFold for cross-validation for reproducibility
    splitter = KFold(n_splits=cv, shuffle=True, random_state=42)

    for k in range(1, n_features_to_select + 1):
        best_feature_in_step = None
        best_score_in_step = -np.inf
        
        for feature_to_add in remaining_features:
            current_feature_set = selected_features + [feature_to_add]
            X_temp = data[current_feature_set]
            
            # Use cross_val_score to evaluate the model with the temporary feature set
            scores = cross_val_score(estimator, X_temp, target, scoring="r2", cv=splitter, n_jobs=-1)
            mean_score = np.mean(scores)
            
            if mean_score > best_score_in_step:
                best_score_in_step = mean_score
                best_feature_in_step = feature_to_add
                
        if best_feature_in_step is None:
            # No improvement found, or all features exhausted
            break

        selected_features.append(best_feature_in_step)
        remaining_features.remove(best_feature_in_step)
        
        history.append({
            "k": k,
            "score": best_score_in_step,
            "added": best_feature_in_step,
        })

    # Get the final selected indices and filtered data
    selected_indices = [data.columns.get_loc(c) for c in selected_features]
    filtered_data = data.iloc[:, selected_indices]

    print(f"[FE] ✅ SFS: Selected {len(selected_indices)} features: {selected_features}")
    for feat in selected_features:
        feat_var = data[feat].var()
        print(f"  {feat}: variance={feat_var:.6f}")
        
    # Plot the SFS path if requested
    if out_dir and bench_name:
        try:
            plot_sfs_path(history, out_dir, bench_name, metric_name="R2")
        except Exception as e:
            print(f"[FE] plot_sfs_path failed: {e}")

    return filtered_data, selected_indices, history


# --- Main Execution Block for Testing ---
if __name__ == "__main__":
    # Create a dummy dataset with some features and a target variable
    np.random.seed(42)
    
    num_samples = 100
    
    # Highly relevant features
    f1_relevant = np.random.rand(num_samples) * 5 + 1
    f2_relevant = np.random.randn(num_samples) * 2
    
    # Redundant feature (correlated with f1)
    f3_redundant = f1_relevant * 0.8 + np.random.randn(num_samples) * 0.5
    
    # Irrelevant features (noise)
    f4_noise = np.random.rand(num_samples) * 10
    f5_noise = np.random.rand(num_samples) * 10
    
    # A useless feature with zero variance
    f6_zero_var = np.zeros(num_samples)
    
    # Create a target variable that depends on f1 and f2
    # The more relevant features, the more the target is impacted
    target_var = 5 * f1_relevant + 2 * f2_relevant**2 + np.random.randn(num_samples) * 1.5
    
    feature_data = pd.DataFrame({
        'feature_A': f1_relevant,
        'feature_B': f2_relevant,
        'feature_C': f3_redundant,
        'feature_D': f4_noise,
        'feature_E': f5_noise,
        #'feature_F': f6_zero_var,
    })
    
    print("--- Dummy Data Created ---")
    print(feature_data.head())
    
    # Define parameters for the SFS application
    output_directory = "sfs_plots"
    benchmark_name = "dummy_data_test"
    
    try:
        # Run SFS to select the top 3 features
        selected_data, selected_indices, history = sfs_application(
            data=feature_data,
            target=target_var,
            n_features_to_select=3,
            out_dir=output_directory,
            bench_name=benchmark_name
        )
        
        print("\n--- SFS Application Results ---")
        print("Final Selected Data:")
        print(selected_data.head())
        print("\nSelected Feature Names:")
        print(selected_data.columns.tolist())
        print("\nSFS History:")
        print(pd.DataFrame(history))

    except ValueError as e:
        print(f"\nCaught an error: {e}")
        print("This is expected if a zero-variance feature is present.")