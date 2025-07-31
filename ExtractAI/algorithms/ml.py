from sklearn.feature_selection import mutual_info_regression, SequentialFeatureSelector
from sklearn.tree import DecisionTreeRegressor
from sklearn import linear_model
import numpy as np
import pandas as pd 

def sfs_application(data, target, n_features_to_select=2):      # apply the sequential forward selection to the data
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
    
    estimator = DecisionTreeRegressor(random_state=42)  # Added random state for reproducibility
    sfs = SequentialFeatureSelector(estimator, 
                                    n_features_to_select=n_features_to_select,
                                    direction='forward',
                                    scoring="r2", # or "r2" for regression "neg_mean_squared_error"
                                    n_jobs=-1)
    filtered_data = sfs.fit_transform(data, target)
    selected_indices = sfs.get_support(indices=True)
    
    # Validate selected features
    selected_features = data.columns[selected_indices]
    print(f"[FE] ✅ SFS: Selected {len(selected_indices)} features: {list(selected_features)}")
    for i, feat in enumerate(selected_features):
        feat_var = data[feat].var()
        print(f"  {feat}: variance={feat_var:.6f}")
    
    return filtered_data, selected_indices


def mi_application(data, target, n_features_to_select=2):             # apply the mutual information to the data
    # Validate input data
    if data.shape[1] < n_features_to_select:
        print(f"[FE] Warning: Requested {n_features_to_select} features but only {data.shape[1]} available")
        n_features_to_select = data.shape[1]
    
    # Check for zero-variance features
    zero_var_cols = data.var() == 0
    if zero_var_cols.any():
        zero_var_names = data.columns[zero_var_cols].tolist()
        print(f"[FE] Error: MI received zero-variance features: {zero_var_names}")
        raise ValueError(f"Cannot perform MI with zero-variance features: {zero_var_names}")
    
    mi_scores = mutual_info_regression(data, target, random_state=42)
    top_indices = np.argsort(mi_scores)[-n_features_to_select:]
    filtered_data = data.iloc[:, top_indices]
    
    # Validate selected features and show MI scores
    selected_features = data.columns[top_indices]
    print(f"[FE] ✅ MI: Selected {len(top_indices)} features: {list(selected_features)}")
    for i, feat_idx in enumerate(top_indices):
        feat_name = data.columns[feat_idx]
        mi_score = mi_scores[feat_idx]
        feat_var = data.iloc[:, feat_idx].var()
        print(f"  {feat_name}: MI_score={mi_score:.6f}, variance={feat_var:.6f}")
    
    return filtered_data, top_indices

def ml_combined(data, target, n_features_to_select=None): 
    """
    Combined MI + SFS feature selection pipeline.
    First applies MI to reduce features, then SFS for final selection.
    """
    if n_features_to_select is None:
        n_features_to_select = [4, 2]  # Default: MI to 4, then SFS to 2
    
    mi_feats, sfs_feats = n_features_to_select[0], n_features_to_select[1]
    
    # Step 1: Apply MI to reduce feature space
    mi_data, mi_indices = mi_application(data, target, n_features_to_select=mi_feats)
    # Step 2: Apply SFS on MI-reduced features
    final_data, sfs_relative_indices = sfs_application(mi_data, target, n_features_to_select=sfs_feats)
    
    # Convert relative SFS indices back to original feature indices
    final_indices = [mi_indices[i] for i in sfs_relative_indices]
    
    print(f"[FE] ✅ Combined ML: MI selected {len(mi_indices)} features, SFS refined to {len(final_indices)} features")
    
    return final_data, final_indices