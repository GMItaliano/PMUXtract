from sklearn.feature_selection import mutual_info_regression, SequentialFeatureSelector
import numpy as np
import pandas as pd 
from ExtractAI.helper import normalize 
from sklearn import preprocessing

from sklearn.linear_model import Lasso, Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR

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
    
    # estimator = HistGradientBoostingRegressor(
    #                                         max_depth=5,        # Moderate depth to avoid overfitting small dataset
    #                                         max_iter=300,       # Enough boosting iterations for convergence
    #                                         learning_rate=0.05, # Conservative learning rate for stability
    #                                         l2_regularization=0.1, # Helps small dataset stability
    #                                         random_state=42)  # Added random state for reproducibility

    estimator = DecisionTreeRegressor(max_depth=5, random_state=42)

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


#### Main function to run the feature selection

def apply_ml_relevant_features(data, config, baseline_metric="ev_value", base_feats=4, logger=None):
        """
        Enhanced ML feature selection that identifies statistical features most predictive of interference impact.
        
        Uses supervised learning to find which event statistics (mean, variance, etc.) best predict 
        how much interference affects each performance event.
            
        Note: Uses baseline_metric (ev_value) as target, but all statistical features as predictors.
            This approach learns: "Which statistical patterns best predict ev_value changes?"
        """

        use_mi = config.get("use_mi", False)
        use_sfs = config.get("use_sfs", True)
        #use_variance_aware_target = config.get("variance_aware_target", True)
        
        # Validation
        if data.empty:
            raise ValueError("Input data is empty")
        if baseline_metric not in data.columns:
            raise ValueError(f"Baseline metric '{baseline_metric}' not found in data columns")
        
        # Separate baseline and interference data
        df_baseline = data[data["scenario"] == "solo"].copy()
        df_interference = data[data["scenario"] != "solo"].copy()
        
        if df_baseline.empty:
            raise ValueError("No baseline ('solo') scenario found in data")
        if df_interference.empty:
            raise ValueError("No interference scenarios found in data")
        
        print(f"[FE] ML Feature Selection: {len(df_baseline)} baseline samples, {len(df_interference)} interference samples")
        
        # Create baseline lookup with better error handling
        baseline_dict = {}
        for _, row in df_baseline.iterrows():
            ev_name = row["ev_name"]
            baseline_value = row[baseline_metric]
            if pd.isna(baseline_value):
                print(f"[FE] Warning: NaN baseline value for event {ev_name}")
                continue
            baseline_dict[ev_name] = baseline_value
        
        print(f"[FE] Created baseline lookup for {len(baseline_dict)} events")
        
        # Enhanced target variable creation
        interference_impacts = []
        valid_rows = []
        variance_impacts = [] 
        
        for idx, row in df_interference.iterrows():
            ev_name = row["ev_name"]
            if ev_name not in baseline_dict:
                continue
                
            baseline_val = baseline_dict[ev_name]
            current_val = row[baseline_metric]
            
            if pd.isna(current_val) or pd.isna(baseline_val) or baseline_val == 0:
                print(f"[FE] Warning: Invalid interference measurement for event {ev_name}")
                continue
            
            relative_impact = current_val / baseline_val
            interference_impacts.append(relative_impact)
            valid_rows.append(idx)
        
        if len(interference_impacts) == 0:
            raise ValueError("No valid interference impact measurements found")
        
        # Filter to valid rows only
        df_interference_valid = df_interference.loc[valid_rows].copy()
        target = np.array(interference_impacts)
        
        print(f"[FE] Created {len(target)} valid interference impact measurements")
        print(f"[FE] Target statistics: mean={target.mean():.3f}, std={target.std():.3f}, range=[{target.min():.3f}, {target.max():.3f}]")
       
        # Prepare features matrix (remove metadata columns)
        metadata_cols = ["scenario", "ev_name", "ev_number"]
        feature_cols = [col for col in df_interference_valid.columns if col not in metadata_cols]
        features_df = df_interference_valid[feature_cols].copy()
        metadata_df = df_interference_valid[metadata_cols].copy()
        
        # Handle missing values
        if features_df.isnull().any().any():
            print(f"[FE] Warning: Found NaN values in features, filling with median")
            features_df = features_df.fillna(features_df.median())
        
        # Critical Fix: Remove zero-variance and near-zero-variance features
        feature_variances = features_df.var()
        low_variance_features = feature_variances[feature_variances < 0.001].index.tolist()
        
        if low_variance_features:
            print(f"[FE] Warning: Removing {len(low_variance_features)} zero/low-variance features: {low_variance_features}")
            features_df = features_df.drop(columns=low_variance_features)
        
        # Additional check: Remove features that are constant (all same value)
        constant_features = []
        for col in features_df.columns:
            if features_df[col].nunique() <= 1:
                constant_features.append(col)
        
        if constant_features:
            print(f"[FE] Warning: Removing {len(constant_features)} constant features: {constant_features}")
            features_df = features_df.drop(columns=constant_features)
        
        # Check if we still have enough features
        if features_df.shape[1] == 0:
            raise ValueError("No valid features remaining after filtering zero-variance and constant features")
        
        print(f"[FE] Feature matrix shape after cleaning: {features_df.shape}")
        print(f"[FE] Remaining features: {list(features_df.columns)}")
        print(f"[FE] Feature statistics:")
        for col in features_df.columns:
            col_stats = features_df[col]
            print(f"  {col}: min={col_stats.min():.3f}, max={col_stats.max():.3f}, var={col_stats.var():.6f}")
        
        print(f"[FE] Available features: {list(features_df.columns)}")
        
        # Validate target for supervised methods
        if use_mi and len(target) == 0:
            raise ValueError("Target variable is empty - cannot perform supervised feature selection")
        
        # Apply feature selection with improved logic
        try:
            if use_mi and use_sfs:
                # Fixed: Use different feature counts for MI and SFS
                mi_feats = config.get("mi_feats", base_feats)
                sfs_feats = config.get("sfs_feats", base_feats // 2)
                end_filt_data, end_indices = ml_combined(features_df, target, 
                                                            n_features_to_select=[mi_feats, sfs_feats])
            elif use_mi:
                mi_feats = config.get("mi_feats", base_feats)
                end_filt_data, end_indices = mi_application(features_df, target, 
                                                                n_features_to_select=mi_feats)
            else:  # SFS only
                sfs_feats = config.get("sfs_feats", base_feats)
                end_filt_data, end_indices = sfs_application(features_df, target, 
                                                                n_features_to_select=sfs_feats)
        except Exception as e:
            print(f"[FE] Error in feature selection: {e}")
            # Fallback: use variance-based selection
            print(f"[FE] Falling back to variance-based feature selection")
            feature_variances = features_df.var()
            top_var_indices = feature_variances.nlargest(base_feats).index
            end_indices = [features_df.columns.get_loc(col) for col in top_var_indices]
            end_filt_data = features_df.iloc[:, end_indices]
        
        filtered_stats = [features_df.columns[i] for i in end_indices]
        final_dataset = pd.concat([metadata_df.reset_index(drop=True), 
                                   features_df.reset_index(drop=True)], axis=1)
        
        # Enhanced logging
        method_name = "MI + SFS" if (use_mi and use_sfs) else "MI" if use_mi else "SFS"
        logger.info(f"====== ML Relevant Features by {method_name} ====== ")
        logger.info(f"#### Input: {features_df.shape[0]} samples, {features_df.shape[1]} features ####")
        logger.info(f"#### Output: {len(end_indices)} selected features ####")
        logger.info(f"#### Selected Features: {filtered_stats} ####")
        logger.info(f"#### Feature Indices: {end_indices} ####")
        logger.info(f"#### Target Impact Range: [{target.min():.3f}, {target.max():.3f}] ####")
        logger.info(f"#### Target Impact Average: [{target.mean():.3f}] ####")
        logger.info(f"====== END ====== ")

        return final_dataset, end_indices, filtered_stats
