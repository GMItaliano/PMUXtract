import os
import numpy as np
import pandas as pd
import sys
import csv 
from datetime import datetime
from collections import defaultdict
import logging
import glob
import shutil
from math import ceil

# Feature Selection
import networkx as nx
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_regression, SequentialFeatureSelector
from sklearn.tree import DecisionTreeRegressor
from sklearn import linear_model
from sklearn.model_selection import StratifiedKFold  # for classification tasks
from sklearn.preprocessing import RobustScaler
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler

# Store format
import json

# Get the absolute path of the project root
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Add the project root to sys.path
sys.path.append(project_root)

from ExtractAI import data_feats
from ExtractAI.helper import helper
from ExtractAI.helper import plots
from ExtractAI.helper import normalize
from ExtractAI.algorithms import ml as feat_reduction
from ExtractAI.algorithms import pca



PRINT_FLAG = 0

class feature_extraction:
    def __init__(self):
        self.main_dir = ""
        self.wrk_dir = ""
        self.res_dir = ""
        self.log_paths = []
        self.plot_path = ""

        self.base_field_names = ['ev_number', 'ev_name', 'ev_value']
        self.extra_csv_field_names = ['ev_number', 'ev_name', 'ev_value', 'ev_mean', 'ev_variance', 'ev_std_dev', 'ev_min', 'ev_max', 'ev_median', 'ev_skewness', 'ev_kurtosis', 'ev_IQR']
        self.expanded_csv_field_names = ['ev_number', 'ev_name', 'ev_value','ev_min', 'ev_max', "ev_mean", "ev_median", "ev_mode", "ev_variance", "ev_std_dev", "ev_range", "ev_IQR", "ev_mad", "ev_cv", "ev_skewness", "ev_kurtosis", "ev_q1", "ev_q3", "ev_p10", "ev_p90", "ev_geometric_mean", "ev_harmonic_mean"]
        self.field_names = []

        self.fe_config = {}

    def init_feat_extraction(self, paths, config):
        self.fe_config = config
        
        if paths["framework"]:
            self.main_dir = os.path.join(paths["root_dir"], "ExtractAI")
        else:
            self.main_dir = paths["root_dir"]

        if os.path.exists(paths["res_dir"]):
            self.res_dir = paths["res_dir"]
        else:
            self.res_dir = os.path.join(self.main_dir, "ExtractAI/results")
        
        if os.path.exists(paths["wrk_dir"]):
            self.wrk_dir = paths["wrk_dir"]
        elif paths["wrk_dir"] == "" and paths["framework"]:
            self.wrk_dir = os.path.join(paths["root_dir"], "wrkdir")
        else:
            print(f"[FE] ❗ Error: Work directory {paths['wrk_dir']} does not exist or Not enabled the framework. Please check the configuration.")   

    

####################################
### STORE and LOAD Events values ###
####################################

    def store_counter_info(self, new_data, out_file):
        existing_events = set()
        file_exists = os.path.exists(out_file)

        if file_exists:
            with open(out_file, 'r', newline='') as f_in:
                reader = csv.DictReader(f_in, fieldnames=self.field_names)
                next(reader, None)  # Skip header

                for row in reader:
                    if row.get(self.field_names[0]) == self.field_names[0]:
                        continue  # Skip repeated header
                    if "ev_name" in row:
                        existing_events.add(row["ev_name"])
        else:
            os.makedirs(os.path.dirname(out_file), exist_ok=True)

        repeated_events = [row for row in new_data if row["ev_name"] in existing_events]
        print(f"[FE] 🔎 FOUND {len(repeated_events)} repeated events in {out_file}")

        write_mode = 'a' if file_exists else 'w'
        with open(out_file, write_mode, newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=self.field_names)
            if not file_exists:
                writer.writeheader()
            writer.writerows(new_data)

###########################
#### Helper Functions #####
###########################
    
### Understanding the correlation matrix ###
    
    def get_similar_event_pairs(self, corr_matrix, threshold=0.8):
        similar_pairs = []
        events = corr_matrix.index.tolist()
        # Iterate over lower triangle (excluding diagonal)
        for i in range(len(events)):
            for j in range(i+1, len(events)):
                corr_val = corr_matrix.iloc[i, j]
                if corr_val >= threshold:
                    similar_pairs.append((events[i], events[j], corr_val))

        logging.info(f"=== Similar event pairs (corr > {threshold}) ===")
        for e1, e2, corr in similar_pairs:
            logging.info(f"{e1} & {e2}: {corr}")
        logging.info("======= END =======")

        return similar_pairs
    
    def analyze_important_events(self, similar_pairs, event_data):
        """
        Given a correlation matrix and the list of similar event pairs (corr > threshold),
        this function determines which similar events have higher importance based on:
        - Interference impact (relative difference from solo baseline)
        - Variance in interference impact (fluctuation across interference scenarios)
        - Event connectivity (number of times an event appears in high-correlation pairs)
        
        Parameters:
        - similar_pairs: List of tuples (event1, event2, correlation)
        - event_data: DataFrame where columns are ev_names and rows contain ev_values for different setups
        
        Returns:
        - DataFrame ranking events by importance based on interference sensitivity
        """

        events = event_data.columns.tolist()
        importance = pd.DataFrame(index=events)
        
        # Get baseline (solo) values - assuming first row is solo scenario
        baseline_values = event_data.iloc[0]  # Solo scenario should be first
        
        # Calculate relative differences from baseline for each scenario
        relative_differences = pd.DataFrame(index=event_data.index, columns=events)
        
        for scenario_idx in range(len(event_data)):
            for event in events:
                baseline_val = baseline_values[event]
                current_val = event_data.iloc[scenario_idx][event]
                
                if baseline_val != 0:
                    # Relative change: (interference - baseline) / baseline
                    relative_diff = (current_val - baseline_val) / baseline_val
                else:
                    # Handle zero baseline case
                    relative_diff = 0 if current_val == 0 else 1.0
                
                relative_differences.iloc[scenario_idx][event] = relative_diff
        
        # Use absolute relative differences to measure interference impact
        abs_relative_diffs = relative_differences.abs()
        
        # Calculate importance metrics based on interference impact
        importance['interference_impact'] = abs_relative_diffs.mean()  # Average interference impact
        importance['interference_variance'] = abs_relative_diffs.var()  # Variability in interference impact
        
        # Count frequency from similar_pairs
        freq = {event: 0 for event in events}
        for e1, e2, _ in similar_pairs:
            freq[e1] += 1
            freq[e2] += 1
        importance['similarity_count'] = pd.Series(freq)
        
        # Composite score: prioritize events with high interference impact and variance
        importance['score'] = (
            importance['interference_impact'].rank(ascending=False) +
            importance['interference_variance'].rank(ascending=False) +
            importance['similarity_count'].rank(ascending=False)
        )
        importance = importance.sort_values('score', ascending=True) # Lower score = more important as it has more impact


        logging.info(f"=== Event Importance (Interference Impact) ===")
        for event, row in importance.iterrows():
            logging.info(f"{event}: score={row['score']:.2f} (impact={row['interference_impact']:.3f}, var={row['interference_variance']:.3f}, sim={row['similarity_count']})")
        logging.info("======= END =======")

        return importance

    def select_representative_events(self, similar_pairs, importance_df, scaled=None, min_component_size = 2, max_isolated_size = 5, group_keep_ratio=0.4):
        """
        Build a graph where each node is an event, and edges exist between events with correlation > threshold.
        Then, for each connected component, select the event with the highest importance (lowest composite score).
        Returns a list of representative events.
        """
        G = nx.Graph()
        G.add_weighted_edges_from(similar_pairs)
        G.add_nodes_from(importance_df.index)

        logging.info(f"[FE] 🛈 Graph has {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")
        logging.info(f"[FE] 🧩 Found {nx.number_connected_components(G)} connected components.")

        representatives = []
        isolated_scores = []

        for i, component in enumerate(nx.connected_components(G), 1):
            comp_events = list(component)
            missing = [e for e in comp_events if e not in importance_df.index]

            if missing:
                logging.warning(f"[FE] ⚠️ Missing events in importance_df for component {i}: {missing}")
                continue

            comp_df = importance_df.loc[comp_events].sort_values("score", ascending=True)
            comp_size = len(comp_df)

            if comp_size >= min_component_size:
                n_select = max(1, ceil(comp_size * group_keep_ratio))
                selected = comp_df.head(n_select).index.tolist()
                representatives.extend(selected)
                logging.info(f"[FE] ✅ Component {i}: selected top-{n_select} reps from {comp_size} events.")
            else:
                # Save best from isolated/small components
                isolated_scores.append((comp_df.index[0], comp_df.iloc[0]["score"]))
                logging.debug(f"[FE] Small component: kept '{comp_df.index[0]}'")

        # Add best isolated events
        if max_isolated_size:
            top_isolated = [e for e, _ in isolated_scores[:max_isolated_size]]
            representatives.extend(top_isolated)
            logging.info(f"[FE] ➕ Added {len(top_isolated)} best isolated events: {top_isolated}")

        # Final log and visualization
        logging.info(f"[FE] 🎯 Total selected representative events: {len(representatives)}")

        plots.visualize_event_graph_to_file(
            similar_pairs,
            importance_df,
            representatives,
            file_path=self.plot_path,
            scaled=scaled
        )

        return representatives
    



###########################
### Secondary Functions ###
###########################

    # Compute the correlation matrix for each subdirectory and store the plots
    def compute_subdirectory_correlation(self, dict_pm, bench_name, scaled=None):
        """
        For a given subdirectory, read all CSV files, transform each into a Series where
        index = ev_name and value = ev_value (after filtering out 0 values), then compute
        the correlation matrix between events (columns) across all files.
        Returns the correlation matrix.
        """
        rows = []  # To store each CSV file's event values as a Series

        for itype in dict_pm:
            df = dict_pm[itype]
            df = pd.DataFrame(df)
            df.columns = self.field_names  # Expected: ['ev_number', 'ev_name', 'ev_value']

            # Ensure ev_value is numeric
            df["ev_value"] = pd.to_numeric(df["ev_value"], errors="coerce")
        
            # Group by ev_name and take mean if there are duplicates,
            # then convert the result into a Series (index: ev_name, value: ev_value)
            row = df.groupby("ev_name")["ev_value"].sum()
            row = row[(row != 0) & (~row.isna())] # Check if no 0 value is stored
            rows.append(row)

        # Combine all rows into a DataFrame (each row = one file's measurements)
        final_df = pd.DataFrame(rows)
        # Keep only events (columns) that are valid (non-NaN and non-zero) in more than one row
        valid_counts = (final_df.notna() & (final_df != 0)).sum()
        final_df = final_df.loc[:, valid_counts > 1]

        if "ev_name" in final_df.columns:
            final_df = final_df.drop(columns=["ev_name"], errors="ignore")
        # final_df now has columns = event names, rows = individual CSV files

        # Compute the Spearman correlation between events (i.e. between columns)
        corr_matrix = final_df.corr(method=self.fe_config["corr_method"]).round(2)

        self.plot_path = os.path.join(self.res_dir, "plots")
        plots.store_correlations_plots(corr_matrix, self.plot_path, bench_name, scaled=scaled)

        return corr_matrix, final_df

    # apply machine learning to the data to retrieve the most relevant features 
    def apply_ml_relevant_features(self, data, use_mi=False, use_sfs=True, baseline_metric="ev_value", base_feats=4):
        """
        Enhanced ML feature selection that identifies statistical features most predictive of interference impact.
        
        Uses supervised learning to find which event statistics (mean, variance, etc.) best predict 
        how much interference affects each performance event.
        
        Args:
            baseline_metric: Primary metric to measure interference impact (usually 'ev_value')
                           This represents the main performance indicator you want to predict
            
        Returns:
            - filtered_data: Reduced feature matrix
            - feature_indices: Indices of selected features  
            - feature_names: Names of selected features
            
        Note: Uses baseline_metric (ev_value) as target, but all statistical features as predictors.
              This approach learns: "Which statistical patterns best predict ev_value changes?"
        """
        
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
        
        for idx, row in df_interference.iterrows():
            ev_name = row["ev_name"]
            if ev_name not in baseline_dict:
                continue
                
            baseline_val = baseline_dict[ev_name]
            current_val = row[baseline_metric]
            
            if pd.isna(current_val) or pd.isna(baseline_val) or baseline_val == 0:
                continue
            
            # Use relative change instead of absolute difference for better normalization
            relative_impact = (current_val - baseline_val) / abs(baseline_val)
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
        
        # Handle missing values
        if features_df.isnull().any().any():
            print(f"[FE] Warning: Found NaN values in features, filling with median")
            features_df = features_df.fillna(features_df.median())
        
        # Critical Fix: Remove zero-variance and near-zero-variance features
        feature_variances = features_df.var()
        low_variance_features = feature_variances[feature_variances < 1e-8].index.tolist()
        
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
                mi_feats = self.fe_config["machine_learning"].get("mi_feats", base_feats)
                sfs_feats = self.fe_config["machine_learning"].get("sfs_feats", base_feats // 2)
                end_filt_data, end_indices = feat_reduction.ml_combined(features_df, target, 
                                                            n_features_to_select=[mi_feats, sfs_feats])
            elif use_mi:
                mi_feats = self.fe_config["machine_learning"].get("mi_feats", base_feats)
                end_filt_data, end_indices = feat_reduction.mi_application(features_df, target, 
                                                                n_features_to_select=mi_feats)
            else:  # SFS only
                sfs_feats = self.fe_config["machine_learning"].get("sfs_feats", base_feats)
                end_filt_data, end_indices = feat_reduction.sfs_application(features_df, target, 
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
        
        # Enhanced logging
        method_name = "MI + SFS" if (use_mi and use_sfs) else "MI" if use_mi else "SFS"
        logging.info(f"====== ML Relevant Features by {method_name} ====== ")
        logging.info(f"#### Input: {features_df.shape[0]} samples, {features_df.shape[1]} features ####")
        logging.info(f"#### Output: {len(end_indices)} selected features ####")
        logging.info(f"#### Selected Features: {filtered_stats} ####")
        logging.info(f"#### Feature Indices: {end_indices} ####")
        logging.info(f"#### Target Impact Range: [{target.min():.3f}, {target.max():.3f}] ####")
        logging.info(f"====== END ====== ")
        
        return end_filt_data, end_indices, filtered_stats

    # apply the PCA to the data to retrieve the most important features
    def pca_application(self, data, selected_feats):
        """
        Filters data_df to the selected events and applies PCA.
        Enhanced to focus on interference impact by computing differences from baseline.
        Returns the transformed data and the explained variance ratio.
        """

        config = {
            "pca_n_components": self.fe_config["pca"]["pca_feats"],
            "pca_threshold": self.fe_config["pca"]["pca_threshold"], 
            "pca_ev_extract": self.fe_config["pca"]["pca_ev_extract"]
        }
                        
        transformed, explained_var, top_features, top_events = pca.pca_feats_application(data, selected_feats, config, logger=logging)
        

        return transformed, explained_var, top_features, top_events
    
    def pca_timeseries_application(self, raw_data_dict, representative_events):
        """
        Apply PCA to raw timeseries data instead of feature augmentation.
        
        This method uses the raw event counts over time to detect interference patterns
        without losing temporal information through statistical aggregation.
        """
        config = {
            "pca_n_components": self.fe_config["pca"]["pca_feats"],
            "pca_threshold": self.fe_config["pca"]["pca_threshold"], 
            "pca_ev_extract": self.fe_config["pca"]["pca_ev_extract"]
        }
        
        try:
            results = pca.pca_timeseries_application(
                raw_data_dict=raw_data_dict,
                representative_events=representative_events,
                config=config,
                logger=logging
            )
            
            print(f"[FE] ✅ Raw Timeseries PCA completed successfully")
            print(f"[FE] Top interference events: {list(results['top_interference_events'].index[:5])}")
            
            return results
            
        except Exception as e:
            print(f"[FE] ❌ Error in timeseries PCA: {e}")
            logging.error(f"Timeseries PCA failed: {e}")
            return None
    
    def remove_low_variance_features(self, dfs, tolerance=0.5):
        """
        Remove events that have low variance differences between scenarios.
        This is a preprocessing step that removes events where the relative difference
        between max and min variance across scenarios is below the tolerance threshold.
        """
        shared_columns = list(set.intersection(*(set(df.columns) for df in dfs.values())))
        shared_columns.sort()
        low_var_events = []
        
        for event in shared_columns:
            # Collect variance of this event across all scenarios
            event_variances = [df[event].var() for df in dfs.values()]
            max_var = max(event_variances)
            min_var = min(event_variances)
            
            if max_var == 0:  # Avoid division by zero
                relative_diff = 0
            else:
                relative_diff = (max_var - min_var) / max_var
                
            # If variance difference is below the threshold, mark for removal
            if relative_diff < tolerance:
                low_var_events.append(event)
        
        # Create filtered copies without modifying originals
        filtered_dfs = {}
        for scenario, df in dfs.items():
            filtered_dfs[scenario] = df.drop(columns=low_var_events, errors='ignore').copy()
        
        # Calculate remaining high-variance events
        remaining_events = [ev for ev in shared_columns if ev not in low_var_events]
        total_original_events = len(shared_columns)
        
        # Enhanced logging and printing
        print(f"[FE] 🧹 Low-Variance Event Filtering Results:")
        print(f"[FE]   📊 Original events: {total_original_events}")
        print(f"[FE]   ❌ Removed low-variance events: {len(low_var_events)}")
        print(f"[FE]   ✅ Remaining high-variance events: {len(remaining_events)}")
        print(f"[FE]   📈 Retention rate: {len(remaining_events)/total_original_events*100:.1f}%")
        
        if low_var_events:
            print(f"[FE] 🗑️ Removed events (variance tolerance < {tolerance}):")
            for i, event in enumerate(low_var_events[:15]):  # Show first 15
                print(f"[FE]     {i+1:2d}. {event}")
            if len(low_var_events) > 15:
                print(f"[FE]     ... and {len(low_var_events) - 15} more events")
        
        if remaining_events:
            print(f"[FE] ✅ Kept high-variance events (variance tolerance >= {tolerance}):")
            for i, event in enumerate(remaining_events[:10]):  # Show first 10
                print(f"[FE]     {i+1:2d}. {event}")
            if len(remaining_events) > 10:
                print(f"[FE]     ... and {len(remaining_events) - 10} more events")
        
        # Enhanced logging
        logging.info(f"=== Low Variance Events Filtering Results ===")
        logging.info(f"Tolerance threshold: {tolerance}")
        logging.info(f"Original events count: {total_original_events}")
        logging.info(f"Removed low-variance events count: {len(low_var_events)}")
        logging.info(f"Remaining high-variance events count: {len(remaining_events)}")
        logging.info(f"Retention rate: {len(remaining_events)/total_original_events*100:.2f}%")
        logging.info(f"Removed events: {low_var_events}")
        logging.info(f"Remaining events: {remaining_events}")
        logging.info("======= END =======")
        
        return filtered_dfs, low_var_events

#####################
### Main Function ###
#####################

    def retrieve_constant_events(self, feature_data_dict, raw_data_dict, bench_name, variance_threshold=0.15, min_scenarios=3):
        """
        Analyzes feature-augmented data to identify events with high variance between scenarios
        and retrieves both feature and raw data for those events.
        
        This function combines variance analysis with data retrieval to focus on events
        that show significant sensitivity to different interference patterns.
        """
        
        print(f"[FE] 🔍 Starting constant events retrieval for {bench_name}")
        
        # Step 1: Prepare feature data for variance analysis
        # Convert feature data dict to DataFrame format expected by helper function
        merged_feature_df = []
        
        for scenario, data in feature_data_dict.items():
            if isinstance(data, list):
                # Convert list of dictionaries to DataFrame
                df = pd.DataFrame(data)
            else:
                df = data.copy()
            
            # Ensure scenario column exists
            df['scenario'] = scenario
            merged_feature_df.append(df)
        
        # Combine all scenarios into single DataFrame
        combined_feature_df = pd.concat(merged_feature_df, ignore_index=True)
        
        # Store original event count for comparison
        original_events = combined_feature_df['ev_name'].unique()
        original_event_count = len(original_events)
        
        print(f"[FE] Combined feature data shape: {combined_feature_df.shape}")
        print(f"[FE] Available scenarios: {combined_feature_df['scenario'].unique()}")
        print(f"[FE] Total unique events before filtering: {original_event_count}")
        
        # Step 2: Apply variance analysis using helper function
        high_variance_events, variance_analysis = helper.filter_events_by_scenario_variance(
            data_df=combined_feature_df,
            variance_threshold=variance_threshold,
            min_scenarios=min_scenarios
        )
        
        # Calculate removed events
        removed_events = [ev for ev in original_events if ev not in high_variance_events]
        
        # Enhanced reporting
        print(f"[FE] 🔍 High-Variance Event Analysis Results:")
        print(f"[FE]   📊 Original events: {original_event_count}")
        print(f"[FE]   ✅ High-variance events identified: {len(high_variance_events)}")
        print(f"[FE]   ❌ Low-variance events removed: {len(removed_events)}")
        print(f"[FE]   📈 Retention rate: {len(high_variance_events)/original_event_count*100:.1f}%")
        
        if removed_events:
            print(f"[FE] 🗑️ Removed low-variance events (CoV < {variance_threshold}):")
            for i, event in enumerate(removed_events[:15]):  # Show first 15
                print(f"[FE]     {i+1:2d}. {event}")
            if len(removed_events) > 15:
                print(f"[FE]     ... and {len(removed_events) - 15} more events")
        
        if high_variance_events:
            print(f"[FE] ✅ Kept high-variance events (CoV >= {variance_threshold}):")
            for i, event in enumerate(high_variance_events[:10]):  # Show first 10
                if event in variance_analysis:
                    stats = variance_analysis[event]
                    print(f"[FE]     {i+1:2d}. {event} (CoV={stats['coefficient_of_variation']:.3f})")
                else:
                    print(f"[FE]     {i+1:2d}. {event}")
            if len(high_variance_events) > 10:
                print(f"[FE]     ... and {len(high_variance_events) - 10} more events")
        
        # Step 3: Retrieve data for high-variance events using helper function
        if high_variance_events:
            retrieved_data = helper.retrieve_event_data(
                feature_data_dict=feature_data_dict,
                raw_data_dict=raw_data_dict,
                event_names=high_variance_events,
                scenarios=None  # Retrieve for all available scenarios
            )
            
            print(f"[FE] 📊 Data retrieval completed:")
            print(f"[FE] Available events in both datasets: {len(retrieved_data['available_events'])}")
            print(f"[FE] Available scenarios: {len(retrieved_data['available_scenarios'])}")
            
            # Enhanced logging for top variable events
            logging.info(f"=== High Variance Event Analysis for {bench_name} ===")
            logging.info(f"Variance threshold (CoV): {variance_threshold}")
            logging.info(f"Min scenarios required: {min_scenarios}")
            logging.info(f"Original events count: {original_event_count}")
            logging.info(f"High variance events identified: {len(high_variance_events)}")
            logging.info(f"Low variance events removed: {len(removed_events)}")
            logging.info(f"Retention rate: {len(high_variance_events)/original_event_count*100:.2f}%")
            logging.info(f"Removed events: {removed_events}")
            logging.info(f"High variance events: {high_variance_events}")
            
            # Log detailed stats for top variable events
            for i, event in enumerate(high_variance_events[:10]):  # Log top 10
                if event in variance_analysis:
                    stats = variance_analysis[event]
                    logging.info(f"Top {i+1}. {event}: CoV={stats['coefficient_of_variation']:.3f}, "
                                f"Mean={stats['mean_across_scenarios']:.2f}, "
                                f"Scenarios={stats['scenario_count']}")
            logging.info("======= END =======")
            
        else:
            print(f"[FE] ⚠️ No high-variance events found with threshold {variance_threshold}")
            print(f"[FE] 📊 All {original_event_count} events were below variance threshold")
            
            # Log when no high-variance events found
            logging.info(f"=== No High Variance Events Found for {bench_name} ===")
            logging.info(f"Variance threshold (CoV): {variance_threshold}")
            logging.info(f"Original events count: {original_event_count}")
            logging.info(f"All events removed: {list(original_events)}")
            logging.info("======= END =======")
            
            retrieved_data = {
                'feature_data': {},
                'raw_data': {},
                'available_scenarios': [],
                'available_events': [],
                'missing_events': [],
                'missing_scenarios': []
            }
        
        # Step 4: Filter original data to include only high-variance events
        filtered_feature_data = {}
        filtered_raw_data = {}
        
        if high_variance_events:
            # Filter feature data dictionaries to only include high-variance events
            for scenario, data in feature_data_dict.items():
                if isinstance(data, list):
                    # Filter list of dictionaries
                    filtered_data = [row for row in data if row.get('ev_name') in high_variance_events]
                    filtered_feature_data[scenario] = filtered_data
                else:
                    # Filter DataFrame
                    if 'ev_name' in data.columns:
                        filtered_data = data[data['ev_name'].isin(high_variance_events)].copy()
                        filtered_feature_data[scenario] = filtered_data
                    else:
                        filtered_feature_data[scenario] = data.copy()
            
            # Filter raw data dictionaries to only include high-variance events
            for scenario, data in raw_data_dict.items():
                # Get intersection of high-variance events and available columns
                available_high_var_events = [ev for ev in high_variance_events if ev in data.columns]
                if available_high_var_events:
                    filtered_data = data[available_high_var_events].copy()
                    filtered_raw_data[scenario] = filtered_data
                else:
                    # Keep empty DataFrame with same index if no high-variance events found
                    filtered_raw_data[scenario] = pd.DataFrame(index=data.index)
            
            print(f"[FE] 📊 Filtered data summary:")
            print(f"[FE] Feature data scenarios: {len(filtered_feature_data)}")
            print(f"[FE] Raw data scenarios: {len(filtered_raw_data)}")
            
            # Summary of filtered data
            for scenario in filtered_feature_data:
                feature_count = len(filtered_feature_data[scenario]) if isinstance(filtered_feature_data[scenario], list) else len(filtered_feature_data[scenario])
                raw_cols = len(filtered_raw_data.get(scenario, pd.DataFrame()).columns)
                print(f"[FE]   {scenario}: {feature_count} feature rows, {raw_cols} raw event columns")
            
        else:
            print(f"[FE] ⚠️ No high-variance events found - returning empty filtered datasets")
            # Return empty structures maintaining the same format
            for scenario in feature_data_dict:
                filtered_feature_data[scenario] = [] if isinstance(feature_data_dict[scenario], list) else pd.DataFrame()
            for scenario in raw_data_dict:
                filtered_raw_data[scenario] = pd.DataFrame(index=raw_data_dict[scenario].index)
        
        # Step 5: Return comprehensive results with filtered data
        return {
            'high_variance_events': high_variance_events,
            'variance_analysis': variance_analysis,
            'filtered_feature_data': filtered_feature_data,  # Only high-variance events
            'filtered_raw_data': filtered_raw_data,          # Only high-variance events
            'original_retrieved_data': retrieved_data,       # Full retrieved data for reference
            'config': {
                'variance_threshold': variance_threshold,
                'min_scenarios': min_scenarios,
                'bench_name': bench_name
            }
        }



    def apply_correlation(self, dict, bench_name, scaled=None):

        threshold=self.fe_config["corr_threshold"]
        # Apply correlation
        corr_matrix, df_subdir= self.compute_subdirectory_correlation(dict, bench_name, scaled=scaled)
        # Retrieve pairs of events with correlation above X 
        similar_pairs = self.get_similar_event_pairs(corr_matrix, threshold=threshold)
        # Retrive the most important events from the similar events
        imp_evs = self.analyze_important_events(similar_pairs, df_subdir)
        # Define the best events for similar events
        representative_events = self.select_representative_events(similar_pairs, imp_evs, scaled=scaled)

        return representative_events
    
    def apply_ml_stats_filtering(self, dict, representative_evs, bench_name):
        
        use_mi = self.fe_config["machine_learning"]["use_mi"]
        use_sfs = self.fe_config["machine_learning"]["use_sfs"]

        # To merge all stats into a single file to reducce the number of files needed for future filtering
        merged_df = []
        for itype in dict:
            df = dict[itype]
            df = pd.DataFrame(df)
            df["scenario"] = itype
            merged_df.append(df)
        
        df_all = pd.concat(merged_df, ignore_index=True)
        # df_mean = df_all.groupby(["scenario", "ev_name", "ev_number"]).mean().reset_index()
        df_data = df_all[df_all["ev_name"].isin(representative_evs)].copy()
        df_data = df_data.reset_index(drop=True)

        df_data.to_csv(os.path.join(self.res_dir, f"{bench_name}_complete_selected_evs.csv"), index=False)

        # ML models to use
        if (use_mi or use_sfs):
            _, filtered_indices, filtered_stats = self.apply_ml_relevant_features(df_data, 
                                                                use_mi=use_mi, 
                                                                use_sfs=use_sfs,
                                                                baseline_metric="ev_value") 
        return df_data, filtered_indices, filtered_stats
    
    def collect_org_dir(self, org_dir):
        pm_data = {}
        pm_data_scaled = {}

        pm_data_common = {}
        pm_data_scaled_common = {}
        scale = RobustScaler()

        if not os.path.isdir(org_dir):
            raise ValueError(f"{org_dir} is not a valid directory.")
        
        for f in os.listdir(org_dir):
            fpath = os.path.join(org_dir, f)
            if not f.endswith(".csv"):
                continue
            else:
                meta_ib = helper.parse_filename(f)
                itype = meta_ib.get("interf_type") or meta_ib.get("bare") or "solo"
                mtype = meta_ib.get("monitor_type") or "pm"
                if mtype == "pm":
                    df = pd.read_csv(fpath)
                    unnamed_cols = [col for col in df.columns if col.startswith('Unnamed')]
                    if unnamed_cols:
                        df.drop(columns=unnamed_cols, inplace=True)
                    if itype not in pm_data:
                        pm_data[itype] = df.copy()
                        numeric_cols = df.select_dtypes(include=["number"]).columns
                        df[numeric_cols] = scale.fit_transform(df[numeric_cols])
                        pm_data_scaled[itype] = df
                else:
                    logging.warning(f"[WARN] Skipping {f}")

        common_evs = helper.get_common_events_across_scenarios(pm_data)
        scaled_common_evs = helper.get_common_events_across_scenarios(pm_data_scaled)

        pm_data_common = {
            scenario: df[common_evs] for scenario, df in pm_data.items()
        }
        pm_data_scaled_common = {
            scenario: df[scaled_common_evs] for scenario, df in pm_data.items()
        }

        return pm_data_common, pm_data_scaled_common
    
    def process_feats(self, pm_events, pm_evs_scaled, bench):
        """
        Processes pre-grouped PM and BM summary files by bench/vm/wl/interf_type.
        Expects pm_files and bm_files to be lists of file paths.
        """
        use_expanded_feats=self.fe_config["use_expanded_feats"]
        pm_data_filt = {}
        pm_data_scaled_filt = {}
        pm_data_zeros_removed = {}

        for itype in pm_events:
            setup = pm_events[itype]
            scaled_setup = pm_evs_scaled[itype]
            if setup.empty:
                logging.warning(f"Skipping {itype}: No files found.")
                return

            os.makedirs(self.res_dir, exist_ok=True)
            ev_results = {}
            counter_results = []
            only_ev_res = []
            valid_events = []  # Keep track of events with non-zero values

            logging.info(f"[FE] Processing {itype}...")

            # ── Process PM Summary Files ─────────────────────────────
            if not setup.empty:
                counter_results = []
                for ev_index, ev_name in enumerate(setup):
                    ev_sum = setup[ev_name].sum()
                    scaled_ev_sum = scaled_setup[ev_name].sum()
                    if ev_sum > 0:
                        # add stat feature to events that are not 0
                        ev_results = {
                            "ev_number": ev_index,
                            "ev_name": ev_name,
                            "ev_value": ev_sum
                        }

                        scaled_ev_results = {
                            "ev_number": ev_index,
                            "ev_name": ev_name,
                            "ev_value":scaled_ev_sum
                        }

                        if use_expanded_feats:
                            self.field_names = self.expanded_csv_field_names
                            feats = data_feats.extract_features_expanded(setup[ev_name])
                            scaled_feats = data_feats.extract_features_expanded(scaled_setup[ev_name])
                        else:
                            self.field_names = self.extra_csv_field_names
                            feats = data_feats.extract_features(setup[ev_name])
                            scaled_feats = data_feats.extract_features(scaled_setup[ev_name])

                        ev_results = ev_results | feats
                        scaled_ev_results = scaled_ev_results | scaled_feats
                        counter_results.append(ev_results)
                        only_ev_res.append(scaled_ev_results)
                        valid_events.append(ev_name)  # Track valid events
                    else: 
                        # Removing Events that are 0
                        logging.info(f"[REMOVED] Event: {ev_name}, due to being 0")
                
                # Create DataFrame with only non-zero events for timeseries PCA
                zeros_removed_df = scaled_setup[valid_events].copy() if valid_events else pd.DataFrame()

                # Check if there are repeated events in the dataframe and store the events that are not NULL in .csv 
                filename_default = f"{itype}_sum.csv"
                filename_scaled = f"{itype}_sum-scaled.csv"
                path_dir = os.path.join(self.res_dir, bench)
                output_path_default = os.path.join(path_dir, filename_default)
                output_path_scaled = os.path.join(path_dir, filename_scaled)
                self.store_counter_info(counter_results, output_path_default)
                self.store_counter_info(only_ev_res, output_path_scaled)

                if itype not in pm_data_filt: # Create a dict with all the interference scenarios without repeated and filtered events 
                    pm_data_filt[itype] = counter_results
                    pm_data_scaled_filt[itype] = only_ev_res
                    pm_data_zeros_removed[itype] = zeros_removed_df

                    zeros_rem_common_evs = helper.get_common_events_across_scenarios(pm_data_zeros_removed)
                    pm_data_zeros_removed_common = {
                        scenario: df[zeros_rem_common_evs] for scenario, df in pm_data_zeros_removed.items()
                    }
        
        return pm_data_filt, pm_data_scaled_filt, pm_data_zeros_removed_common

###################################################
### Main Function to run the feature extraction ###
###################################################

    def fe_main(self):

        organized_dir = self.wrk_dir
        workload_name = os.path.basename(os.path.dirname(self.wrk_dir))
        bench_name = os.path.basename(self.wrk_dir)

        # Remove the results dir to work correctly
        if self.fe_config["clean_files"]:
            if os.path.exists(self.res_dir):
                print(f"[FE] ❗ Deleting {self.res_dir} ❗")
                shutil.rmtree(self.res_dir)
                os.makedirs(self.res_dir, exist_ok=True)

        log_dir = os.path.join(self.res_dir, "logs")
        logging = helper.setup_logging(log_dir)
        normalization_method = self.fe_config.get("normalization_method", "none")

        pm_data = []
        pm_data_scaled = []
        pm_partial_scaled_data = []
    
        # Step 0 - Retrieve the events from the given organized directory
        pm_data, pm_data_scaled = self.collect_org_dir(organized_dir)
        pm_data_scaled_across_scenarios = normalize.normalize_per_event_across_scenarios(pm_data)
        
        # Track filtering progress
        initial_event_count = sum(len(df.columns) for df in pm_data_scaled_across_scenarios.values()) // len(pm_data_scaled_across_scenarios)
        
        print(f"[FE] 🏁 Starting Feature Extraction Pipeline for {bench_name}")
        print(f"[FE] 📊 Initial dataset: {initial_event_count} unique events across {len(pm_data_scaled_across_scenarios)} scenarios")

        # Step 0.5 - Preprocessing: Remove low-variance events (optional preprocessing step)
        stage1_removed_events = []
        if self.fe_config.get("remove_low_variance", True):  # Default enabled
            variance_tolerance = self.fe_config.get("variance_tolerance", 0.4)
            pm_data_scaled_across_scenarios, stage1_removed_events = self.remove_low_variance_features(
                pm_data_scaled_across_scenarios, 
                tolerance=variance_tolerance
            )
            remaining_after_stage1 = sum(len(df.columns) for df in pm_data_scaled_across_scenarios.values()) // len(pm_data_scaled_across_scenarios)
            print(f"[FE] 📊 After Stage 1 (low-variance removal): {remaining_after_stage1} events remaining")

        # Step 1 and 2 - Process the given events: remove 0s and add stats features
        pm_data_filtered, pm_data_scaled_filtered, pm_data_zeros_removed = self.process_feats(pm_data, pm_data_scaled, bench_name)

        # Step 2.5 - Advanced variance filtering: Keep events with high variance across scenarios
        data_filter_result = self.retrieve_constant_events(
            feature_data_dict=pm_data_filtered,
            raw_data_dict=pm_data_zeros_removed,
            bench_name=bench_name,
            variance_threshold=0.2,
            min_scenarios=3
        )

        pm_data_filtered = data_filter_result['filtered_feature_data']
        pm_data_zeros_removed = data_filter_result['filtered_raw_data']
        stage2_high_variance_events = data_filter_result['high_variance_events']
        
        # Report cumulative filtering results
        final_event_count = len(stage2_high_variance_events)
        total_removed = initial_event_count - final_event_count
        
        print(f"[FE] 🎯 Filtering Pipeline Summary:")
        print(f"[FE]   📊 Initial events: {initial_event_count}")
        print(f"[FE]   🧹 Stage 1 removed (low variance): {len(stage1_removed_events)}")
        print(f"[FE]   🔍 Stage 2 removed (low CoV): {initial_event_count - len(stage1_removed_events) - final_event_count}")
        print(f"[FE]   ✅ Final events retained: {final_event_count}")
        print(f"[FE]   📈 Overall retention rate: {final_event_count/initial_event_count*100:.1f}%")
        
        # Enhanced logging for pipeline summary
        logging.info(f"=== Feature Extraction Pipeline Summary for {bench_name} ===")
        logging.info(f"Initial events: {initial_event_count}")
        logging.info(f"Stage 1 - Low variance removal: {len(stage1_removed_events)} events removed")
        logging.info(f"Stage 2 - CoV filtering: {initial_event_count - len(stage1_removed_events) - final_event_count} events removed")
        logging.info(f"Final events retained: {final_event_count}")
        logging.info(f"Overall retention rate: {final_event_count/initial_event_count*100:.2f}%")
        logging.info(f"Stage 1 removed events: {stage1_removed_events}")
        logging.info(f"Final retained events: {stage2_high_variance_events}")
        logging.info("======= END =======")
        
        # Step 3 - Apply Correlation
        # if normalization_method == "total":
        #     representative_events = self.apply_correlation(pm_data_scaled_filtered, bench_name, scaled=normalization_method)
        #     data_for_ml = pm_data_scaled_filtered
        # elif normalization_method == "partial":
        #     representative_events = self.apply_correlation(pm_data_filtered, bench_name)
        #     data_for_ml = self.apply_normalization(pm_data_filtered)
        # else:  # normalization_method == "none"
        #     representative_events = self.apply_correlation(pm_data_filtered, bench_name)
        #     data_for_ml = pm_data_filtered

        representative_events = self.apply_correlation(pm_data_filtered, bench_name)
        #temp_data_for_ml = self.apply_normalization_by_event(pm_data)
        data_for_ml, _, _ = self.process_feats(pm_data_scaled_across_scenarios, pm_data_scaled, bench_name)

        # Step 4 - Apply ML stats Filtering
        data_complete, filt_stats_index, filt_stats_name = self.apply_ml_stats_filtering(data_for_ml, representative_events, bench_name)

        
        # step 5 - Apply PCA
        pca_transformed, pca_explained_var, pca_top_features, pca_top_events = self.pca_application(data_complete, selected_feats=filt_stats_index)

        feat_extract_df_dict = {
            "representative_events": representative_events,
            "ml_method_used": "MI + SFS" if (self.fe_config["machine_learning"]["use_mi"] and self.fe_config["machine_learning"]["use_sfs"]) else "MI" if self.fe_config["machine_learning"]["use_mi"] else "SFS",
            "ml_feat_indices": filt_stats_index,
            "ml_feat_names": filt_stats_name,
            "pca_explained_var": pca_explained_var,
            "pca_top_events": pca_top_events
        }


        # Store the feature extraction data in a file
        feat_extract_path = os.path.join(self.res_dir, f"{bench_name}_{normalization_method}_feature_extract.json")
        conv_data = data_feats.convert_dataframes(feat_extract_df_dict)

        with (open(feat_extract_path, "w", encoding="utf-8")) as f:
            json.dump(conv_data, f, indent=2)

        
        # Apply Raw Timeseries PCA using the zero-removed data (events filtered to remove zeros)
        timeseries_results = self.pca_timeseries_application(pm_data_zeros_removed, representative_events)

        print(f"[FE] 💾 Feature extraction data stored in {feat_extract_path}")
        

#############
# TEST MAIN #
#############

if __name__ == "__main__":    

    paths = {
        "root_dir": "/home/goncalo/ML-perf/Interference-Profiler"
    }

    fe_config = {                       # Adicionar um readme
        "Paths": {
            "framework": False,
            "root_dir":"/home/goncalo/ML-perf/ExtractAI" ,  # Root directory for the project, where the config.yaml is located
            "wrk_dir": "/home/goncalo/ML-perf/organized_results/mibench/linux_ps_1000_s_10000/qsort_small_en-perf", # Directory for work files (files for the data to be used), if not set will use the root_dir
            "res_dir": "", # Directory for results, if not set will use the root_dir/results
        },

        "ExtractAI": {
            "clean_files": True,                # Clean files after extraction
            "use_expanded_feats": False,        # Use expanded features
            "corr_threshold": 0.9,              # Correlation threshold
            "corr_method" : "spearman",
            "normalization_method": "none",     # Added missing config
            "remove_low_variance": True,        # Enable low-variance event removal
            "variance_tolerance": 0.3,          # Threshold for low-variance removal (0.0-1.0)
            "machine_learning": {               # SFS and MI setup
                "use_mi": False,                # Enable MI
                "use_sfs": True,                # Enable SFS
                "mi_feats": 5,                  # Fixed: was 0, now meaningful value
                "sfs_feats": 7,                 # How many features to reduce to in SFS
            },
            "pca": {
                "use_pca": True,                # Enable PCA
                "pca_feats": 5,                 # How many features to use in PCA
                "pca_threshold": 0.9,           # PCA threshold
                "pca_ev_extract": 8             # How many events to extract in PCA
            }
        }
    }

    fe = feature_extraction()
    fe.init_feat_extraction(fe_config["Paths"], fe_config["ExtractAI"])
    fe.fe_main()

