import os
import numpy as np
import pandas as pd
import sys
import csv 
import logging
import shutil
from math import ceil
from datetime import datetime

# Feature Selection
import networkx as nx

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

def setup_logging(log_dir, log_filename=None):
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if log_filename is None:
        log_filename = f"feature_extraction_{timestamp}.log"
    else:
        log_filename = f"{log_filename}_{timestamp}.log"
    log_path = os.path.join(log_dir, log_filename)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_path, mode='a', encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    logging.info("Logging initialized.")
    logging.info(f"Log file: {log_path}")
    logging.info(f"Current working directory: {os.path.abspath(os.getcwd())}")
    return logging

class feature_extraction:
    def __init__(self):
        self.main_dir = ""
        self.wrk_dir = ""
        self.res_dir = ""
        self.log_paths = []
        self.plot_path = ""

        self.base_field_names = ['ev_number', 'ev_name', 'ev_value']
        self.field_names = []

        self.fe_config = {}

    def init_feat_extraction(self, paths, config):
        self.fe_config = config
        self.main_dir = paths["root_dir"]
        self.wrk_dir = paths["wrk_dir"]

        if os.path.exists(paths["res_dir"]):
            self.res_dir = paths["res_dir"]
        else:
            self.res_dir = os.path.join(self.main_dir, "ExtractAI/results")
        self.plot_path = os.path.join(self.res_dir, "plots") 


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

    def select_representative_events(self, similar_pairs, importance_df, scaled=None, min_component_size = 2, max_isolated_size = 5, group_keep_ratio=0.0):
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

        #self.plot_path = os.path.join(self.res_dir, "plots")
        plots.store_correlations_plots(corr_matrix, self.plot_path, bench_name, scaled=scaled)

        return corr_matrix, final_df

    # apply machine learning to the data to retrieve the most relevant features 
    
    # apply the PCA to the data to retrieve the most important features
    def pca_feats_application(self, data, selected_feats):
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
    
    def pca_timeseries_application(self, raw_data_dict, representative_events, selected_feats=None, feats_data=None):
        """
        Apply PCA to raw timeseries data instead of feature augmentation.
        
        This method uses the raw event counts over time to detect interference patterns
        without losing temporal information through statistical aggregation.
        """
        config = {
            "pca_n_components": self.fe_config["pca"]["pca_feats"],
            "pca_threshold": self.fe_config["pca"]["pca_threshold"], 
            "pca_ev_extract": self.fe_config["pca"]["pca_ev_extract"],
            "workload_impact": self.fe_config["pca"]["workload_impact"] if "workload_impact" in self.fe_config["pca"] else False
        }
        
        try:
            results, top_evs = pca.pca_timeseries_application(
                raw_data_dict=raw_data_dict,
                representative_events=representative_events,
                config=config,
                selected_feats=selected_feats,
                feats_data=feats_data,
                logger=logging
            )
            
            print(f"[FE] ✅ Raw Timeseries PCA completed successfully")
            print(f"[FE] Top interference events: {top_evs}")

            explained_var = results['explained_variance']
            
            return explained_var, top_evs
            
        except Exception as e:
            print(f"[FE] ❌ Error in timeseries PCA: {e}")
            logging.error(f"Timeseries PCA failed: {e}")
            return None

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
        print(f"[FE] 📊 Original events: {original_event_count}")
        print(f"[FE] ✅ High-variance events identified: {len(high_variance_events)}")
        print(f"[FE] ❌ Low-variance events removed: {len(removed_events)}")
        print(f"[FE] 📈 Retention rate: {len(high_variance_events)/original_event_count*100:.1f}%")
        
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

        config = self.fe_config["machine_learning"]

        # ML models to use
        filt_data, filtered_indices, filtered_stats = feat_reduction.apply_ml_relevant_features(df_data, 
                                                            config=config,
                                                            baseline_metric="ev_value",
                                                            logger=logging,
                                                            out_dir=self.plot_path,
                                                            bench_name=bench_name) 
            
        filt_data.to_csv(os.path.join(self.res_dir, f"{bench_name}_complete_selected_evs.csv"), index=False)

        return filt_data, filtered_indices, filtered_stats
    
    def collect_org_dir(self, org_dir):
        pm_data = {}
        pm_data_scaled = {}

        pm_data_common = {}
        pm_data_scaled_common = {}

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
                else:
                    logging.warning(f"[WARN] Skipping {f}")

        pm_data_scaled = normalize.normalize_data_smart(pm_data, method="global") # scale ev data across all scenarios

        common_evs = helper.get_common_events_across_scenarios(pm_data)
        scaled_common_evs = helper.get_common_events_across_scenarios(pm_data_scaled)

        pm_data_common = {
            scenario: df[common_evs] for scenario, df in pm_data.items()
        }
        pm_data_scaled_common = {
            scenario: df[scaled_common_evs] for scenario, df in pm_data.items()
        }

        pm_data_common_sorted = dict(sorted(pm_data_common.items(), key=lambda x: x[0]))
        pm_data_scaled_common_sorted = dict(sorted(pm_data_scaled_common.items(), key=lambda x: x[0]))

        return pm_data_common_sorted, pm_data_scaled_common_sorted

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
                            feats, features_names = data_feats.extract_features_expanded(setup[ev_name])
                            scaled_feats, _ = data_feats.extract_features_expanded(scaled_setup[ev_name])
                            self.field_names = self.base_field_names + features_names
                        else:
                            feats, features_names = data_feats.extract_features(setup[ev_name])
                            scaled_feats, _ = data_feats.extract_features(scaled_setup[ev_name])
                            self.field_names = self.base_field_names + features_names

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
        logging = setup_logging(log_dir)
        normalization_method = self.fe_config.get("normalization_method", "none")

        pm_data = []
        pm_data_scaled = []
    
        # Step 0 - Retrieve the events from the given organized directory
        pm_data, pm_data_scaled = self.collect_org_dir(organized_dir)
        
        # Track filtering progress
        initial_event_count = sum(len(df.columns) for df in pm_data.values()) // len(pm_data)
        
        print(f"[FE] 🏁 Starting Feature Extraction Pipeline for {bench_name}")
        print(f"[FE] 📊 Initial dataset: {initial_event_count} unique events across {len(pm_data)} scenarios")

        # Step 1 and 2 - Process the given events: remove 0s and add stats features
        pm_data_filtered, pm_data_scaled_filtered, pm_data_zeros_removed = self.process_feats(pm_data, pm_data_scaled, bench_name)

        if normalization_method == "global":
            data_for_ml = pm_data_scaled_filtered
        else:
            data_for_ml = pm_data_filtered

        # Step 2.5 - Advanced variance filtering: Keep events with high variance across scenarios
        if self.fe_config.get("extract_high_variance_events", True):
            data_filter_result = self.retrieve_constant_events(
                feature_data_dict=data_for_ml,
                raw_data_dict=pm_data_zeros_removed,
                bench_name=bench_name,
                variance_threshold=self.fe_config.get("events_variance_tolerance", 0.3),  # Default threshold
                min_scenarios=3
            )
            plots.plot_cov_histogram(data_filter_result['variance_analysis'], self.plot_path, bench_name)
            plots.plot_event_retention(initial_event_count, data_filter_result['high_variance_events'], self.plot_path, bench_name)

            pm_data_zeros_removed = data_filter_result['filtered_raw_data']
            high_variance_events = data_filter_result['high_variance_events']
            data_for_ml = data_filter_result['filtered_feature_data']
            # Report cumulative filtering results
            final_event_count = len(high_variance_events)
            total_removed = initial_event_count - final_event_count

            plots.plot_event_presence_heatmap(pm_data_zeros_removed, self.plot_path, bench_name, tag='post')

            # Enhanced logging for pipeline summary
            logging.info(f"=== Feature Extraction Pipeline Summary for {bench_name} ===")
            logging.info(f"Initial events: {initial_event_count}")
            logging.info(f"Final events retained: {final_event_count}, Events removed: {total_removed}")
            logging.info(f"Overall retention rate: {final_event_count/initial_event_count*100:.2f}%")
            logging.info(f"Final retained events: {high_variance_events}")
            logging.info("======= END =======")

        # Step 3 - Apply Correlation
        representative_events = self.apply_correlation(data_for_ml, bench_name)
        
        # Step 3.5 - Normalize the data for ML
        data_for_ml = normalize.normalize_data_smart(data_for_ml)

        # Step 4 - Apply ML stats Filtering
        data_complete, filt_stats_index, filt_stats_name = self.apply_ml_stats_filtering(data_for_ml, representative_events, bench_name)

        # step 5 - Apply PCA
        pca_method = self.fe_config["pca"].get("pca_type", "timeseries")
        # Apply PCA to the filtered data with features augmented
        if pca_method == "features":
            # Apply PCA using the feature-augmented data
            _, pca_explained_var, _, pca_top_events = self.pca_feats_application(data_complete, selected_feats=filt_stats_name)
        else:
            # Guarantee that both datasets have the same events
            ml_evs = data_complete["ev_name"].unique().tolist()
            representative_events = [ev for ev in representative_events if ev in ml_evs]
            # Use timeseries PCA
            pca_explained_var, pca_top_events = self.pca_timeseries_application(pm_data_zeros_removed, representative_events, selected_feats=filt_stats_name, feats_data=data_complete)
        
        # Plot the PCA explained variance
        plots.plot_pca_scree(pca_explained_var, self.plot_path, bench_name, tag=self.fe_config['pca'].get('pca_type','timeseries'))

        feat_extract_df_dict = {
            "representative_events": representative_events,
            "ml_method_used": "MI + SFS" if (self.fe_config["machine_learning"]["use_mi"] and self.fe_config["machine_learning"]["use_sfs"]) else "MI" if self.fe_config["machine_learning"]["use_mi"] else "SFS",
            "ml_feat_indices": filt_stats_index,
            "ml_feat_names": filt_stats_name,
            "feats-pca_explained_var": pca_explained_var,
            "feats-pca_top_events": pca_top_events,
            #"timeseries-pca_explained_var": timeseries_results['explained_variance'],
            #"timeseries-pca_top_events": timeseries_results['top_interference_events']
        }

        #Store the feature extraction data in a file
        feat_extract_path = os.path.join(self.res_dir, f"{bench_name}_{normalization_method}_feature_extract.json")
        conv_data = data_feats.convert_dataframes(feat_extract_df_dict)
        if self.fe_config["pca"]["workload_impact"] if "workload_impact" in self.fe_config["pca"] else False:
            series = {d['ev_name']: d['workload_impact_soft'] for d in conv_data['feats-pca_top_events']}
            conv_data['feats-pca_top_events'] = {'series': series}
        else:
            series, df = conv_data['feats-pca_top_events']
            conv_data['feats-pca_top_events'] = {'series': series.to_dict()}

        print(f"[FE] 💾 Feature extraction data stored in {feat_extract_path}")
        with (open(feat_extract_path, "w", encoding="utf-8")) as f:
            json.dump(conv_data, f, indent=2)
        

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

