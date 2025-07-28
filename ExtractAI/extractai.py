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
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold  # for classification tasks
from sklearn.preprocessing import RobustScaler


# Store format
import json

# Get the absolute path of the project root
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Add the project root to sys.path
sys.path.append(project_root)

from arch.arm.pmuv3 import pmu
from ExtractAI import data_feats
from ExtractAI.helper import helper
from ExtractAI.helper import plots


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
        self.pmu = pmu() 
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
        - Mean ev_value (high activity)
        - Variance (fluctuation across setups)
        - Event connectivity (number of times an event appears in high-correlation pairs)
        
        Parameters:
        - similar_pairs: List of tuples (event1, event2, correlation)
        - event_data: DataFrame where columns are ev_names and rows contain ev_values for different setups
        
        Returns:
        - DataFrame ranking events by importance
        """

        events = event_data.columns.tolist()
        importance = pd.DataFrame(index=events)
        importance['mean'] = event_data.mean()
        importance['variance'] = event_data.var()
        
        # Count frequency from similar_pairs
        freq = {event: 0 for event in events}
        for e1, e2, _ in similar_pairs:
            freq[e1] += 1
            freq[e2] += 1
        importance['similarity_count'] = pd.Series(freq)
        
        # Composite score: lower rank values are better, so sum the ranks (using descending order)
        importance['score'] = (
            importance['mean'].rank(ascending=False) +
            importance['variance'].rank(ascending=False) +
            importance['similarity_count'].rank(ascending=False)
        )
        importance = importance.sort_values('score', ascending=True)


        logging.info(f"=== Event Importance ===")
        for event, row in importance.iterrows():
            logging.info(f"{event}: {row['score']} (mean: {row['mean']}, var: {row['variance']}, sim: {row['similarity_count']})")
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

            comp_df = importance_df.loc[comp_events].sort_values("score")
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
            isolated_scores.sort(key=lambda x: x[1])  # sort by score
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
    
### Understanding the PCA ###
    
    ## Find the best events after applying PCA

    def pca_related_events(self, df_pca_results, events_count=2, filt_columns=None):
        
        sorting_value = 0
        for col in filt_columns: # Compute the sorting value
            logging.info(f"[FE] PCA Column: {col}")
            sorting_value += (df_pca_results[col]**2) # 

        #computed a "contribution" column as the Euclidean norm of PC1 and PC2 - This score represents how far an event lies from the origin in the PCA space:
        df_pca_results["contribution"] = np.sqrt(sorting_value)

        # For each scenario, select the top N events by contribution.
        top_events_by_scenario = (
            df_pca_results.groupby("ev_name", group_keys=False)
            .apply(lambda x: x.nlargest(events_count, "contribution"))
        )

        # merge the top events across scenarios.
        # Count the frequency of each event in these top lists.
        overall_counts = top_events_by_scenario["ev_name"].value_counts().reset_index()
        overall_counts.columns = ["ev_name", "frequency"]

        # Optionally, compute the average contribution for each event (from the top events).
        avg_contribution = (
            top_events_by_scenario.groupby("ev_name")["contribution"]
            .mean()
            .reset_index()
            .rename(columns={"contribution": "avg_contribution"})
        )

        overall_summary = pd.merge(overall_counts, avg_contribution, on="ev_name")

        # Sort first by frequency (descending) and then by avg_contribution (descending)
        overall_summary = overall_summary.sort_values(
            by=["frequency", "avg_contribution"], ascending=[False, False]
        )

        top_overall = overall_summary.head(events_count)

        print(f"[FE] ✅ PCA Top {events_count} Overall Events:")
        print(top_overall)

        logging.info(f"=== Top {events_count} Events by Contribution ===")
        for _, row in top_overall.iterrows():
            logging.info(f"{row['ev_name']}: {row['frequency']} (avg. contribution: {row['avg_contribution']})")
        logging.info("======= END =======")

        return top_overall
    
    ## Find the best subset of features to use in the model
    
    def sfs_application(self, data, target, n_features_to_select=2):      # apply the sequential forward selection to the data
        estimator = DecisionTreeRegressor()  
        min_class_size = pd.Series(target).value_counts().min()
        n_splits = min(5, min_class_size)
        sfs = SequentialFeatureSelector(estimator, 
                                        n_features_to_select=n_features_to_select,
                                        direction='forward',
                                        scoring="accuracy",
                                        n_jobs=-1)
        filtered_data = sfs.fit_transform(data, target)
        print(f"[FE] ✅ SFS: Selected feature indices: {sfs.get_support(indices=True)}")
        return  filtered_data, sfs.get_support(indices=True)


    def mi_application(self, data, target, n_features_to_select=2):             # apply the mutual information to the data
        mi_scores = mutual_info_regression(data, target)
        top_indices = np.argsort(mi_scores)[-n_features_to_select:]
        filtered_data = data[:, top_indices]
        print(f"[FE] ✅ MI: Selected feature indices: {top_indices}")
        return filtered_data, top_indices

    def ml_combined(self, data, target, n_features_to_select=None): 

        mi_data, _ = self.mi_application(data, target, n_features_to_select=(n_features_to_select[0] if n_features_to_select else 4)) 

        final_data, final_indices = self.sfs_application(mi_data, target, n_features_to_select=(n_features_to_select[1] if n_features_to_select else 2))

        return final_data, final_indices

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
            row = df.groupby("ev_name")["ev_value"].mean()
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
        Filters data_df to the selected events and applies PCA.
        Returns the transformed data and the explained variance ratio.
        """

        df_baseline = data[data["scenario"] == "solo"].copy()
        # Create a dictionary mapping each event to its baseline metric value
        baseline_dict = df_baseline.set_index("ev_name")[baseline_metric].to_dict()
        
        # Filter out interference scenarios (exclude baseline)
        df_interference = data[data["scenario"] != "solo"].copy()
        # Compute difference for each interference row
        df_interference["difference_from_baseline"] = df_interference.apply(
            lambda row: row[baseline_metric] - baseline_dict.get(row["ev_name"], 0), axis=1
        )
        # The target variable is now the "difference_from_baseline"
        target = df_interference["difference_from_baseline"].values

        features_df = df_interference.drop(columns=["scenario", "ev_name", "difference_from_baseline", "ev_number"])
        scaler = StandardScaler()
        filtered_data = scaler.fit_transform(features_df)

        if (use_mi) and (target is None):
            raise ValueError("A target variable must be provided for supervised feature selection.")

        if use_mi and use_sfs:
            end_filt_data, end_indices = self.ml_combined(filtered_data, target, n_features_to_select=([self.fe_config["machine_learning"]["mi_feats"],self.fe_config["machine_learning"]["mi_feats"]] if self.fe_config["machine_learning"]["use_mi"] else None))
        if use_mi:
            end_filt_data, end_indices = self.mi_application(filtered_data, target, n_features_to_select=(self.fe_config["machine_learning"]["mi_feats"] if self.fe_config["machine_learning"]["mi_feats"] else base_feats))
        else:
            end_filt_data, end_indices = self.sfs_application(filtered_data, target, n_features_to_select=(self.fe_config["machine_learning"]["sfs_feats"] if self.fe_config["machine_learning"]["sfs_feats"] else base_feats))

        filtered_stats = [features_df.columns[i] for i in end_indices]

        logging.info(f"====== ML Relevant Features by {'MI' if use_mi else 'SFS'} ====== ")
        logging.info(f"#### Filtered Data #### \n {end_filt_data}")
        logging.info(f"#### Feature Indices #### \n {end_indices} , {filtered_stats}")
        logging.info(f"====== END ====== ")

        return end_filt_data, end_indices, filtered_stats

    # apply the PCA to the data to retrieve the most important features
    def pca_application(self, data, selected_feats):
        """
        Filters data_df to the selected events and applies PCA.
        Returns the transformed data and the explained variance ratio.
        """
        n_components=self.fe_config["pca"]["pca_feats"]
        events_count=self.fe_config["pca"]["pca_ev_extract"]
        pca_threshold=self.fe_config["pca"]["pca_threshold"]
                        
        metadata = data[["scenario", "ev_name", "ev_number"]]
        features = data.drop(columns=["scenario", "ev_name", "ev_number"])   
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(features)
        filtered_data = scaled_data[:,selected_feats]
        filtered_stats = [features.columns[i] for i in selected_feats]
        logging.debug(f"[PCA] check if the features to use is correct: {filtered_stats}")
    
        #filtered_data = data
        filt_row, filt_columns= filtered_data.shape

        if filt_columns < n_components or filt_row < n_components:
            logging.debug(f"[FE] <PCA ⚠️> Number of components ({n_components}) exceeds the number of features ({filt_columns if filt_columns < filt_row else filt_row})") 
            n_components = min(filt_columns, filt_row)
            logging.debug(f"[FE] <PCA 💡> Number of components adjusted to: {n_components}")

        print(f"[FE] PCA filtered Data: {filtered_data[:3]}")
        pca = PCA(n_components=n_components)
        transformed = pca.fit_transform(filtered_data)
        explained_var = pca.explained_variance_ratio_

        result_list = []
        pcs_count = 0
        current_sum = 0
        for value in explained_var:  
            if current_sum + value >= pca_threshold:
                pcs_count += 1
                break  # Exit the loop when the limit is exceeded
            pcs_count += 1
            current_sum += value
            result_list.append(value)
        
        column_names = [f"PC{i+1}" for i in range(n_components)]
        transformed_filt = transformed[:, :pcs_count] # Filter the transformed data
        df_pca_result_filt = pd.DataFrame(transformed_filt, columns=column_names[:pcs_count])
        df_pca_result_filt["scenario"] = metadata["scenario"]
        df_pca_result_filt["ev_name"] = metadata["ev_name"]

        print(f"[FE] ✅ PCA Result (first {events_count} rows):")
        print(df_pca_result_filt[:events_count])

        top_events = self.pca_related_events(df_pca_result_filt, events_count=events_count, filt_columns=column_names[:pcs_count]) # Find the best events after applying PCA

        top_events_ordered = df_pca_result_filt.sort_values(by=["ev_name", "contribution"], ascending=[True, False])
        cols_to_display = ["ev_name"] + column_names[:pcs_count] + ["contribution"]
        print("[FE] ✅ PCA Top events based on contribution:")
        print(top_events_ordered[cols_to_display])
        agg_dict = {col: "mean" for col in column_names[:pcs_count]}                                    # Compute the mean for each column
        agg_dict["contribution"] = "mean"                                                               # Compute the mean for the contribution
        overall_importance = df_pca_result_filt.groupby("ev_name").agg(agg_dict).reset_index()          # Group by the event name and compute the mean
        overall_importance = overall_importance.sort_values(by="contribution", ascending=False)         # Sort the values by contribution
        print("[FE] ✅ PCA Overall Event Importance Across All Scenarios:")
        print(overall_importance)

        loading_scores = pd.DataFrame(pca.components_.T, index=features.columns[selected_feats], columns=column_names)
        top_features = loading_scores.abs().sort_values(by=column_names[:pcs_count], ascending=False).head(10)
        print(f"[FE] ✅ PCA Top Features: {top_features}")

        logging.info(f"=== PCA Info === ")
        logging.info(f"#### Transformed #### \n {transformed}")
        logging.info(f"#### Explained Var #### \n {explained_var}")
        logging.info(f"#### Top Features #### \n {top_features}")
        for scenario, group in df_pca_result_filt.groupby("ev_name"):
            logging.info(f"#### EV name: {scenario} ####")
            logging.info(group)
        logging.info(f"#### Top Events #### \n {top_events}")
        logging.info(f"==== END ====")

        return transformed, explained_var, top_features, top_events
    
    
#####################
### Main Function ###
#####################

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
        df_mean = df_all.groupby(["scenario", "ev_name", "ev_number"]).mean().reset_index()
        df_data = df_mean[df_mean["ev_name"].isin(representative_evs)].copy()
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

        return pm_data_scaled, pm_data
    
    def process_feats(self, pm_events, pm_evs_scaled, bench):
        """
        Processes pre-grouped PM and BM summary files by bench/vm/wl/interf_type.
        Expects pm_files and bm_files to be lists of file paths.
        """
        use_expanded_feats=self.fe_config["use_expanded_feats"]
        pm_data_filt = {}
        pm_data_scaled_filt = {}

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
                    else: 
                        # Removing Events that are 0
                        logging.info(f"[REMOVED] Event: {ev_name}, due to being 0")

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
        
        return pm_data_filt, pm_data_scaled_filt

###################################################
### Main Function to run the feature extraction ###
###################################################

    def apply_normalization(self, data):
        scale = RobustScaler()
        scaled_data = {}
        for i in data:
            df = data[i]
            df = pd.DataFrame(df)
            numeric_cols = df.select_dtypes(include=["number"]).columns
            df[numeric_cols] = scale.fit_transform(df[numeric_cols])
            if i not in scaled_data:
                scaled_data[i] = df

        return scaled_data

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
        normalization_method = self.fe_config["normalization_method"]

        pm_data = []
        pm_data_scaled = []
        pm_partial_scaled_data = []
    
        # Step 0 - Retrieve the events from the given organized directory
        pm_data_scaled, pm_data = self.collect_org_dir(organized_dir)

        # Step 1 and 2 - Process the given events: remove 0s and add stats features
        pm_data_filtered, pm_data_scaled_filtered = self.process_feats(pm_data, pm_data_scaled, bench_name)

        if normalization_method == "partial":
            pm_partial_scaled_data = self.apply_normalization(pm_data_filtered)

        # Step 3 - Apply Correlation
        if normalization_method == "total":
            pm_representative_events_scaled = self.apply_correlation(pm_data_scaled_filtered, bench_name, scaled=True)
        else:
            pm_representative_events = self.apply_correlation(pm_data_filtered, bench_name)

        #pm_data_scaled = self.apply_normalization(pm_data_filtered)

        # Step 4 - Apply ML stats Filtering
        if normalization_method == "total":
            pm_data_complete_scaled, pm_filt_stats_index_scaled, pm_filt_stats_name_scaled = self.apply_ml_stats_filtering(pm_data_scaled_filtered, pm_representative_events_scaled, bench_name)
        elif normalization_method == "partial":
            pm_data_complete_scaled_partial, pm_filt_stats_index_scaled_partial, pm_filt_stats_name_scaled_partial = self.apply_ml_stats_filtering(pm_partial_scaled_data, pm_representative_events_scaled, bench_name)
        elif normalization_method == "none":
            pm_data_complete, pm_filt_stats_index, pm_filt_stats_name = self.apply_ml_stats_filtering(pm_data_filtered, pm_representative_events, bench_name)
        else: 
            print(f"")

        
        # step 5 - Apply PCA
        if normalization_method == "total":
            # pca_transformed_scaled, pca_explained_var_scaled, pca_top_features_scaled, pca_top_events_scaled 
            pca_transformed, pca_explained_var, pca_top_features, pca_top_events = self.pca_application(pm_data_complete_scaled, selected_feats=pm_filt_stats_index_scaled) 
        elif normalization_method == "partial":
            # pca_transformed_scaled_partial, pca_explained_var_scaled_partial, pca_top_features_scaled_partial, pca_top_events_scaled_partial 
            pca_transformed, pca_explained_var, pca_top_features, pca_top_events = self.pca_application(pm_data_complete_scaled_partial, selected_feats=pm_filt_stats_index_scaled_partial) 
        elif normalization_method == "none":
            pca_transformed, pca_explained_var, pca_top_features, pca_top_events = self.pca_application(pm_data_complete, selected_feats=pm_filt_stats_index) 

        feat_extract_df_dict = {
            "representative_events": pm_representative_events,
            "ml_feat_indices": pm_filt_stats_index,
            "ml_feat_names": pm_filt_stats_name,
            "pca_explained_var": pca_explained_var,
            "pca_top_events": pca_top_events
        }

        # feat_extract_df_dict_scaled = {
        #     "representative_events": pm_representative_events_scaled,
        #     "ml_feat_indices": pm_filt_stats_index_scaled,
        #     "ml_feat_names": pm_filt_stats_name_scaled,
        #     "pca_explained_var": pca_explained_var_scaled,
        #     "pca_top_events": pca_top_events_scaled
        # }

        # feat_extract_df_dict_scaled_partial = {
        #     "representative_events": pm_representative_events_scaled,
        #     "ml_feat_indices": pm_filt_stats_index_scaled_partial,
        #     "ml_feat_names": pm_filt_stats_name_scaled_partial,
        #     "pca_explained_var": pca_explained_var_scaled_partial,
        #     "pca_top_events": pca_top_events_scaled_partial
        # }

        # Store the feature extraction data in a file
        feat_extract_path = os.path.join(self.res_dir, f"{bench_name}_{normalization_method}_feature_extract.json")
        conv_data = data_feats.convert_dataframes(feat_extract_df_dict)

        with (open(feat_extract_path, "w", encoding="utf-8")) as f:
            json.dump(conv_data, f, indent=2)

        # feat_extract_path_scaled = os.path.join(self.res_dir, f"{bench_name}_feature_extract_scaled.json")
        # conv_data_scaled = data_feats.convert_dataframes(feat_extract_df_dict_scaled)

        # with (open(feat_extract_path_scaled, "w", encoding="utf-8")) as f:
        #     json.dump(conv_data_scaled, f, indent=2)

        # feat_extract_path_scaled_partial = os.path.join(self.res_dir, f"{bench_name}_feature_extract_partial-scaled.json")
        # conv_data_scaled_partial = data_feats.convert_dataframes(feat_extract_df_dict_scaled_partial)

        # with (open(feat_extract_path_scaled_partial, "w", encoding="utf-8")) as f:
        #     json.dump(conv_data_scaled_partial, f, indent=2)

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
            "machine_learning": {               # SFS and MI setup
                "use_mi": False,                # Enable MI
                "use_sfs": True,                # Enable SFS
                "mi_feats": 0,                  # How many features to reduce to in MI 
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

