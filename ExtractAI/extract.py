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

# Feature Selection
import networkx as nx
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_regression, SequentialFeatureSelector
from sklearn.tree import DecisionTreeRegressor

# Store format
import json

# Get the absolute path of the project root
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Add the project root to sys.path
sys.path.append(project_root)

from arch.arm.pmuv3 import pmu
from ExtractAI import organize
from ExtractAI import data_feats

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
        
        if not paths["framework"]:
            self.main_dir = os.path.join(paths["root_dir"], "framework-ml-perf/ExtractAI")
        else:
            self.main_dir = paths["root_dir"]

        if os.path.exists(paths["res_dir"]):
            self.res_dir = paths["res_dir"]
        else:
            self.res_dir = os.path.join(self.main_dir, "results")
        
        if os.path.exists(paths["wrk_dir"]):
            self.wrk_dir = paths["wrk_dir"]
            return 1
        elif paths["wrk_dir"] == "" and paths["framework"]:
            self.wrk_dir = os.path.join(paths["root_dir"], "framework-ml-perf/wrkdir")
        else:
            print(f"[FE] ❗ Error: Work directory {paths['wrk_dir']} does not exist or Not enabled the framework. Please check the configuration.")   
            return 0

    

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


    def order_counter_info(self, out_dir):

        for sub_dirname in os.listdir(out_dir):
            subdir_path = os.path.join(out_dir, sub_dirname)
            if os.path.isdir(subdir_path):

                for filename in os.listdir(subdir_path):
                    if filename.endswith(".csv"):
                        file_path = os.path.join(subdir_path, filename)
                        logging.info(f"[FE] 🛈 Counter: Organizing file: {file_path}")
                        df = pd.read_csv(file_path, header=None)

                        df = df[
                                    ~(
                                        (df[0] == "ev_number") &
                                        (df[1] == "ev_name") &
                                        (df[2] == "ev_value")
                                    )
                                ]

                        df.columns = self.field_names
                        df["ev_number"] = df["ev_number"].astype(int)
                        df.sort_values(by='ev_number', inplace=True)
                        df.to_csv(file_path, index=False, header=True)

###########################
#### Helper Functions #####
###########################

    def transform_scenario_data(self, scenario_name, scenario_data_list):
        """
        Transforms a list of DataFrames for a given scenario into a single-row DataFrame.
        The resulting DataFrame has:
        - Columns: ev_name (each event)
        - One row: the mean ev_value for each event in that scenario.
        """
        if not scenario_data_list:
            logging.warning(f"[WARNING] No data for {scenario_name}, skipping...")
            return None

        # Concatenate all DataFrames for the scenario
        df = pd.concat(scenario_data_list, ignore_index=True)
        # Ensure ev_value is numeric (should already be, but just in case)
        df["ev_value"] = pd.to_numeric(df["ev_value"], errors="coerce")
        # Drop ev_number since it's not needed
        df.drop(columns=["ev_number"], inplace=True)

        # Group by ev_name and take the mean of ev_value (if there are duplicates)
        pivot_df = df.groupby("ev_name")["ev_value"].mean().to_frame().T  # single-row DataFrame

        # Set the index to the scenario name
        pivot_df.index = [scenario_name]

        return pivot_df
    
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
    
    def select_important_evs(self, similar_pairs, event_df):

        # Step 1: Identify representative and redundant events
        main_ev = set()      # Representative events (to keep)
        repeated_ev = set()  # Redundant events (to drop)

        for e1, e2, _ in similar_pairs:
            main_ev.add(e1)  # Assume e1 is the main event
            repeated_ev.add(e2)  # Assume e2 is redundant
        print(f"[FE] 🛈 Ev Selection: Main Evs: {main_ev}\n [FE] 🛈 Ev Selection: Repeated Evs: {repeated_ev}")

        # Ensure we don’t remove main events if they are marked as redundant elsewhere
        repeated_ev -= main_ev  

        # Step 2: Filter the event DataFrame
        event_df_filtered = event_df.drop(columns=repeated_ev, errors='ignore')
        print(f"[FE] 🛈 Ev Selection: Filtered Events: {event_df_filtered}")


        logging.info(f"=== Filtered Events ===")
        for event in event_df_filtered.columns:
            logging.info(f"{event}")
        logging.info("======= END =======")

        return event_df_filtered

    def select_representative_events(self, similar_pairs, importance_df):
        """
        Build a graph where each node is an event, and edges exist between events with correlation > threshold.
        Then, for each connected component, select the event with the highest importance (lowest composite score).
        Returns a list of representative events.
        """
        G = nx.Graph()
        # Add edges for each similar pair
        for e1, e2, corr in similar_pairs:
            G.add_edge(e1, e2, weight=corr)
        # Also ensure all events in importance_df appear as nodes
        for event in importance_df.index:
            if event not in G:
                G.add_node(event)
        print("[FE] 🛈 GRAPH nodes & edges:", G.number_of_nodes(), G.number_of_edges())
        
        logging.info(f"[FE] 🛈 Main links: {len(list(nx.connected_components(G)))}") ## ! DEBUG

        representatives = []
        for component in nx.connected_components(G):
            comp_events = list(component)
            logging.info(f"[FE] ⛓️‍💥 Component links: {len(comp_events)}")
            missing = [e for e in comp_events if e not in importance_df.index]
            if missing:
                logging.warning(f"Missing events in importance_df: {missing}")
                continue  # skip or raise error
            comp_importance = importance_df.loc[comp_events]
            # The event with the smallest score is considered most important
            rep_event = comp_importance.sort_values('score').index[0]
            representatives.append(rep_event)


        logging.info(f"=== Representative Events ===")
        for i, event in enumerate(representatives):
            logging.info(f"Component {i+1}: {event}")
        logging.info("======= END =======")

        organize.visualize_event_graph_to_file(similar_pairs, importance_df, representatives, file_path=self.plot_path)
            
        return representatives
    
### Understanding the PCA ###

    def compute_feature_importance(self, pca, feature_names, n_components=None):
        """
        Computes an importance score for each feature based on the PCA loadings.

        Parameters:
        pca: A fitted PCA object.
        feature_names: List of feature names (i.e. events).
        n_components: Number of principal components to consider (default: all).
        
        Returns:
        A DataFrame with features and their computed importance, sorted by importance.
        """
        # Use all components if n_components is not specified
        if n_components is None:
            n_components = pca.n_components_
        
        # pca.components_ shape: (n_components, n_features)
        # pca.explained_variance_ratio_ shape: (n_components,)
        # We compute the weighted absolute loading for each feature.
        loadings = np.abs(pca.components_[:n_components, :])
        weights = pca.explained_variance_ratio_[:n_components]
        
        # Multiply each component's loadings by its explained variance ratio and sum across components
        feature_importance = np.sum(loadings * weights[:, np.newaxis], axis=0)
        
        importance_df = pd.DataFrame({
            'event': feature_names,
            'importance': feature_importance
        })
        importance_df = importance_df.sort_values('importance', ascending=False)

        logging.info("=== Feature Importance ===")
        for _, row in importance_df.iterrows():
            logging.info(f"{row['event']}: {row['importance']}")
        logging.info("======= END =======")
        
        return importance_df
    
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
        sfs = SequentialFeatureSelector(estimator, 
                                        n_features_to_select=n_features_to_select,
                                        direction='forward')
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
    def compute_subdirectory_correlation(self, subdir_path):
        """
        For a given subdirectory, read all CSV files, transform each into a Series where
        index = ev_name and value = ev_value (after filtering out 0 values), then compute
        the correlation matrix between events (columns) across all files.
        Returns the correlation matrix.
        """
        rows = []  # To store each CSV file's event values as a Series

        for filename in os.listdir(subdir_path):
            if filename.endswith("_sum.csv") :
                file_path = os.path.join(subdir_path, filename)
                df = pd.read_csv(file_path, header=None)
                df.columns = self.field_names  # Expected: ['ev_number', 'ev_name', 'ev_value']

                # Ensure ev_value is numeric
                df["ev_value"] = pd.to_numeric(df["ev_value"], errors="coerce")
            
                # Group by ev_name and take mean if there are duplicates,
                # then convert the result into a Series (index: ev_name, value: ev_value)
                row = df.groupby("ev_name")["ev_value"].mean()
                rows.append(row)

        if not rows:
            logging.warning(f"[WARNING] No data found in subdirectory: {subdir_path}")
            return None

        # Combine all rows into a DataFrame (each row = one file's measurements)
        final_df = pd.DataFrame(rows)
        if "ev_name" in df.columns:
            final_df = final_df.drop(columns=["ev_name"], errors="ignore")
        # final_df now has columns = event names, rows = individual CSV files

        # Compute the Spearman correlation between events (i.e. between columns)
        corr_matrix = final_df.corr(method="kendall").round(2)

        self.plot_path = os.path.join(subdir_path, "plots")
        organize.store_correlations_plots(corr_matrix, self.plot_path, subdir_path)

        return corr_matrix, final_df

    # apply machine learning to the data to retrieve the most relevant features 
    def apply_ml_relevant_features(self, data, use_mi=False, use_sfs=True, baseline_metric="ev_value", base_feats=6):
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

        features_df = df_interference.drop(columns=["scenario", "ev_name", "difference_from_baseline","ev_number"])
        scaler = StandardScaler()
        filtered_data = scaler.fit_transform(features_df)

        if (use_mi) and (target is None):
            raise ValueError("A target variable must be provided for supervised feature selection.")

        if use_mi and use_sfs:
            end_filt_data, end_indices = self.ml_combined(filtered_data, target, n_features_to_select=([self.fe_config["machine_learning"]["mi_feats"],self.fe_config["machine_learning"]["mi_feats"]] if self.fe_config["machine_learning"]["use_mi"] else None))
        if use_mi:
            end_filt_data, end_indices = self.mi_application(filtered_data, target, n_features_to_select=(self.fe_config["machine_learning"]["mi_feats"] if self.fe_config["machine_learning"]["mi_feats"] else base_feats))
        else:
            end_filt_data, end_indices = self.sfs_application(filtered_data, target, n_features_to_select=(self.fe_config["machine_learning"]["mi_feats"] if self.fe_config["machine_learning"]["mi_feats"] else base_feats))



        logging.info(f"====== ML Relevant Features by {'MI' if use_mi else 'SFS'} ====== ")
        logging.info(f"#### Filtered Data #### \n {end_filt_data}")
        logging.info(f"#### Feature Indices #### \n {end_indices}")
        logging.info(f"====== END ====== ")

        return end_filt_data, end_indices

    # apply the PCA to the data to retrieve the most important features
    def pca_application(self, data, selected_feats, n_components=2, use_complete_data=0, events_count=4, pca_threshold=0.85):
        """
        Filters data_df to the selected events and applies PCA.
        Returns the transformed data and the explained variance ratio.
        """
        if not use_complete_data:
            filtered_data = data
        else:
            metadata = data[["scenario", "ev_name", "ev_number"]]
            features = data.drop(columns=["scenario", "ev_name", "ev_number"])   
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(features)
            filtered_data = scaled_data[:,selected_feats]
        
        #filtered_data = data
        filt_row, filt_columns= filtered_data.shape

        if filt_columns < n_components or filt_row < n_components:
            print(f"[FE] <PCA ⚠️> Number of components ({n_components}) exceeds the number of features ({filt_columns if filt_columns < filt_row else filt_row})") 
            n_components = min(filt_columns, filt_row)
            print(f"[FE] <PCA 💡> Number of components adjusted to: {n_components}")

        print(f"[FE] PCA filtered Data: {filtered_data[:3]}")
        pca = PCA(n_components=n_components)
        transformed = pca.fit_transform(filtered_data)
        explained_var = pca.explained_variance_ratio_

        # HACK: Check the number of components that are necessary to reach the threshold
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


        if not use_complete_data and isinstance(filtered_data, pd.DataFrame):                           
            ev_name = filtered_data.columns.tolist()
            top_features = self.compute_feature_importance(pca, ev_name)
        else:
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
        if use_complete_data:
            for scenario, group in df_pca_result_filt.groupby("ev_name"):
                logging.info(f"#### EV name: {scenario} ####")
                logging.info(group)
            logging.info(f"#### Top Events #### \n {top_events}")
        logging.info(f"==== END ====")

        return transformed, explained_var, top_features, top_events
    
    
#####################
### Main Function ###
#####################


    def apply_extraction(self, use_complete_data=0, use_mi=0, use_sfs=0, use_pca=0):
        # Dictionary to store similar event pairs for each subdirectory
        feat_extract_df_dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        os.makedirs(self.res_dir, exist_ok=True)

        # Iterate over each subdirectory in self.res_dir
        for bench in os.listdir(self.res_dir):                  # /results/bench
            bench_path = os.path.join(self.res_dir, bench)
            if not os.path.isdir(bench_path):
                continue  # Skip files
    
            for wl in os.listdir(bench_path):                   # /results/bench/wl
                wl_path = os.path.join(bench_path, wl)
                if not os.path.isdir(wl_path):
                    continue
                
                for sub_dirname in os.listdir(wl_path):         # /results/bench/wl/itype
                    subdir_path = os.path.join(wl_path, sub_dirname)
                    if not os.path.isdir(subdir_path):
                        continue

                    logging.info(f"[CURRENT FE PROCESS] Processing subdirectory: {sub_dirname} ⚙️")
                    corr_matrix, df_subdir= self.compute_subdirectory_correlation(subdir_path)

                    if corr_matrix is None:
                        continue
                    
                    ###################################### APPLYING FEATURE SELECTION ######################################

                    # Retrieve pairs of events with correlation above 0.8
                    similar_pairs = self.get_similar_event_pairs(corr_matrix, threshold=self.fe_config["corr_threshold"])
                    # Retrive the most important events from the similar events
                    imp_evs = self.analyze_important_events(similar_pairs, df_subdir)
                    # Define the best events for similar events
                    representative_events = self.select_representative_events(similar_pairs, imp_evs)

                    ############################ RETRIEVE THE DATA FOR THE ML RELEVANT FEATURES and PCA ############################

                    if use_complete_data:               # Retrieve all data from the subdirectory and apply it in PCA
                        subdir_data = glob.glob(f"{subdir_path}/*_sum.csv")
                        dfs = []
                        for file in subdir_data:
                            df = pd.read_csv(file)
                            # If the file is 'solo_sum.csv', label it as 'solo'; otherwise, use the file name (without _sum.csv)
                            if "solo_sum.csv" in file:
                                scenario_label = "solo"
                            else:
                                scenario_label = os.path.basename(file).replace("_sum.csv", "")
                            df["scenario"] = scenario_label  # Add scenario column for tracking
                            dfs.append(df)

                        df_all = pd.concat(dfs, ignore_index=True)
                        df_mean = df_all.groupby(["scenario", "ev_name", "ev_number"]).mean().reset_index()
                        df_data = df_mean[df_mean["ev_name"].isin(representative_events)].copy()
                        df_data = df_data.reset_index(drop=True)
                    else:                               # Just the main events and their values
                        df_data = self.select_important_evs(similar_pairs, df_subdir) 

                    ### Store the Dataframe in a CSV file
                    df_data.to_csv(os.path.join(subdir_path, "selected_events.csv"), index=False)

                    ###################################### APPLYING ML RELEVANT FEATURES ######################################

                    if (use_mi or use_sfs) and use_complete_data:
                        _, filtered_indices = self.apply_ml_relevant_features(df_data, 
                                                                            use_mi=use_mi, 
                                                                            use_sfs=use_sfs,
                                                                            baseline_metric="ev_value",
                                                                            base_feats=6) 

                    ###################################### APPLYING PCA ######################################

                    if use_pca: 
                        if use_complete_data:
                            selected_feats = filtered_indices
                            df_data = df_data
                        else:
                            selected_feats = representative_events
                            
                        pca_transformed, pca_explained_var, pca_top_features, pca_top_events = self.pca_application(df_data, 
                                                                                                                    selected_feats=selected_feats, 
                                                                                                                    n_components=fe_config["pca"]["pca_feats"], 
                                                                                                                    use_complete_data=use_complete_data, 
                                                                                                                    events_count=self.fe_config["pca"]["pca_ev_extract"],
                                                                                                                    pca_threshold=self.fe_config["pca"]["pca_threshold"]) 
                    
                    print("\n[FE] ✅ PCA Transformed Data (first few rows):")
                    print(pca_transformed[:10])  # Display the first few rows of the transformed data
                    print("\n[FE] ✅ PCA Explained Variance Ratio")
                    print("\n[FE] ✅ PCA Top Features")
                    print("\n[FE] ✅ PCA Top Events: \n", pca_top_events)

                    ### STORE THE IMPORTANT DATA of each subdir IN DICTS ###
                    feat_extract_df_dict[bench][wl][sub_dirname] = {
                        #"data": df_data,
                        #"similar_pairs": similar_pairs,
                        #"important_events": imp_evs.head(10),
                        "representative_events": representative_events,
                        "ml_feat_indices": filtered_indices,
                        #"pca_transformed": pca_transformed,
                        "pca_explained_var": pca_explained_var,
                        #"pca_top_features": pca_top_features,
                        "pca_top_events": pca_top_events
                    }

                    organize.save_pca_table_as_image(pca_top_events, self.plot_path)

        return feat_extract_df_dict
    

    def collect_org_dir(self, org_dir):
        pm_data = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
        bm_data = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))

        if not os.path.isdir(org_dir):
            raise ValueError(f"{org_dir} is not a valid directory.")

        for bench in sorted(os.listdir(org_dir)):
            bench_path = os.path.join(org_dir, bench)
            if not os.path.isdir(bench_path):
                continue

            for vm in os.listdir(bench_path):
                vm_path = os.path.join(bench_path, vm)
                if not os.path.isdir(vm_path):
                    continue

                for wl in os.listdir(vm_path):
                    wl_path = os.path.join(vm_path, wl)

                    for f in os.listdir(wl_path):
                        fpath = os.path.join(wl_path, f)
                        if not f.endswith(".csv"):
                            continue
                        try:
                            meta_ib = organize.parse_filename(f)
                            itype = meta_ib["interf_type"] or "solo"
                            mtype = meta_ib["monitor_type"]
                            df = pd.read_csv(fpath)

                            if mtype == "pm":
                                pm_data[bench][vm][wl][itype] = df
                            elif mtype == "bm":
                                bm_data[bench][vm][wl][itype] = df
                        except ValueError as e:
                            logging.warning(f"[WARN] Skipping {f}: {e}")

        return pm_data, bm_data
    
    def process_feats(self, bench, vm, wl, itype, pm_events, use_expanded_feats=0):
        """
        Processes pre-grouped PM and BM summary files by bench/vm/wl/interf_type.
        Expects pm_files and bm_files to be lists of file paths.
        """

        if pm_events.empty:
            logging.warning(f"Skipping {bench}/{vm}/{wl}/{itype}: No files found.")
            return

        os.makedirs(self.res_dir, exist_ok=True)
        ev_results = {}
        counter_results = []

        logging.info(f"[FE] Processing {bench}/{vm}/{wl} with {itype}...")

        # ── Process PM Summary Files ─────────────────────────────
        if not pm_events.empty:
            counter_results = []

            for ev_index, ev_name in enumerate(pm_events):
                
                ev_sum = pm_events[ev_name].sum()
                if ev_sum > 0:
                    ev_results = {
                        "ev_number": ev_index,
                        "ev_name": ev_name,
                        "ev_value": ev_sum
                    }

                    if use_expanded_feats:
                        feats = data_feats.extract_features_expanded(pm_events[ev_name])
                    else:
                        feats = data_feats.extract_features(pm_events[ev_name])

                    ev_results = ev_results | feats
                    counter_results.append(ev_results)
                else:
                    logging.info(f"[REMOVED] Event: {ev_name}, due to being 0")

            filename = f"{itype}_sum.csv"
            path_dir = os.path.join(self.res_dir, bench, vm, wl)
            output_path = os.path.join(path_dir, filename)

            self.store_counter_info(counter_results, output_path)

            

###################################################
### Main Function to run the feature extraction ###
###################################################

    def fe_main(self, paths_flag=0):

        if not paths_flag:
            organized_dir = os.path.join(self.wrk_dir, "organized_results")
        else:
            organized_dir = self.wrk_dir
        
        if self.fe_config["use_expanded_feats"]:
            self.field_names = self.expanded_csv_field_names
        else:
            self.field_names = self.extra_csv_field_names

        ## remove the results dir to work correctly
        if self.fe_config["clean_files"]:
            if os.path.exists(self.res_dir):
                print(f"[FE] ❗ Deleting {self.res_dir} ❗")
                shutil.rmtree(self.res_dir)
                os.makedirs(self.res_dir, exist_ok=True)

        log_dir = os.path.join(self.res_dir, "logs")
        logging = organize.setup_logging(log_dir)

        pm_data = []
        
        pm_data, _ = self.collect_org_dir(organized_dir)

        for bench in pm_data:
            for vm in pm_data[bench]:
                for wl in pm_data[bench][vm]:
                    for itype in pm_data[bench][vm][wl]:
                        pm_files = pm_data[bench][vm][wl][itype]
                        #bm_files = bm_data[bench][vm][wl].get(itype, [])
                        self.process_feats(bench, vm, wl, itype, pm_files, use_expanded_feats=self.fe_config["use_expanded_feats"])     

        self.order_counter_info(self.res_dir)

        feat_extract_df_dict = self.apply_extraction(use_complete_data=self.fe_config["use_complete_data"], 
                                                     use_mi=self.fe_config["machine_learning"]["use_mi"], 
                                                     use_sfs=self.fe_config["machine_learning"]["use_sfs"], 
                                                     use_pca=self.fe_config["pca"]["use_pca"])  

        # Store the feature extraction data in a file
        feat_extract_path = os.path.join(self.res_dir, "feat_extract.json")
        conv_data = data_feats.convert_dataframes(feat_extract_df_dict)

        with (open(feat_extract_path, "w", encoding="utf-8")) as f:
            json.dump(conv_data, f, indent=2)

        print(f"[FE] 💾 Feature extraction data stored in {feat_extract_path}")
        

#############
# TEST MAIN #
#############

if __name__ == "__main__":    

    paths = {
        "root_dir": "/home/goncalo/ML-perf/Interference-Profiler"
    }

    fe_config = {                       # Adicionar um readme
        "clean_files": True,            # quiem quiser apaga
        "use_expanded_feats": False,
        "use_complete_data": True,      # juntar com a anterior
        "corr_threshold": 0.9,
        "machine_learning": {
            "use_mi": False,
            "use_sfs": True,
            "mi_feats": 0,              # usar como flag para ativar
            "sfs_feats": 7,
        },
        "pca": {
            "use_pca": True,
            "pca_feats": 5,
            "pca_threshold": 0.9,
            "pca_ev_extract": 8
        }
    }

    fe = feature_extraction()
    fe.init_feat_extraction(paths, fe_config)
    fe.fe_main()

