import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
from collections import defaultdict
from sklearn.decomposition import PCA

#### Preprocessing for PCA on Timeseries Data ####

EPSILON = 1e-8
MIN_DENOMINATOR = 1e-3  # Minimum denominator to avoid division by very small numbers

def pca_timeseries_preprocess(data, representative_events, logger=None):

    if "solo" not in data:
        raise ValueError("No 'solo' baseline scenario found in raw data")
    
    # Get baseline and interference scenarios
    baseline_df = data["solo"].copy()
    interference_scenarios = {k: v for k, v in data.items() if k != "solo"}
    
    if not interference_scenarios:
        raise ValueError("No interference scenarios found in raw data")
    
    print(f"[PCA-TS] Processing baseline ({baseline_df.shape}) and {len(interference_scenarios)} interference scenarios")
    
    # Filter to representative events only
    available_events = [ev for ev in representative_events if ev in baseline_df.columns]
    if not available_events:
        raise ValueError("No representative events found in raw data columns")
    
    print(f"[PCA-TS] Using {len(available_events)} representative events: {available_events[:5]}...")
    
    # Prepare baseline data
    baseline_filtered = baseline_df[available_events].copy()
    
    # Handle missing values and prepare data
    if baseline_filtered.isnull().any().any():
        print("[PCA-TS] Warning: Found NaN values in baseline, filling with median")
        baseline_filtered = baseline_filtered.fillna(baseline_filtered.median())
    
    # Compute baseline statistics for each event
    baseline_stats = {
        'mean': baseline_filtered.mean(),
        'std': baseline_filtered.std(),
        'median': baseline_filtered.median()
    }
    
    # Process interference scenarios and compute impact
    interference_impacts = []
    scenario_labels = []
    
    for scenario_name, scenario_df in interference_scenarios.items():
        # Filter to same events
        scenario_filtered = scenario_df[available_events].copy()
        
        # Handle missing values
        if scenario_filtered.isnull().any().any():
            scenario_filtered = scenario_filtered.fillna(scenario_filtered.median())
        
        min_samples = min(len(baseline_filtered), len(scenario_filtered))
        baseline_truncated = baseline_filtered.iloc[:min_samples]
        scenario_truncated = scenario_filtered.iloc[:min_samples]
        
        # Compute relative interference impact for each time point
        # Prevent division by very small values for numerical stability
        denominator = baseline_truncated + EPSILON
        denominator = denominator.mask(denominator.abs() < MIN_DENOMINATOR, np.sign(denominator) * MIN_DENOMINATOR)
        impact_timeseries = (scenario_truncated - baseline_truncated) / denominator
        # cap extreme impact values to avoid outliers
        impact_timeseries = impact_timeseries.clip(lower=-1e3, upper=1e3)
        
        # Store impact data
        interference_impacts.append(impact_timeseries)
        scenario_labels.extend([scenario_name] * len(impact_timeseries))
        
        print(f"[PCA-TS] Processed {scenario_name}: {impact_timeseries.shape} impact samples")
    
    # Combine all interference impact data
    if not interference_impacts:
        raise ValueError("No valid interference impact data generated")
    
    combined_impact_df = pd.concat(interference_impacts, ignore_index=True)
    
    print(f"[PCA-TS] Combined impact data shape: {combined_impact_df.shape}")
    print(f"[PCA-TS] Impact statistics:")
    for col in combined_impact_df.columns[:5]:  # Show first 5 events
        impact_stats = combined_impact_df[col]
        print(f"  {col}: mean={impact_stats.mean():.3f}, std={impact_stats.std():.3f}, range=[{impact_stats.min():.3f}, {impact_stats.max():.3f}]")

    return combined_impact_df, scenario_labels, available_events

###########################################

#### PCA application with interference impact focus using raw timeseries data

def pca_timeseries_application(raw_data_dict, representative_events, config, selected_feats=None, feats_data=None, logger=None):
    """
    Apply PCA directly to raw timeseries data instead of feature augmentation.
    
    This approach:
    1. Uses raw event counts over time (preserves temporal patterns)
    2. Focuses on interference impact by computing baseline differences
    3. Identifies events most affected by interference in the time domain
    """
    
    # Configuration
    n_components = config.get("pca_n_components", 5)
    pca_threshold = config.get("pca_threshold", 0.9)
    events_count = config.get("pca_ev_extract", 8)
    workload_impact_flag = config.get("workload_impact", False)
    
    if logger:
        logger.info("[PCA-TS] Starting Raw Timeseries PCA Analysis")
    else:
        print("[PCA-TS] Starting Raw Timeseries PCA Analysis")

    combined_impact_df, scenario_labels, available_events = pca_timeseries_preprocess(raw_data_dict, representative_events, logger=logger)
    
    # Adjust n_components if necessary
    max_components = min(combined_impact_df.shape[0], combined_impact_df.shape[1])
    if n_components > max_components:
        print(f"[PCA-TS] Adjusting components from {n_components} to {max_components}")
        n_components = max_components
    
    # Apply PCA to interference impact data
    print(f"[PCA-TS] Applying PCA with {n_components} components to {combined_impact_df.shape}")
    
    pca = PCA(n_components=n_components, random_state=42)
    transformed_data = pca.fit_transform(combined_impact_df)
    explained_variance = pca.explained_variance_ratio_
    
    # Determine number of components to retain based on threshold
    cumulative_variance = np.cumsum(explained_variance)
    reached = np.flatnonzero(cumulative_variance >= pca_threshold)
    n_components_retain = int(reached[0] + 1) if reached.size else len(explained_variance)
    if not reached.size:
        print(f"[PCA-TS] Requested variance {pca_threshold:.1%} was not reached; "
              f"retaining all fitted components ({cumulative_variance[-1]:.1%}).")
    
    print(f"[PCA-TS] Explained variance: {explained_variance[:n_components_retain]}")
    print(f"[PCA-TS] Cumulative variance: {cumulative_variance[:n_components_retain]}")
    print(f"[PCA-TS] Retaining {n_components_retain} components explaining {cumulative_variance[n_components_retain - 1]:.1%} variance")
    
    # Create loading scores (feature importance)
    component_names = [f"PC{i+1}" for i in range(n_components)]
    loading_scores = pd.DataFrame(
        pca.components_.T, 
        index=available_events, 
        columns=component_names
    )

    if workload_impact_flag:
        # If workload impact analysis is enabled, compute interference impact
        logger.info("[PCA-TS] Analyzing workload impact on interference events")

        # Each row represents an event in a scenario. PCA loadings are indexed
        # by event, whereas transformed scores are indexed by observation.
        retained_columns = component_names[:n_components_retain]
        event_loadings = loading_scores[retained_columns].copy()
        event_loadings["ev_name"] = event_loadings.index
        scenario_frames = []
        for scenario in dict.fromkeys(scenario_labels):
            frame = event_loadings.copy()
            frame["scenario"] = scenario
            scenario_frames.append(frame)
        df_pca_result = pd.concat(scenario_frames, ignore_index=True)

        top_interference_events = pca_workload_impact_events(
            df_pca_result,  # Now includes scenario and ev_name columns like pca_feats_application
            feats_data,
            top_feats=selected_feats,
            events_count=events_count,
            filt_columns=component_names[:n_components_retain],  # Use retained components
            pca_explained_var=explained_variance[:n_components_retain],
            logger=logger
        )  

    else:
        logger.info("[PCA-TS] Analyzing top interference events based on loading scores")
        pca_data = {
            'transformed_data': transformed_data,
            'explained_variance': explained_variance,
            'loading_scores': loading_scores,
            'component_names': component_names,
            'scenario_labels': scenario_labels
        } 

        top_interference_events = pca_base_events_extraction(
            pca_data, 
            loading_scores, 
            events_count=events_count,  
            logger=logger
        )
    
    return {
        'transformed_data': transformed_data[:, :n_components_retain],
        'explained_variance': explained_variance[:n_components_retain],
        'loading_scores': loading_scores.iloc[:, :n_components_retain],
        'top_interference_events': top_interference_events,
        'component_names': component_names[:n_components_retain],
        'pca_model': pca
    } , top_interference_events

### PCA Application with Interference Impact Focus using Augmented Features ###

def pca_feats_application(data, selected_feats, config, logger=None):
    """
    Filters data_df to the selected events and applies PCA.
    Enhanced to focus on interference impact by computing differences from baseline.
    Returns the transformed data and the explained variance ratio.
    """
    n_components=config["pca_n_components"]
    events_count=config["pca_ev_extract"]
    pca_threshold=config["pca_threshold"]
                    
    metadata = data[["scenario", "ev_name", "ev_number"]]
    features = data.drop(columns=["scenario", "ev_name", "ev_number"])   
    
    filtered_data = features.iloc[:,selected_feats]
    filtered_stats = [features.columns[i] for i in selected_feats]
    logger.debug(f"[PCA] check if the features to use is correct: {filtered_stats}")

    print(f"[FE] PCA using original filtered data (no baseline/interference split)")
    pca_input = filtered_data
    pca_metadata = metadata

    filt_row, filt_columns = pca_input.shape

    if filt_columns < n_components or filt_row < n_components:
        logger.debug(f"[FE] <PCA ⚠️> Number of components ({n_components}) exceeds the number of features ({filt_columns if filt_columns < filt_row else filt_row})") 
        n_components = min(filt_columns, filt_row)
        logger.debug(f"[FE] <PCA 💡> Number of components adjusted to: {n_components}")

    print(f"[FE] PCA input data sample: {pca_input.iloc[:3] if hasattr(pca_input, 'iloc') else pca_input[:3]}")
    
    pca = PCA(n_components=n_components)
    transformed = pca.fit_transform(pca_input)
    explained_var = pca.explained_variance_ratio_

    cumulative_variance = np.cumsum(explained_var)
    reached = np.flatnonzero(cumulative_variance >= pca_threshold)
    pcs_count = int(reached[0] + 1) if reached.size else len(explained_var)
    if not reached.size:
        logger.warning(
            "Requested PCA variance %.1f%% was not reached; retaining %d components explaining %.1f%%",
            pca_threshold * 100, pcs_count, cumulative_variance[-1] * 100,
        )
    else:
        logger.info("Retaining %d components explaining %.1f%% variance",
                    pcs_count, cumulative_variance[pcs_count - 1] * 100)
    
    column_names = [f"PC{i+1}" for i in range(n_components)]
    transformed_filt = transformed[:, :pcs_count] # Filter the transformed data
    df_pca_result_filt = pd.DataFrame(transformed_filt, columns=column_names[:pcs_count])
    df_pca_result_filt["scenario"] = pca_metadata["scenario"]
    df_pca_result_filt["ev_name"] = pca_metadata["ev_name"]

    print(f"[FE] ✅ PCA Result (first {events_count} rows):")
    print(df_pca_result_filt[:events_count])

    top_events = pca_workload_impact_events(df_pca_result_filt, 
                                            data, 
                                            top_feats=filtered_stats, 
                                            events_count=events_count, 
                                            filt_columns=column_names[:pcs_count], 
                                            pca_explained_var=explained_var[:pcs_count], 
                                            logger=logger) # Find the best events after applying PCA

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

    loading_scores = pd.DataFrame(pca.components_.T, index=filtered_stats, columns=column_names)
    top_features = loading_scores.abs().sort_values(by=column_names[:pcs_count], ascending=False).head(10)
    print(f"[FE] ✅ PCA Top Features: {top_features}")

    logger.info(f"=== PCA Info === ")
    logger.info(f"#### Transformed #### \n {transformed}")
    logger.info(f"#### Explained Var #### \n {explained_var}")
    logger.info(f"#### Top Features #### \n {top_features}")
    for scenario, group in df_pca_result_filt.groupby("ev_name"):
        logger.info(f"#### EV name: {scenario} #### \n {group}")
    logger.info(f"#### Top Events #### \n {top_events}")
    logger.info(f"==== END ====")

    return transformed, explained_var, top_features, top_events
    

#####################################
### PCA Related Events Extraction ###
#####################################

def pca_base_events_extraction(pca_data, loading_scores, events_count=2, logger=None):

    n_components_retain = pca_data['transformed_data'].shape[1]
    transformed_data = pca_data['transformed_data']
    component_names = pca_data['component_names']
    scenario_labels = pca_data['scenario_labels']


    # Find events with highest absolute loading scores
    loading_importance = loading_scores.iloc[:, :n_components_retain].abs().sum(axis=1).sort_values(ascending=False)
    top_interference_events = loading_importance.head(events_count)
    
    logger.info(f"[PCA-TS] Top {events_count} events by interference impact:")
    for event, importance in top_interference_events.items():
        variance_explained = loading_importance[event]
        logger.info(f"  {event}: importance={importance:.3f}")
    
    # Create result summary
    result_df = pd.DataFrame(transformed_data[:, :n_components_retain], 
                             columns=component_names[:n_components_retain])
    result_df['scenario'] = scenario_labels
    
    # Aggregate by scenario to see which scenarios show most interference
    scenario_impact = result_df.groupby('scenario').agg({
        col: ['mean', 'std'] for col in component_names[:n_components_retain]
    }).round(3)

    logger.info(f"[PCA-TS] Scenario interference impact summary:")
    logger.info(f"{scenario_impact}")

    if logger:
        logger.info(f"=== PCA Timeseries Analysis Results ===")
        logger.info(f"Components retained: {n_components_retain}")
        logger.info(f"Explained variance: {pca_data['explained_variance'][:n_components_retain]}")
        logger.info(f"Top interference events: {list(top_interference_events.index)}")
        logger.info(f"======= END =======")

    return top_interference_events, result_df


def pca_workload_impact_events(df_pca_results, data, top_feats=None, events_count=2, filt_columns=None, pca_explained_var=None, logger=None):
    # Compute contribution as Euclidean norm of principal components
    sorting_value = 0
    for col in filt_columns:
        logger.info(f"[FE] PCA Column: {col}")
        sorting_value += (df_pca_results[col]**2)

    df_pca_results["contribution"] = np.sqrt(sorting_value)
    
    # Since PCA was applied to interference impact data (relative to baseline),
    # all data here represents interference effects, not baseline values
    print(f"[FE] Analyzing interference impact for {len(df_pca_results['ev_name'].unique())} of expected {events_count} events")
    
    # Calculate workload impact metrics for each event
    workload_impacts = []
    scenarios_num = df_pca_results["scenario"].nunique()
    scenarios = df_pca_results["scenario"].unique()
    
    for event_name in df_pca_results["ev_name"].unique():
        event_data = df_pca_results[df_pca_results["ev_name"] == event_name]

        if event_data.empty or len(event_data) < scenarios_num:
            continue
        
        # Calculate impact metrics in PCA space
        event_contributions = event_data["contribution"]
        # event_positions = event_data[filt_columns]
        
        # Basic metrics
        avg_contribution = event_contributions.mean()

        dict_results, sum_result_value, dev_interf_value = calculate_workload_impact(data, event_name, value_columns=top_feats, pca_explained_var=pca_explained_var)

        workload_impact = (
            ((avg_contribution / len(event_data) +                    # Base interference strength
            sum_result_value) *                     # Total interference
            dev_interf_value) #/                     # Deviation in interference
            # len(event_data)                         # Normalize by occurrences
        )
        
        workload_impacts.append({
            "ev_name": event_name,
            "workload_impact": workload_impact,
            "avg_contribution": avg_contribution,
            "sum_interf_analysis_result": sum_result_value,
            "dev_interf_analysis_result": dev_interf_value,
            "frequency": len(event_data)  # How often event appears across scenarios
        })
    
    # Create DataFrame and sort by workload impact
    impact_df = pd.DataFrame(workload_impacts)
    if impact_df.empty:
        print("[FE] Warning: No workload impact data calculated")
        return pd.DataFrame()
    
    # Normalize workload impact for better interpretability
    max_impact = impact_df["workload_impact"].max()
    if max_impact > 0:
        impact_df["workload_impact"] /= max_impact
    else:
        impact_df["workload_impact"] = 0

    x = impact_df["workload_impact"].to_numpy(dtype=float)
    x = x - np.max(x)               # for numerical stability
    soft = np.exp(x)
    soft = soft / soft.sum()
    impact_df["workload_impact_soft"] = soft

    # Enhanced sorting: prioritize workload impact
    top_workload_events = impact_df.sort_values(
        by="workload_impact_soft",
        ascending=False
    ).head(events_count)
    
    print(f"[FE] ✅ PCA Top {len(df_pca_results['ev_name'].unique())} Workload-Impact Events:")
    print(top_workload_events[["ev_name", "workload_impact_soft"]])

    logger.info(f"=== Top {len(df_pca_results['ev_name'].unique())} Workload-Impact Events ===")
    for _, row in top_workload_events.iterrows():
        logger.info(f"🎯 {row['ev_name']}: impact={row['workload_impact']:.3f}, "
                    f"avg_contribution={row['avg_contribution']:.3f}, "
                    f"sum_interf_analysis_result={row['sum_interf_analysis_result']:.3f}, "
                    f"dev_interf_analysis_result={row['dev_interf_analysis_result']:.3f}, "
                    f"freq={row['frequency']}")
    logger.info("======= END =======")

    return top_workload_events

def _original_pca_extracted_events(self, df_pca_results, events_count, filt_columns):
    """Fallback to original method if interference analysis fails"""
    sorting_value = 0
    for col in filt_columns:
        sorting_value += (df_pca_results[col]**2)
    
    df_pca_results["contribution"] = np.sqrt(sorting_value)
    
    top_events_by_scenario = (
        df_pca_results.groupby("ev_name", group_keys=False)
        .apply(lambda x: x.nlargest(events_count, "contribution"))
    )
    
    overall_counts = top_events_by_scenario["ev_name"].value_counts().reset_index()
    overall_counts.columns = ["ev_name", "frequency"]
    
    avg_contribution = (
        top_events_by_scenario.groupby("ev_name")["contribution"]
        .sum()
        .reset_index()
        .rename(columns={"contribution": "sum_contribution"})
    )
    
    overall_summary = pd.merge(overall_counts, avg_contribution, on="ev_name")
    overall_summary = overall_summary.sort_values(
        by=["frequency", "sum_contribution"], ascending=[False, False]
    )
    
    return overall_summary.head(events_count)

def _pca_extracted_events_old(df_pca_results, events_count=2, filt_columns=None, logger=None):

        sorting_value = 0
        for col in filt_columns: # Compute the sorting value
            logger.info(f"[FE] PCA Column: {col}")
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
            by=["frequency", "avg_contribution"], ascending=[False, False] # Fixed: both should be descending
        )

        top_overall = overall_summary.head(events_count)

        print(f"[FE] ✅ PCA Top {events_count} Overall Events:")
        print(top_overall)

        logger.info(f"=== Top {events_count} Events by Contribution ===")
        for _, row in top_overall.iterrows():
            logger.info(f"{row['ev_name']}: {row['frequency']} (avg. contribution: {row['avg_contribution']})")
        logger.info("======= END =======")

        return top_overall

##### Extra utility functions for PCA analysis #####

def calculate_workload_impact(data, event_name, value_columns=None, pca_explained_var=None):
    """
    Calculate average values across interference scenarios for a specific event,
    relative to solo baseline.
    """
    
    # Default columns if none specified
    if value_columns is None:
        value_columns = ["ev_value", "ev_mean"]
    else:
        # check how many PCA features there were used
        if pca_explained_var is not None:
            size = min(len(value_columns), len(pca_explained_var))
            value_columns = value_columns[:size] # Limit to available PCA features
    # Filter data for this specific event
    event_data = data[data["ev_name"] == event_name]
    
    if event_data.empty:
        return {col: {'avg_interference': 0, 'solo_baseline': None, 'relative_change': 0} 
                for col in value_columns}
    
    # Get interference scenario values (excluding solo)
    interference_data = event_data[event_data["scenario"] != "solo"]
    
    results = {}
    avg_interf_value = 0
    sum_interf_value = 0
    dev_interf_value = 0
    index = 0

    for column in value_columns:
        # Calculate average across interference scenarios
        if interference_data.empty:
            rel_avg_interference = 0
            rel_sum_interference = 0
            rel_dev_interference = 0
        else:
            rel_avg_interference = interference_data[column].mean()
            rel_sum_interference = interference_data[column].sum() * pca_explained_var[index]
            rel_dev_interference = interference_data[column].std() * pca_explained_var[index]
            rel_dev_interference = min(rel_dev_interference, 1)  # Cap at 1 for relative deviation

        results[column] = {
            #'relative_avg_interference': rel_avg_interference,
            'relative_sum_interference': rel_sum_interference,
            'relative_dev_interference': rel_dev_interference
        }
        #avg_interf_value += rel_avg_interference
        sum_interf_value += rel_sum_interference
        dev_interf_value += rel_dev_interference
        index += 1

    return results, sum_interf_value, dev_interf_value


#########################
### Main PCA Function ###
#########################

def pca_main(data, config, features_data, method="timeseries", logger=None):

    # Step 1: validate/Prepare data


    # Step 2: Select PCA method based on configuration
    if method == "timeseries":
        if logger:
            logger.info("[PCA] Using Timeseries PCA Application")
        return pca_timeseries_application(data, config["representative_events"], config, 
                                          selected_feats=config.get("selected_feats"), 
                                          feats_data=features_data, 
                                          workload_impact_flag=config.get("workload_impact_flag"), 
                                          logger=logger)
    elif method == "features":
        if logger:
            logger.info("[PCA] Using Features PCA Application")
        return pca_feats_application(data, config.get("selected_feats", []), config, logger=logger)
    else:
        raise ValueError(f"Unsupported PCA method: {method}. Supported methods are 'timeseries' and 'features'.")

