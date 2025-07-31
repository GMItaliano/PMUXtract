import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
from collections import defaultdict
from sklearn.decomposition import PCA

#### PCA application with interference impact focus using raw timeseries data

def pca_timeseries_application(raw_data_dict, representative_events, config, logger=None):
    """
    Apply PCA directly to raw timeseries data instead of feature augmentation.
    
    This approach:
    1. Uses raw event counts over time (preserves temporal patterns)
    2. Focuses on interference impact by computing baseline differences
    3. Identifies events most affected by interference in the time domain
    
    Args:
        raw_data_dict: Dict with scenario names as keys, DataFrames as values
                      Each DataFrame has columns as event names, rows as time samples
        representative_events: List of event names to focus analysis on
        config: Configuration dictionary with PCA parameters
        logger: Logger instance
    
    Returns:
        - transformed_data: PCA-transformed timeseries
        - explained_variance: Explained variance ratio for each component
        - loading_scores: Feature importance for each PC
        - interference_impact_events: Events most affected by interference
    """
    
    # Configuration
    n_components = config.get("pca_n_components", 5)
    pca_threshold = config.get("pca_threshold", 0.9)
    events_count = config.get("pca_ev_extract", 8)
    
    if logger:
        logger.info("[PCA-TS] Starting Raw Timeseries PCA Analysis")
    else:
        print("[PCA-TS] Starting Raw Timeseries PCA Analysis")
    
    # Validate input data
    if not raw_data_dict:
        raise ValueError("Empty raw data dictionary provided")
    
    if "solo" not in raw_data_dict:
        raise ValueError("No 'solo' baseline scenario found in raw data")
    
    # Get baseline and interference scenarios
    baseline_df = raw_data_dict["solo"].copy()
    interference_scenarios = {k: v for k, v in raw_data_dict.items() if k != "solo"}
    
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
        
        # Ensure same number of samples (truncate or pad if necessary)
        min_samples = min(len(baseline_filtered), len(scenario_filtered))
        baseline_truncated = baseline_filtered.iloc[:min_samples]
        scenario_truncated = scenario_filtered.iloc[:min_samples]
        
        # Compute relative interference impact for each time point
        # Using relative change: (interference - baseline) / (baseline + epsilon)
        epsilon = 1e-8
        impact_timeseries = (scenario_truncated - baseline_truncated) / (baseline_truncated.abs() + epsilon)
        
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
    
    # Remove zero-variance features
    feature_variances = combined_impact_df.var()
    low_variance_events = feature_variances[feature_variances < 1e-8].index.tolist()
    
    if low_variance_events:
        print(f"[PCA-TS] Removing {len(low_variance_events)} zero-variance events: {low_variance_events}")
        combined_impact_df = combined_impact_df.drop(columns=low_variance_events)
        available_events = [ev for ev in available_events if ev not in low_variance_events]
    
    if combined_impact_df.shape[1] == 0:
        raise ValueError("No events with variance remaining after filtering")
    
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
    n_components_retain = np.argmax(cumulative_variance >= pca_threshold) + 1
    
    print(f"[PCA-TS] Explained variance: {explained_variance[:n_components_retain]}")
    print(f"[PCA-TS] Cumulative variance: {cumulative_variance[:n_components_retain]}")
    print(f"[PCA-TS] Retaining {n_components_retain} components for {pca_threshold:.1%} variance")
    
    # Create loading scores (feature importance)
    component_names = [f"PC{i+1}" for i in range(n_components)]
    loading_scores = pd.DataFrame(
        pca.components_.T, 
        index=available_events, 
        columns=component_names
    )
    
    # Find events with highest absolute loading scores
    loading_importance = loading_scores.iloc[:, :n_components_retain].abs().sum(axis=1).sort_values(ascending=False)
    top_interference_events = loading_importance.head(events_count)
    
    print(f"[PCA-TS] Top {events_count} events by interference impact:")
    for event, importance in top_interference_events.items():
        variance_explained = loading_importance[event]
        print(f"  {event}: importance={importance:.3f}")
    
    # Create result summary
    result_df = pd.DataFrame(transformed_data[:, :n_components_retain], 
                           columns=component_names[:n_components_retain])
    result_df['scenario'] = scenario_labels
    
    # Aggregate by scenario to see which scenarios show most interference
    scenario_impact = result_df.groupby('scenario').agg({
        col: ['mean', 'std'] for col in component_names[:n_components_retain]
    }).round(3)
    
    print(f"[PCA-TS] Scenario interference impact summary:")
    print(scenario_impact)
    
    if logger:
        logger.info(f"=== PCA Timeseries Analysis Results ===")
        logger.info(f"Components retained: {n_components_retain}")
        logger.info(f"Explained variance: {explained_variance[:n_components_retain]}")
        logger.info(f"Top interference events: {list(top_interference_events.index)}")
        logger.info(f"======= END =======")
    
    return {
        'transformed_data': transformed_data[:, :n_components_retain],
        'explained_variance': explained_variance[:n_components_retain],
        'loading_scores': loading_scores.iloc[:, :n_components_retain],
        'top_interference_events': top_interference_events,
        'component_names': component_names[:n_components_retain],
        'scenario_impact_summary': scenario_impact,
        'pca_model': pca
    }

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

    # Enhanced: Focus on interference impact by computing baseline differences
    baseline_data = data[data["scenario"] == "solo"].copy()
    interference_data = data[data["scenario"] != "solo"].copy()
    
    if not baseline_data.empty and not interference_data.empty:
        # Create baseline lookup for each event
        baseline_lookup = {}
        for _, row in baseline_data.iterrows():
            ev_name = row["ev_name"]
            baseline_values = row[filtered_stats].values
            baseline_lookup[ev_name] = baseline_values
        
        # Compute interference impact (difference from baseline)
        impact_rows = []
        impact_metadata = []
        
        for _, row in interference_data.iterrows():
            ev_name = row["ev_name"]
            if ev_name in baseline_lookup:
                current_values = row[filtered_stats].values
                baseline_values = baseline_lookup[ev_name]
                # Compute relative change to emphasize interference impact
                impact = (current_values - baseline_values) / (baseline_values + 1e-8)  # Avoid division by zero
                impact_rows.append(impact)
                impact_metadata.append({
                    "scenario": row["scenario"],
                    "ev_name": ev_name,
                    "ev_number": row["ev_number"]
                })
        
        if impact_rows:
            impact_df = pd.DataFrame(impact_rows, columns=filtered_stats)
            impact_metadata_df = pd.DataFrame(impact_metadata)
            
            print(f"[FE] PCA using interference impact data (shape: {impact_df.shape})")
            pca_input = impact_df
            pca_metadata = impact_metadata_df
        else:
            print(f"[FE] PCA fallback to original filtered data")
            pca_input = filtered_data
            pca_metadata = metadata
    else:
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
    df_pca_result_filt["scenario"] = pca_metadata["scenario"]
    df_pca_result_filt["ev_name"] = pca_metadata["ev_name"]

    print(f"[FE] ✅ PCA Result (first {events_count} rows):")
    print(df_pca_result_filt[:events_count])

    top_events = pca_related_events(df_pca_result_filt, data, top_feats=filtered_stats, events_count=events_count, filt_columns=column_names[:pcs_count], logger=logger) # Find the best events after applying PCA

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

def pca_related_events(df_pca_results, data, top_feats=None, events_count=2, filt_columns=None, logger=None):

    # Compute contribution as Euclidean norm of principal components
    sorting_value = 0
    for col in filt_columns:
        logger.info(f"[FE] PCA Column: {col}")
        sorting_value += (df_pca_results[col]**2)

    df_pca_results["contribution"] = np.sqrt(sorting_value)
    
    # Since PCA was applied to interference impact data (relative to baseline),
    # all data here represents interference effects, not baseline values
    print(f"[FE] Analyzing interference impact for {len(df_pca_results['ev_name'].unique())} events")
    
    # Calculate workload impact metrics for each event
    workload_impacts = []
    scenarios_num = df_pca_results["scenario"].nunique()
    scenarios = df_pca_results["scenario"].unique()
    
    for event_name in df_pca_results["ev_name"].unique():
        event_data = df_pca_results[df_pca_results["ev_name"] == event_name]

        if event_data.empty or scenarios_num < len(event_data):
            continue
        
        # Calculate impact metrics in PCA space
        event_contributions = event_data["contribution"]
        # event_positions = event_data[filt_columns]
        
        # Basic metrics
        avg_contribution = event_contributions.mean()

        dict_results, result_value = calculate_event_averages_vs_solo(data, event_name, top_feats)

        workload_impact = (
            avg_contribution +                  # Base interference strength
            result_value *          # Interference sensitivity
            len(event_data)
        )

        # # Distance from origin in PCA space (indicates total interference magnitude)
        # distances_from_origin = []
        # for _, row in event_positions.iterrows():
        #     distance = np.sqrt(sum(row[col]**2 for col in filt_columns))
        #     distances_from_origin.append(distance)
        
        # avg_distance_from_origin = np.mean(distances_from_origin)
        # max_distance_from_origin = np.max(distances_from_origin)
        
        # # Enhanced interference sensitivity metrics
        # # 1. Coefficient of Variation: how much the event varies relative to its mean
        # coefficient_of_variation = contribution_std / (avg_contribution + 1e-8)
        
        # # 2. Dynamic Range: ratio of max to min (shows response range)
        # dynamic_range = max_contribution / (min_contribution + 1e-8)
        
        # # 3. PCA Space Spread: how spread out the event is across all principal components
        # pca_spread = 0
        # for col in filt_columns:
        #     col_values = event_positions[col]
        #     pca_spread += col_values.std()
        # pca_spread = pca_spread / len(filt_columns)  # Average spread across components
        
        # # 4. Peak-to-Average Ratio: measure of interference spikes
        # peak_to_avg_ratio = max_contribution / (avg_contribution + 1e-8)
        
        # # 5. Stability Measure: inverse of coefficient of variation (higher = more stable/consistent)
        # stability = 1.0 / (coefficient_of_variation + 1e-8)
        
        # Enhanced workload impact score focused on interference detection capability
        # Prioritize events that show:
        # - High variability (good interference detection)
        # - High dynamic range (responds well to interference)
        # - High average contribution (significant in PCA space)
        # - Good spread across PCA components (captures different interference aspects)
        
        workload_impacts.append({
            "ev_name": event_name,
            "workload_impact": workload_impact,
            "avg_contribution": avg_contribution,
            #"interf_analysis": dict_results,
            "interf_analysis_result": result_value,
            "frequency": len(event_data)  # How often event appears across scenarios
        })
    
    # Create DataFrame and sort by workload impact
    impact_df = pd.DataFrame(workload_impacts)
    if impact_df.empty:
        print("[FE] Warning: No workload impact data calculated")
        return pd.DataFrame()
    
    # Enhanced sorting: prioritize workload impact
    top_workload_events = impact_df.sort_values(
        by="workload_impact", 
        ascending=False
    ).head(events_count)
    
    print(f"[FE] ✅ PCA Top {events_count} Workload-Impact Events:")
    print(top_workload_events[["ev_name", "workload_impact"]])

    logger.info(f"=== Top {events_count} Workload-Impact Events ===")
    for _, row in top_workload_events.iterrows():
        logger.info(f"🎯 {row['ev_name']}: impact={row['workload_impact']:.3f}, "
                    f"avg_contribution={row['avg_contribution']:.3f}, "
                    f"interf_analysis_result={row['interf_analysis_result']:.3f}, freq={row['frequency']}")
    logger.info("======= END =======")

    return top_workload_events

def _original_pca_related_events(self, df_pca_results, events_count, filt_columns):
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

def _pca_related_events_old(df_pca_results, events_count=2, filt_columns=None, logger=None):
        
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

def calculate_event_averages_vs_solo(data, event_name, value_columns=None):
    """
    Calculate average values across interference scenarios for a specific event,
    relative to solo baseline.
    """
    
    # Default columns if none specified
    if value_columns is None:
        value_columns = ["ev_value", "ev_mean"]
    
    # Filter data for this specific event
    event_data = data[data["ev_name"] == event_name]
    
    if event_data.empty:
        return {col: {'avg_interference': 0, 'solo_baseline': None, 'relative_change': 0} 
                for col in value_columns}
    
    # Get solo baseline values
    solo_data = event_data[event_data["scenario"] == "solo"]
    
    # Get interference scenario values (excluding solo)
    interference_data = event_data[event_data["scenario"] != "solo"]
    
    results = {}
    result_value = 0

    for column in value_columns:
        if column not in event_data.columns:
            print(f"[WARNING] Column '{column}' not found in data for event '{event_name}'")
            results[column] = {
                'avg_interference': 0,
                'solo_baseline': None,
                'relative_change': 0
            }
            continue
        
        # Get solo baseline value
        solo_value = solo_data[column].iloc[0] if not solo_data.empty else None
        
        # Calculate average across interference scenarios
        if interference_data.empty:
            avg_interference = 0
            relative_change = 0
        else:
            avg_interference = interference_data[column].mean()
            
            # Calculate relative change from solo baseline
            if solo_value is not None and solo_value != 0:
                relative_change = (avg_interference - solo_value) / solo_value
            else:
                relative_change = 0
        
        results[column] = {
            'avg_interference': avg_interference,
            'solo_baseline': solo_value,
            'relative_change': relative_change
        }
        result_value += (relative_change + avg_interference)
    
    return results, result_value 