import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
from collections import defaultdict

def apply_normalization(data):
    """
    Apply RobustScaler normalization to each scenario independently.
    
    Args:
        data: Dictionary with scenario names as keys and DataFrames or list of dicts as values
    
    Returns:
        Dictionary with normalized DataFrames
    """
    scale = StandardScaler()
    scaled_data = {}
    
    for scenario, scenario_data in data.items():
        # Convert to DataFrame if it's a list of dictionaries
        if isinstance(scenario_data, list):
            df = pd.DataFrame(scenario_data)
        else:
            df = scenario_data.copy()
        
        # Apply normalization only to numeric columns
        numeric_cols = df.select_dtypes(include=["number"]).columns
        if len(numeric_cols) > 0:
            df[numeric_cols] = scale.fit_transform(df[numeric_cols])
        
        scaled_data[scenario] = df

    return scaled_data

def apply_normalization_by_event(data):
    """
    Apply MinMaxScaler normalization per event (each event normalized independently).
    
    Args:
        data: Dictionary with scenario names as keys and list of dicts as values
    
    Returns:
        Dictionary with normalized data in original format
    """
    # Step 1: Flatten all data into a DataFrame with scenario + ev_name info
    all_rows = []
    for scenario_name, event_list in data.items():
        for ev in event_list:
            ev_copy = ev.copy()
            ev_copy['scenario'] = scenario_name
            all_rows.append(ev_copy)

    if not all_rows:
        print("[NORM] Warning: No data to normalize")
        return data

    full_df = pd.DataFrame(all_rows)

    # Step 2: Normalize per ev_name and per numeric column
    scaled_rows = []
    numeric_cols = full_df.select_dtypes(include=["number"]).columns
    numeric_cols = [col for col in numeric_cols if col not in ['ev_number']]  # Skip ID-like fields

    print(f"[NORM] Normalizing {len(numeric_cols)} numeric columns per event")

    for ev_name, group in full_df.groupby('ev_name'):
        group_scaled = group.copy()
        
        if len(group) > 1:  # Only normalize if we have multiple samples
            scaler = MinMaxScaler()
            group_scaled[numeric_cols] = scaler.fit_transform(group[numeric_cols])
        else:
            # For single samples, set to 0.5 (middle of MinMax range)
            group_scaled[numeric_cols] = 0.5
            
        scaled_rows.append(group_scaled)

    # Step 3: Recombine and restructure into original format
    scaled_df = pd.concat(scaled_rows, ignore_index=True)

    # Step 4: Recreate original dictionary structure
    scaled_data = defaultdict(list)
    for _, row in scaled_df.iterrows():
        scenario = row['scenario']
        ev_dict = row.drop('scenario').to_dict()
        scaled_data[scenario].append(ev_dict)

    return dict(scaled_data)

def normalize_per_event_across_scenarios(data_dict):
    """
    Apply MinMaxScaler normalization globally across all scenarios and events.
    Each feature is normalized using the same scale across all scenarios.
    
    Args:
        data_dict: Dictionary with scenario names as keys, values can be:
                  - DataFrames 
                  - List of dictionaries
    
    Returns:
        Dictionary with normalized DataFrames
    """
    print(f"[NORM] Starting global normalization across {len(data_dict)} scenarios")
    
    # Step 1: Handle different input formats and convert to DataFrames
    scenario_dfs = {}
    for scenario, scenario_data in data_dict.items():
        if isinstance(scenario_data, list):
            # Convert list of dicts to DataFrame
            if scenario_data:  # Check if list is not empty
                df = pd.DataFrame(scenario_data)
            else:
                df = pd.DataFrame()  # Empty DataFrame for empty lists
        else:
            # Already a DataFrame
            df = scenario_data.copy()
        
        scenario_dfs[scenario] = df
        print(f"[NORM] Scenario '{scenario}': {df.shape[0]} events, {df.shape[1]} features")

    # Step 2: Concatenate all DataFrames to get global statistics
    all_dfs = [df for df in scenario_dfs.values() if not df.empty]
    
    if not all_dfs:
        print("[NORM] Warning: No data to normalize")
        return {scenario: pd.DataFrame() for scenario in data_dict.keys()}
    
    combined_df = pd.concat(all_dfs, axis=0, ignore_index=True)
    print(f"[NORM] Combined data shape: {combined_df.shape}")

    # Step 3: Select numeric columns to normalize (exclude ID columns)
    numeric_cols = combined_df.select_dtypes(include=["number"]).columns
    numeric_cols = [col for col in numeric_cols if col not in ['ev_number', 'scenario']]
    
    if not numeric_cols:
        print("[NORM] Warning: No numeric columns found to normalize")
        return scenario_dfs

    print(f"[NORM] Normalizing {len(numeric_cols)} numeric columns: {numeric_cols[:5]}...")

    # Step 4: Fit the scaler globally on all data
    scaler = MinMaxScaler()
    scaler.fit(combined_df[numeric_cols])

    # Step 5: Apply the same scaler to each scenario
    scaled_data = {}
    for scenario, df in scenario_dfs.items():
        if df.empty:
            scaled_data[scenario] = df
            continue
            
        df_copy = df.copy()
        
        # Only normalize columns that exist in this scenario's data
        cols_to_normalize = [col for col in numeric_cols if col in df_copy.columns]
        if cols_to_normalize:
            df_copy[cols_to_normalize] = scaler.transform(df_copy[cols_to_normalize])
        
        scaled_data[scenario] = df_copy
        print(f"[NORM] Normalized scenario '{scenario}': {df_copy.shape}")

    print(f"[NORM] ✅ Global normalization completed")
    return scaled_data

def normalize_data_smart(data_dict, method="global"):
    """
    Smart normalization function that automatically detects data format and applies appropriate normalization.
    
    Args:
        data_dict: Dictionary with scenario data (DataFrames or list of dicts)
        method: "global", "per_event", or "per_scenario"
    
    Returns:
        Dictionary with normalized data
    """
    
    if not data_dict:
        print("[NORM] Warning: Empty data dictionary")
        return data_dict
    
    # Detect data format
    sample_value = next(iter(data_dict.values()))
    is_list_format = isinstance(sample_value, list)
    
    print(f"[NORM] Detected {'list of dicts' if is_list_format else 'DataFrame'} format")
    print(f"[NORM] Using '{method}' normalization method")
    
    try:
        if method == "global":
            return normalize_per_event_across_scenarios(data_dict)
        elif method == "per_event":
            if is_list_format:
                return apply_normalization_by_event(data_dict)
            else:
                # Convert to list format first
                list_format = {}
                for scenario, df in data_dict.items():
                    list_format[scenario] = df.to_dict('records')
                return apply_normalization_by_event(list_format)
        elif method == "per_scenario":
            return apply_normalization(data_dict)
        else:
            raise ValueError(f"Unknown normalization method: {method}")
            
    except Exception as e:
        print(f"[NORM] ❌ Normalization failed with method '{method}': {e}")
        print(f"[NORM] Falling back to per-scenario normalization")
        return apply_normalization(data_dict)