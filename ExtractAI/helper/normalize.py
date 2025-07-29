import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
from collections import defaultdict

def apply_normalization(data):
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

def apply_normalization_by_event(data):
    # Step 1: Flatten all data into a DataFrame with scenario + ev_name info
    all_rows = []
    for scenario_name, event_list in data.items():
        for ev in event_list:
            ev_copy = ev.copy()
            ev_copy['scenario'] = scenario_name
            all_rows.append(ev_copy)

    full_df = pd.DataFrame(all_rows)

    # Step 2: Normalize per ev_name and per numeric column
    scaled_rows = []
    numeric_cols = full_df.select_dtypes(include=["number"]).columns
    numeric_cols = [col for col in numeric_cols if col not in ['ev_number']]  # Skip ID-like fields

    for ev_name, group in full_df.groupby('ev_name'):
        scaler = MinMaxScaler()
        group_scaled = group.copy()
        group_scaled[numeric_cols] = scaler.fit_transform(group[numeric_cols])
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
    # Step 1: Concatenate all DataFrames into one global DataFrame
    combined_df = pd.concat(data_dict.values(), axis=0, ignore_index=True)

    # Step 2: Select numeric columns to normalize
    numeric_cols = combined_df.select_dtypes(include=["number"]).columns

    # Step 3: Fit the scaler globally on each column
    scaler = MinMaxScaler()
    scaler.fit(combined_df[numeric_cols])

    # Step 4: Apply the same scaler to each scenario
    scaled_data = {}
    for scenario, df in data_dict.items():
        df_copy = df.copy()
        df_copy[numeric_cols] = scaler.transform(df_copy[numeric_cols])
        scaled_data[scenario] = df_copy

    return scaled_data