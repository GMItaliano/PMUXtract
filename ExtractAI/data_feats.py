import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis, gmean, hmean, mode


# Feature Selection
from sklearn.cluster import KMeans

def extract_features(event_data):
    """
    Given an array of event values, compute statistical features.
    
    Args:
        event_data (array-like): List or NumPy array of event values.

    Returns:
        dict: Dictionary with statistical features.
    """
    event_data = np.array(event_data)  # Ensure it's a NumPy array

    var_bias=1e-6 
    std_bias=1e-6

    var_val = np.var(event_data) + var_bias
    std_val = np.std(event_data) + std_bias

    log_ev_var = np.log(var_val)
    log_ev_std = np.log(std_val)

    # Basic statistics
    features = {
        "ev_mean": np.mean(event_data),
        "ev_variance": var_val,  # Adding bias to avoid division by zero
        "ev_std_dev": std_val,  # Adding bias to avoid division by zero
        #"ev_log_var": log_ev_var,
        #"ev_log_std": log_ev_std,
        "ev_min": np.min(event_data),
        "ev_max": np.max(event_data),
        "ev_median": np.median(event_data),
        "ev_skewness": skew(event_data),                                        # Measures asymmetry
        "ev_kurtosis": kurtosis(event_data),                                    # Measures peakedness
        "ev_IQR": np.percentile(event_data, 75) - np.percentile(event_data, 25) # Interquartile range
    }

    features_names = list(features.keys())

    return features, features_names


def extract_features_expanded(event_data):
    """
    Given an array of event values, compute a comprehensive set of descriptive statistics.
    
    Args:
        event_data (array-like): List or NumPy array of event values.

    Returns:
        dict: Dictionary with statistical features.
    """
    # Convert to numpy array of floats
    data = np.array(event_data, dtype=float)
    
    # Count missing values and filter them out
    ev_missing = int(np.count_nonzero(np.isnan(data)))
    valid = data[~np.isnan(data)]
    
    # Basic counts and sums
    ev_count = valid.size
    ev_sum = valid.sum()
    
    # Location measures
    ev_mean = valid.mean() if ev_count > 0 else np.nan
    ev_median = np.median(valid) if ev_count > 0 else np.nan
    try:
        ev_mode = float(mode(valid, nan_policy='omit').mode[0])
    except:
        ev_mode = np.nan
    
    # Dispersion measures
    ev_variance = valid.var(ddof=0) if ev_count > 0 else np.nan
    ev_std_dev = valid.std(ddof=0) if ev_count > 0 else np.nan
    ev_range = (valid.max() - valid.min()) if ev_count > 0 else np.nan
    ev_IQR = (np.percentile(valid, 75) - np.percentile(valid, 25)) if ev_count > 0 else np.nan
    ev_mad = np.mean(np.abs(valid - ev_mean)) if ev_count > 0 else np.nan
    ev_cv = (ev_std_dev / ev_mean) if (ev_count > 0 and ev_mean != 0) else np.nan
    
    # Shape measures
    ev_skewness = skew(valid, bias=False) if ev_count > 2 else np.nan
    ev_kurtosis = kurtosis(valid, fisher=True, bias=False) if ev_count > 3 else np.nan
    
    # Percentiles
    ev_q1 = np.percentile(valid, 25) if ev_count > 0 else np.nan
    ev_q3 = np.percentile(valid, 75) if ev_count > 0 else np.nan
    ev_p10 = np.percentile(valid, 10) if ev_count > 0 else np.nan
    ev_p90 = np.percentile(valid, 90) if ev_count > 0 else np.nan
    
    # Advanced means (positive data)
    try:
        ev_geometric_mean = gmean(valid[valid > 0]) if np.any(valid > 0) else np.nan
    except:
        ev_geometric_mean = np.nan
    try:
        ev_harmonic_mean = hmean(valid[valid > 0]) if (np.all(valid >= 0) and np.any(valid > 0)) else np.nan
    except:
        ev_harmonic_mean = np.nan

    # Compile features
    features = {
        "ev_min": np.min(event_data),
        "ev_max": np.max(event_data),
        "ev_mean": ev_mean,
        "ev_median": ev_median,
        "ev_mode": ev_mode,
        "ev_variance": ev_variance,
        "ev_std_dev": ev_std_dev,
        "ev_range": ev_range,
        "ev_IQR": ev_IQR,
        "ev_mad": ev_mad,
        "ev_cv": ev_cv,
        "ev_skewness": ev_skewness,
        "ev_kurtosis": ev_kurtosis,
        "ev_q1": ev_q1,
        "ev_q3": ev_q3,
        "ev_p10": ev_p10,
        "ev_p90": ev_p90,
        "ev_geometric_mean": ev_geometric_mean,
        "ev_harmonic_mean": ev_harmonic_mean
    }

    features_names = list(features.keys())

    return features, features_names

def convert_dataframes(obj):
    if isinstance(obj, dict):
        return {k: convert_dataframes(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_dataframes(item) for item in obj]
    elif isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient="records")
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    else:
        return obj