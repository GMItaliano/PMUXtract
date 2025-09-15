import logging
import os
from datetime import datetime
import pandas as pd
import re


FILENAME_PATTERN = re.compile(
    r'^(?:(?P<vm1>[^_]+_ps_\d+_s_\d+)'  # optional VM spec
    r'_ev_(?P<event_code>0x[0-9A-Fa-f]+-0x[0-9A-Fa-f]+)'
    r'(?:_(?P<interf>interf_[^_]+_[^_]+_[^_]+))?'
    r'_(?P<workload>[^_]+(?:_[^_]+)*)_)?'
    r'(?P<interf_type>(?:interf(?:_cc_(?P<cc_interf>\d+)_(?P<cc_solo>\d+))?|[a-z]+(?:_[A-Za-z0-9-]+)*))_'
    r'(?P<cpu_count>\d+)cpu_'
    r'(?P<monitor_type>pm|bm)_(?:counts|median)\.csv$'
    r'|^(?P<barefile>(interf(?:_cc_(?P<cc_interf_b>\d+)_(?P<cc_solo_b>\d+)(?:-(?P<cc_size_b>\d+)))?|interf|solo))\.csv$'
)



def parse_filename(fname: str) -> dict:
    fname = os.path.basename(fname)
    m = FILENAME_PATTERN.match(fname)
    if not m:
        raise ValueError(f"Filename does not match expected pattern: {fname}")
    gd = m.groupdict()

    # If it's a minimal file
    if gd.get("barefile"):
        return {
            'interf_type': gd['barefile'],
            'cc_interf': int(gd['cc_interf_b']) if gd.get('cc_interf_b') else None,
            'cc_solo': int(gd['cc_solo_b']) if gd.get('cc_solo_b') else None,
            'cpu_count': None,
            'monitor_type': None,
            'guest1': None,
            'guest2': None,
            'period': None,
            'samples': None,
            'event_code': None,
            'workload': None,
        }

    # Standard case
    result = {
        'guest1': None,
        'period': None,
        'samples': None,
        'event_code': gd.get('event_code'),
        'guest2': None,
        'interf_type': gd.get('interf_type'),
        'workload': gd.get('workload'),
        'monitor_type': gd.get('monitor_type'),
        'cpu_count': int(gd['cpu_count']) if gd.get('cpu_count') else None,
        'cc_interf': int(gd['cc_interf']) if gd.get('cc_interf') else None,
        'cc_solo': int(gd['cc_solo']) if gd.get('cc_solo') else None,
    }

    if gd.get("vm1"):
        vm1 = gd['vm1']
        guest1, rest = vm1.split('_ps_')
        period, samples = rest.split('_s_')
        result.update({
            'guest1': guest1,
            'period': period,
            'samples': samples,
        })

    if gd.get("interf"):
        segs = gd['interf'].split('_', 3)
        result['guest2'] = segs[1]

    return result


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

def get_common_events_across_scenarios(pm_data):
    # Start with the set of events from the first scenario
    common_cols = set(next(iter(pm_data.values())).columns)

    # Intersect with the events of each other scenario
    for df in pm_data.values():
        common_cols &= set(df.columns)

    return sorted(common_cols)


def filter_events_by_scenario_variance(data_df, variance_threshold=0.1, min_scenarios=3):
    """
    Analyzes a feature-augmented DataFrame to identify events that show high variance
    between different interference scenarios, indicating sensitivity to interference.
    
    Parameters:
    -----------
    data_df : pd.DataFrame
        Feature-augmented DataFrame with columns: ['scenario', 'ev_name', 'ev_value', ...]
        where scenario indicates different interference types (solo, interf_cc_X_Y, etc.)
    
    variance_threshold : float, default=0.1
        Minimum coefficient of variation (std/mean) required for an event to be considered
        as varying significantly between scenarios
    
    min_scenarios : int, default=3
        Minimum number of scenarios an event must appear in to be considered for analysis
    
    Returns:
    --------
    list
        List of event names that show significant variance between scenarios
    
    dict
        Dictionary with detailed variance statistics for each event:
        {
            'ev_name': {
                'coefficient_of_variation': float,
                'mean_across_scenarios': float,
                'std_across_scenarios': float,
                'scenario_count': int,
                'scenario_values': dict  # {scenario: ev_value}
            }
        }
    """
    
    # Group by event name to analyze variance across scenarios
    variance_analysis = {}
    high_variance_events = []
    
    for event_name in data_df['ev_name'].unique():
        event_data = data_df[data_df['ev_name'] == event_name]
        
        # Skip events that don't appear in enough scenarios
        scenario_count = len(event_data['scenario'].unique())
        if scenario_count < min_scenarios:
            continue
        
        # Calculate mean ev_value across scenarios for this event
        scenario_means = event_data.groupby('scenario')['ev_value'].mean()
        
        # Skip events with zero mean (avoid division by zero)
        overall_mean = scenario_means.mean()
        if overall_mean == 0:
            continue
        
        # Calculate coefficient of variation across scenarios
        scenario_std = scenario_means.std()
        coefficient_of_variation = scenario_std / overall_mean
        
        # Store detailed analysis
        variance_analysis[event_name] = {
            'coefficient_of_variation': coefficient_of_variation,
            'mean_across_scenarios': overall_mean,
            'std_across_scenarios': scenario_std,
            'scenario_count': scenario_count,
            'scenario_values': scenario_means.to_dict()
        }
        
        # Check if variance meets threshold
        if coefficient_of_variation >= variance_threshold:
            high_variance_events.append(event_name)
    
    # Sort events by coefficient of variation (descending)
    high_variance_events.sort(
        key=lambda x: variance_analysis[x]['coefficient_of_variation'], 
        reverse=True
    )
    
    print(f"[Helper] 🔍 Variance Analysis Results:")
    print(f"[Helper] Total events analyzed: {len(variance_analysis)}")
    print(f"[Helper] Events with high variance (>= {variance_threshold}): {len(high_variance_events)}")
    print(f"[Helper] High variance events: {high_variance_events[:10]}...")  # Show top 10
    
    # Log detailed statistics for top events
    print(f"[Helper] 📊 Top 5 Most Variable Events:")
    for i, event in enumerate(high_variance_events[:5]):
        stats = variance_analysis[event]
        print(f"  {i+1}. {event}:")
        print(f"     CoV: {stats['coefficient_of_variation']:.3f}, "
              f"Mean: {stats['mean_across_scenarios']:.2f}, "
              f"Scenarios: {stats['scenario_count']}")
    
    return high_variance_events, variance_analysis


def retrieve_event_data(feature_data_dict, raw_data_dict, event_names, scenarios=None):
    """
    Retrieves both feature-augmented and raw data for specified events and scenarios.
    
    Parameters:
    -----------
    feature_data_dict : dict
        Dictionary with scenario names as keys and feature-augmented DataFrames as values
        Structure: {scenario: DataFrame with ['ev_name', 'ev_value', 'ev_mean', 'ev_variance', ...]}
    
    raw_data_dict : dict
        Dictionary with scenario names as keys and raw timeseries DataFrames as values
        Structure: {scenario: DataFrame with event names as columns and timeseries as rows}
    
    event_names : list
        List of event names to retrieve data for
    
    scenarios : list, optional
        List of specific scenarios to retrieve. If None, retrieves all available scenarios
    
    Returns:
    --------
    dict
        Dictionary containing retrieved data:
        {
            'feature_data': {
                scenario: DataFrame with filtered feature data for specified events
            },
            'raw_data': {
                scenario: DataFrame with filtered raw data for specified events
            },
            'available_scenarios': list of scenarios found in both datasets,
            'available_events': list of events found in both datasets,
            'missing_events': list of events not found in data,
            'missing_scenarios': list of scenarios not found in data
        }
    """
    
    # Determine available scenarios
    feature_scenarios = set(feature_data_dict.keys())
    raw_scenarios = set(raw_data_dict.keys())
    available_scenarios = list(feature_scenarios.intersection(raw_scenarios))
    
    if scenarios is None:
        scenarios = available_scenarios
    else:
        # Check for missing scenarios
        missing_scenarios = [s for s in scenarios if s not in available_scenarios]
        scenarios = [s for s in scenarios if s in available_scenarios]
    
    # Initialize result dictionaries
    filtered_feature_data = {}
    filtered_raw_data = {}
    missing_events = []
    available_events = []
    
    # Process each scenario
    for scenario in scenarios:
        # Get feature data for this scenario
        if scenario in feature_data_dict:
            feature_df = feature_data_dict[scenario]
            if isinstance(feature_df, list):
                # Convert list of dictionaries to DataFrame
                feature_df = pd.DataFrame(feature_df)
            
            # Filter by event names
            scenario_feature_data = feature_df[feature_df['ev_name'].isin(event_names)]
            filtered_feature_data[scenario] = scenario_feature_data
        
        # Get raw data for this scenario
        if scenario in raw_data_dict:
            raw_df = raw_data_dict[scenario]
            
            # Get intersection of requested events and available columns
            available_event_cols = [ev for ev in event_names if ev in raw_df.columns]
            scenario_missing = [ev for ev in event_names if ev not in raw_df.columns]
            
            # Filter by available event columns
            if available_event_cols:
                scenario_raw_data = raw_df[available_event_cols].copy()
                filtered_raw_data[scenario] = scenario_raw_data
            
            # Track missing events
            missing_events.extend(scenario_missing)
    
    # Determine available events across all scenarios
    if filtered_feature_data:
        feature_events = set()
        for df in filtered_feature_data.values():
            if not df.empty:
                feature_events.update(df['ev_name'].unique())
    
    if filtered_raw_data:
        raw_events = set()
        for df in filtered_raw_data.values():
            raw_events.update(df.columns)
    
    available_events = list(feature_events.intersection(raw_events) if 'feature_events' in locals() and 'raw_events' in locals() else [])
    missing_events = list(set(missing_events))
    missing_scenarios = list(set(scenarios) - set(available_scenarios)) if 'missing_scenarios' not in locals() else missing_scenarios
    
    # Summary statistics
    print(f"[Helper] 📊 Data Retrieval Summary:")
    print(f"[Helper] Requested events: {len(event_names)}")
    print(f"[Helper] Available events: {len(available_events)}")
    print(f"[Helper] Missing events: {len(missing_events)} - {missing_events}")
    print(f"[Helper] Requested scenarios: {len(scenarios)}")
    print(f"[Helper] Available scenarios: {len(available_scenarios)}")
    print(f"[Helper] Missing scenarios: {len(missing_scenarios)} - {missing_scenarios}")
    
    # Feature data summary
    if filtered_feature_data:
        print(f"[Helper] 📈 Feature Data Retrieved:")
        for scenario, df in filtered_feature_data.items():
            print(f"  {scenario}: {len(df)} rows, {len(df['ev_name'].unique()) if not df.empty else 0} unique events")
    
    # Raw data summary
    if filtered_raw_data:
        print(f"[Helper] 📉 Raw Data Retrieved:")
        for scenario, df in filtered_raw_data.items():
            print(f"  {scenario}: {df.shape[0]} samples, {df.shape[1]} events")
    
    return {
        'feature_data': filtered_feature_data,
        'raw_data': filtered_raw_data,
        'available_scenarios': available_scenarios,
        'available_events': available_events,
        'missing_events': missing_events,
        'missing_scenarios': missing_scenarios if 'missing_scenarios' in locals() else []
    }