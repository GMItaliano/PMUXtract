import pandas as pd
import logging
import networkx as nx
from math import ceil

try:
    from ExtractAI.helper import plots
except Exception:
    from helper import plots

EPS = 1e-8  
MIN_COMPONENT_SIZE = 2          # Minimum size of a component to consider for group selection
MAX_ISOLATED_SIZE = 6           # Max number of isolated events to keep based on importance
GROUP_KEEP_RATIO = 0.0          # Keep only the top event in each group
MIN_THRESHOLD = 0.8             # Minimum correlation threshold to consider events as similar

debug_flag = True

from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, fcluster

def cluster_events_complete_linkage(corr, threshold=MIN_THRESHOLD):
    # Use absolute correlation for grouping; change if sign matters
    S = corr.abs().fillna(0.0)
    # Convert similarity to distance
    D = 1.0 - S
    # linkage expects condensed distance
    condensed = squareform(D.values, checks=False)
    Z = linkage(condensed, method='complete')
    # Cut at distance 1 - threshold
    labels = fcluster(Z, t=1.0 - threshold, criterion='distance')
    # Map labels to event lists
    clusters = {}
    events = list(S.index)
    for ev, lab in zip(events, labels):
        clusters.setdefault(lab, []).append(ev)
    # Return only clusters with size ≥1, sorted by size desc
    return sorted(clusters.values(), key=len, reverse=True)

def build_mutual_knn_graph(corr, k=3, threshold=MIN_THRESHOLD):
    S = corr.abs().fillna(0.0)
    G = nx.Graph()
    G.add_nodes_from(S.index)
    # for each node, get top-k neighbors over threshold
    topk = {i: set(S.loc[i].drop(i).sort_values(ascending=False)
                         .loc[lambda s: s >= threshold].head(k).index)
            for i in S.index}
    for i in S.index:
        for j in topk[i]:
            if i in topk[j]:  # mutual
                G.add_edge(i, j, weight=S.loc[i, j])
    return G


class CorrelationAnalyzer:
    def __init__(self, data, bench_name, field_names, scaled=None, correlation_config = None, logging=None, plot_path=None):
        self.data = data
        self.bench_name = bench_name
        self.field_names = field_names
        self.scaled = scaled
        self.correlation_config = correlation_config if correlation_config else {}
        self.logging = logging
        self.plot_path = plot_path if plot_path else "./results/plots"

        #return self.apply_correlation(self.data, self.bench_name, scaled=self.scaled)
    
    #########################
    ### Correlation Steps ###
    #########################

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
            rows.append(row.rename(itype))

        # Combine all rows into a DataFrame (each row = one file's measurements)
        final_df = pd.DataFrame(rows)
        # Keep only events (columns) that are valid (non-NaN and non-zero) in more than one row
        valid_counts = (final_df.notna() & (final_df != 0)).sum()
        final_df = final_df.loc[:, valid_counts > 1]

        if "ev_name" in final_df.columns:
            final_df = final_df.drop(columns=["ev_name"], errors="ignore")
        # final_df now has columns = event names, rows = individual CSV files

        # Compute the Spearman correlation between events (i.e. between columns)
        corr_matrix = final_df.corr(method=self.correlation_config["corr_method"]).round(2)

        #self.plot_path = os.path.join(self.res_dir, "plots")
        plots.store_correlations_plots(corr_matrix, self.plot_path, bench_name, scaled=scaled)

        return corr_matrix, final_df
    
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
        if "solo" not in event_data.index:
            raise ValueError("A solo scenario is required for correlation scoring")
        baseline_values = event_data.loc["solo"]
        
        # Calculate relative differences from baseline for each scenario
        relative_differences = pd.DataFrame(index=event_data.index, columns=events)
        
        for scenario_idx in range(len(event_data)):
            for event in events:
                baseline_val = baseline_values[event]
                current_val = event_data.iloc[scenario_idx][event]
                
                den = max(abs(baseline_val), EPS)
                relative_diff = (current_val - baseline_val) / den
                
                relative_differences.loc[event_data.index[scenario_idx], event] = relative_diff
        
        # Use absolute relative differences to measure interference impact
        abs_relative_diffs = relative_differences.abs()
        abs_relative_diffs = abs_relative_diffs.clip(upper=abs_relative_diffs.quantile(0.99), axis=1)

        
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


        self.logging.info(f"=== Event Importance (Interference Impact) ===")
        for event, row in importance.iterrows():
            self.logging.info(f"{event}: score={row['score']:.2f} (impact={row['interference_impact']:.3f}, var={row['interference_variance']:.3f}, sim={row['similarity_count']})")
        self.logging.info("======= END =======")

        return importance
    
    def get_similar_event_pairs(self, corr_matrix, threshold=MIN_THRESHOLD):
        similar_pairs = []
        events = corr_matrix.index.tolist()
        # Iterate over lower triangle (excluding diagonal)
        for i in range(len(events)):
            for j in range(i+1, len(events)):
                corr_val = corr_matrix.iloc[i, j]
                if abs(corr_val) >= threshold:
                    similar_pairs.append((events[i], events[j], corr_val))

        self.logging.info(f"=== Similar event pairs (corr > {threshold}) ===")
        for e1, e2, corr in similar_pairs:
            self.logging.info(f"{e1} & {e2}: {corr}")
        self.logging.info("======= END =======")

        return similar_pairs

    def select_representative_events(self, corr_matrix, similar_pairs, importance_df, scaled=None, grouping='complete', threshold=MIN_THRESHOLD, k_mutual=None):
        """
        Build a graph where each node is an event, and edges exist between events with correlation > threshold.
        Then, for each connected component, select the event with the highest importance (lowest composite score).
        Returns a list of representative events.
        """
        G = None

        if grouping == 'complete':
            clusters = cluster_events_complete_linkage(corr_matrix, threshold)
        elif grouping == 'mutual_knn':
            # Optionally prune edges by mutual kNN, then take connected components
            G = build_mutual_knn_graph(corr_matrix, k=k_mutual, threshold=threshold)
            clusters = [list(c) for c in nx.connected_components(G)]
        else:  # fallback: connected components (current behavior)
            G = nx.Graph()
            G.add_weighted_edges_from(similar_pairs)
            G.add_nodes_from(importance_df.index)
            clusters = [list(c) for c in nx.connected_components(G)]

        if G: 
            self.logging.info(f"[FE] 🛈 Graph has {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")
            self.logging.info(f"[FE] 🧩 Found {nx.number_connected_components(G)} connected components.")

        representatives = []
        isolated_scores = []

        for i, comp_events in enumerate(clusters, 1):
            missing = [e for e in comp_events if e not in importance_df.index]
            if missing:
                self.logging.warning(f"[FE] ⚠️ Missing events in importance_df for cluster {i}: {missing}")
                continue

            comp_df = importance_df.loc[comp_events].sort_values("score", ascending=True)
            comp_size = len(comp_df)

            if comp_size >= MIN_COMPONENT_SIZE:
                n_select = max(1, ceil(comp_size * GROUP_KEEP_RATIO))
                selected = comp_df.head(n_select).index.tolist()
                representatives.extend(selected)
                self.logging.info(f"[FE] ✅ Cluster {i}: selected top-{n_select} reps from {comp_size} events.")
            else:
                isolated_scores.append((comp_df.index[0], comp_df.iloc[0]["score"]))

        if MAX_ISOLATED_SIZE:
            top_isolated = [e for e, _ in sorted(isolated_scores, key=lambda x: x[1])[:MAX_ISOLATED_SIZE]]
            representatives.extend(top_isolated)
            self.logging.info(f"[FE] ➕ Added {len(top_isolated)} best isolated events: {top_isolated}")

        # Final log and visualization
        self.logging.info(f"[FE] 🎯 Total selected representative events: {len(representatives)}")

        plots.visualize_event_graph_to_file(
            similar_pairs,
            importance_df,
            self.bench_name,
            representatives,
            file_path=self.plot_path,
            scaled=scaled
        )

        return representatives

    #####################
    ### Main Workflow ###
    #####################

    def apply_correlation(self, data, bench_name, scaled=None):

        threshold=self.correlation_config["corr_threshold"]
        # Apply correlation
        corr_matrix, df_subdir= self.compute_subdirectory_correlation(data, bench_name, scaled=scaled)
        # Retrieve pairs of events with correlation above X threshold
        similar_pairs = self.get_similar_event_pairs(corr_matrix, threshold=threshold)
        # Retrieve the most important events from the similar events
        imp_evs = self.analyze_important_events(similar_pairs, df_subdir)
        # Define the best events for similar events
        representative_events = self.select_representative_events(corr_matrix, 
                                                                  similar_pairs,
                                                                  imp_evs, 
                                                                  scaled=scaled, 
                                                                  grouping=self.correlation_config["grouping_method"], 
                                                                  threshold=threshold, 
                                                                  k_mutual=self.correlation_config["k_mutual"]
                                                                  )

        return representative_events
    
    def run(self):
        return self.apply_correlation(self.data, self.bench_name, scaled=self.scaled)
