import os
import re
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import networkx as nx

def store_correlations_plots(matrix, plots_path, name, color_map="crest", scaled=None):
    
    # Ensure the directory exists
    clean_name = os.path.basename(name)
    os.makedirs(plots_path, exist_ok=True)

    print(f"Correlation Plots Path: {plots_path}")

    # Create the heatmap plot
    # Dynamically adjust figure size based on the number of events (matrix shape)
    num_events = matrix.shape[0]  # Number of rows/columns in the matrix
    fig_size = max(12, num_events * 0.8)  # Scale with number of events

    # Create the heatmap plot with a dynamically sized figure
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    sns.heatmap(matrix, annot=True, cmap=color_map, vmin=-1, vmax=1, fmt=".2f", ax=ax)
    plt.title(f"Correlation of Events for {clean_name}")

    # Define full path for saving the plot
    plot_filename = os.path.join(plots_path, f"{clean_name}_{color_map}_correlation_{scaled}.png")

    # Save the plot as a PNG file
    plt.savefig(plot_filename, dpi=300, bbox_inches="tight")

    # Optionally, display the plot
    #plt.show()

    print(f"[PLOTS] Correlation plot saved at: {plot_filename}")

def store_pca_plots(pca_transf, plots_path, name):

    os.makedirs(plots_path, exist_ok=True)

    print(f"PCA Plots Path: {plots_path}")

    # Define full path for saving the plot
    plot_filename = os.path.join(plots_path, f"{name}_PCA.png")

    # Create the heatmap plot
    # Dynamically adjust figure size based on the number of events (matrix shape)
    num_events = pca_transf.shape[0]  # Number of rows/columns in the matrix
    fig_size = max(12, num_events * 0.8)  # Scale with number of events
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    # Check number of components returned
    if pca_transf.shape[1] < 2:
        # Only one component returned; plot component 1 vs sample index
        #plt.figure(figsize=(8, 6))
        plt.plot(pca_transf[:, 0], marker='o', linestyle='-')
        plt.xlabel("Sample Index")
        plt.ylabel("Principal Component 1")
        plt.title(f"PCA: Only one component available for {name}")
        #plt.show()
    else:
        # Two or more components available; create scatter plot of PC1 vs PC2
        #plt.figure(figsize=(8, 6))
        plt.scatter(pca_transf[:, 0], pca_transf[:, 1], c='blue', alpha=0.7)
        plt.xlabel("Principal Component 1")
        plt.ylabel("Principal Component 2")
        plt.title(f"PCA of Representative Events for {name}")
        #plt.show()

    plt.savefig(plot_filename, dpi=300, bbox_inches="tight")

    
def visualize_event_graph_to_file(similar_pairs, importance_df, representatives=None, file_path='nx_event_graph.png', scaled=None):
    """
    Visualize the event graph and save it to a file.
    
    Parameters:
    - similar_pairs: List of tuples (event1, event2, correlation)
    - importance_df: DataFrame with events as index and at least a 'score' column
    - representatives: Optional list of representative event names to highlight
    - file_path: Path to save the image file
    """
    G = nx.Graph()
    for e1, e2, corr in similar_pairs:
        G.add_edge(e1, e2, weight=corr)
    for event in importance_df.index:
        if event not in G:
            G.add_node(event)

    pos = nx.spring_layout(G, seed=42)

    plt.figure(figsize=(12, 8))
    
    if representatives:
        rep_nodes = set(representatives)
        node_colors = ['red' if node in rep_nodes else 'skyblue' for node in G.nodes()]
    else:
        node_colors = 'skyblue'
    
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=500, alpha=0.8)
    nx.draw_networkx_edges(G, pos, width=1.0, alpha=0.5)
    nx.draw_networkx_labels(G, pos, font_size=10)

    plt.title("Event Correlation Graph with Representatives Highlighted")
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(file_path+f"/nx_event_graph{scaled}.png")
    plt.close()

# ───────────────────────── Variance Filtering Plots ─────────────────────────
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def plot_cov_histogram(variance_analysis: dict, out_dir: str, bench: str):
    """
    variance_analysis[event] = {'coefficient_of_variation': float, ...}
    """
    os.makedirs(out_dir, exist_ok=True)
    cov_vals = [d['coefficient_of_variation'] for d in variance_analysis.values() if 'coefficient_of_variation' in d]
    if not cov_vals:
        return
    plt.figure(figsize=(7,4))
    plt.hist(cov_vals, bins=40, edgecolor='k')
    plt.xlabel('Coefficient of Variation (across scenarios)')
    plt.ylabel('Event count')
    plt.title(f'CoV distribution — {bench}')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'{bench}_cov_hist.png'), dpi=160)
    plt.close()

def plot_event_retention(before_count: int, after_events: list, out_dir: str, bench: str, stage_name='High-Variance Filter'):
    os.makedirs(out_dir, exist_ok=True)
    after_count = len(after_events)
    plt.figure(figsize=(5,4))
    plt.bar(['Before', 'After'], [before_count, after_count])
    plt.ylabel('Unique events')
    plt.title(f'Event retention — {bench}\nStage: {stage_name}')
    for i,v in enumerate([before_count, after_count]):
        plt.text(i, v + max(1, 0.02*before_count), str(v), ha='center')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'{bench}_retention_{stage_name.replace(" ","_")}.png'), dpi=160)
    plt.close()

def plot_event_presence_heatmap(raw_data_dict: dict, out_dir: str, bench: str, tag='pre'):
    """
    raw_data_dict[scenario] = DataFrame(index=time, columns=events)
    Shows which events exist per scenario (binary presence).
    """
    os.makedirs(out_dir, exist_ok=True)
    scenarios = list(raw_data_dict.keys())
    all_events = sorted({ev for df in raw_data_dict.values() for ev in df.columns})
    presence = np.zeros((len(scenarios), len(all_events)), dtype=int)
    for i, scen in enumerate(scenarios):
        cols = set(raw_data_dict[scen].columns)
        presence[i] = [1 if ev in cols else 0 for ev in all_events]
    plt.figure(figsize=(min(18, 0.2*len(all_events)+3), 0.35*len(scenarios)+2))
    plt.imshow(presence, aspect='auto', interpolation='nearest')
    plt.colorbar(label='Present (1) / Absent (0)')
    plt.yticks(range(len(scenarios)), scenarios)
    step = max(1, len(all_events)//40)
    plt.xticks(range(0, len(all_events), step), [all_events[j] for j in range(0, len(all_events), step)], rotation=90)
    plt.title(f'Event presence per scenario ({tag}) — {bench}')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'{bench}_presence_heatmap_{tag}.png'), dpi=160)
    plt.close()


# ───────────────────────── PCA Plots ─────────────────────────
import numpy as np
import matplotlib.pyplot as plt

def plot_pca_scree(explained_var_ratio, out_dir: str, bench: str, tag='features'):
    os.makedirs(out_dir, exist_ok=True)
    if explained_var_ratio is None: return
    evr = np.asarray(explained_var_ratio, float)
    plt.figure(figsize=(6,4))
    plt.bar(range(1, len(evr)+1), evr)
    plt.plot(range(1, len(evr)+1), np.cumsum(evr), marker='o')
    plt.xlabel('Principal component')
    plt.ylabel('Explained variance ratio')
    plt.title(f'PCA Scree — {bench} ({tag})')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'{bench}_pca_scree_{tag}.png'), dpi=160)
    plt.close()

def plot_pca_loadings_heatmap(loadings_df: pd.DataFrame, out_dir: str, bench: str, tag='features', top_k_events=20, top_k_pcs=5):
    """
    loadings_df: rows=events, cols=PCs (e.g., 'PC1','PC2',...)
    """
    os.makedirs(out_dir, exist_ok=True)
    if loadings_df is None or loadings_df.empty: return
    # pick top |loading| events across first PCs
    pcs = loadings_df.columns[:top_k_pcs]
    abs_sum = loadings_df[pcs].abs().sum(axis=1)
    top_events = abs_sum.sort_values(ascending=False).head(top_k_events).index
    sub = loadings_df.loc[top_events, pcs]
    plt.figure(figsize=(min(18, 2+0.35*len(top_events)), 0.5*len(top_events)+2))
    plt.imshow(sub.values, aspect='auto', interpolation='nearest')
    plt.colorbar(label='Loading')
    plt.yticks(range(len(top_events)), top_events)
    plt.xticks(range(len(pcs)), pcs, rotation=0)
    plt.title(f'PCA loadings — {bench} ({tag})')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'{bench}_pca_loadings_{tag}.png'), dpi=180)
    plt.close()

def plot_pca_biplot(scores_2d: pd.DataFrame, loadings_2d: pd.DataFrame, out_dir: str, bench: str, tag='features', scale_vec=1.0):
    """
    scores_2d: rows=samples (e.g., scenarios or files), cols=['PC1','PC2'] (+ optional 'label')
    loadings_2d: rows=events, cols=['PC1','PC2']
    """
    os.makedirs(out_dir, exist_ok=True)
    if scores_2d is None or loadings_2d is None:
        return
    plt.figure(figsize=(7,6))
    # scatter samples
    if 'label' in scores_2d.columns:
        labels = scores_2d['label'].unique()
        for lab in labels:
            df = scores_2d[scores_2d['label'] == lab]
            plt.scatter(df['PC1'], df['PC2'], label=str(lab), s=25, alpha=0.8)
        plt.legend()
    else:
        plt.scatter(scores_2d['PC1'], scores_2d['PC2'], s=25, alpha=0.8)
    # draw vectors for loadings
    for ev, row in loadings_2d.iterrows():
        plt.arrow(0, 0, row['PC1']*scale_vec, row['PC2']*scale_vec, head_width=0.02, alpha=0.6)
    # annotate a few strongest
    top = loadings_2d.assign(norm=np.sqrt(loadings_2d['PC1']**2 + loadings_2d['PC2']**2)).sort_values('norm', ascending=False).head(15)
    for ev, row in top.iterrows():
        plt.text(row['PC1']*scale_vec*1.08, row['PC2']*scale_vec*1.08, ev, fontsize=8)
    plt.axhline(0, color='k', lw=0.5); plt.axvline(0, color='k', lw=0.5)
    plt.xlabel('PC1'); plt.ylabel('PC2')
    plt.title(f'PCA biplot — {bench} ({tag})')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'{bench}_pca_biplot_{tag}.png'), dpi=180)
    plt.close()


# ───────────────────────── MI & SFS Plots ─────────────────────────
import matplotlib.pyplot as plt

def plot_mi_scores(mi_scores: dict, out_dir: str, bench: str, top_n=30):
    """
    mi_scores = {ev_name: score}
    """
    os.makedirs(out_dir, exist_ok=True)
    if not mi_scores: return
    items = sorted(mi_scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
    labels, scores = zip(*items)
    plt.figure(figsize=(min(18, 2+0.28*len(labels)), 5))
    plt.bar(range(len(labels)), scores)
    plt.xticks(range(len(labels)), labels, rotation=90)
    plt.ylabel('MI score')
    plt.title(f'Mutual Information scores (top-{top_n}) — {bench}')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'{bench}_mi_scores_top{top_n}.png'), dpi=180)
    plt.close()

def plot_sfs_path(sfs_history: list, out_dir: str, bench: str, metric_name='CV score'):
    """
    sfs_history: list of dicts with keys: {'k':int, 'score':float, 'added': 'event_name'}
    """
    os.makedirs(out_dir, exist_ok=True)
    if not sfs_history: return
    ks = [d['k'] for d in sfs_history]
    scores = [d['score'] for d in sfs_history]
    labels = [d.get('added','') for d in sfs_history]
    plt.figure(figsize=(7,4))
    plt.plot(ks, scores, marker='o')
    for x,y,l in zip(ks, scores, labels):
        plt.text(x, y, l, fontsize=7, rotation=45, ha='left', va='bottom')
    plt.xlabel('# selected features (SFS forward)')
    plt.ylabel(metric_name)
    plt.title(f'SFS forward path — {bench}')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'{bench}_sfs_path.png'), dpi=160)
    plt.close()

def plot_selection_overlap_venn(high_var_set, reps_set, mi_set, sfs_set, out_dir: str, bench: str):
    """
    Requires matplotlib-venn. If unavailable, skip.
    """
    try:
        from matplotlib_venn import venn3, venn3_circles
    except Exception:
        return
    os.makedirs(out_dir, exist_ok=True)
    # Use a 3-set venn; merge MI and SFS as one if you prefer 3 circles. Or do two separate 3-venns.
    A = set(high_var_set); B = set(reps_set); C = set(mi_set | sfs_set)
    plt.figure(figsize=(6,6))
    v = venn3([A,B,C], set_labels=('High-Var', 'Corr-Reps', 'MI∪SFS'))
    venn3_circles([A,B,C], linestyle='dashed')
    plt.title(f'Selection overlap — {bench}')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'{bench}_selection_overlap_venn.png'), dpi=160)
    plt.close()
