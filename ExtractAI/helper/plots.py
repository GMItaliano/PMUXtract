import os, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use a non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import networkx as nx

# --------------------------- small helpers ---------------------------

def _tag_from_scaled(scaled):
    if scaled is True:  return "scaled"
    if scaled is False: return "raw"
    if isinstance(scaled, str) and scaled.strip(): return scaled
    return ""

def _pretty(name: str):
    # shorter, title-like labels for PMU names
    name = str(name)
    name = name.replace("_occ", " occ").replace("_refill", " refill")
    name = name.replace("l1d_", "L1D ").replace("l1i_", "L1I ").replace("l2d_", "L2D ")
    name = name.replace("tlb", "TLB").replace("inst_", "Inst ").replace("cpu_", "CPU ")
    name = name.replace("bus_", "Bus ").replace("non_cache_ext_mem_req", "Non-cache ext mem req")
    name = name.replace("read_alloc_mode", "Read alloc mode").replace("dwr_pipe_stall", "DWR pipe stall")
    name = re.sub(r"\s+", " ", name).strip()
    return name

def _short_ticks(labels, max_chars=16):
    return [lbl if len(lbl) <= max_chars else (lbl[:max_chars-1] + "…") for lbl in labels]

# ----------------------- Correlation heatmap ------------------------

def store_correlations_plots(matrix, plots_path, name, color_map="crest", scaled=None):
    os.makedirs(plots_path, exist_ok=True)
    clean_name = os.path.basename(name)
    tag = _tag_from_scaled(scaled)

    # Reorder by clustering to expose structure
    try:
        cg = sns.clustermap(matrix, cmap=color_map, vmin=-1, vmax=1, figsize=(10, 10),
                            row_cluster=True, col_cluster=True, annot=False, cbar_kws={'label':'Correlation (ρ)'})
        reordered = matrix.loc[cg.dendrogram_row.reordered_ind, cg.dendrogram_col.reordered_ind]
        plt.close(cg.fig)
    except Exception:
        reordered = matrix.copy()

    # Mask upper triangle to avoid repetition
    mask = np.triu(np.ones_like(reordered, dtype=bool))
    fig, ax = plt.subplots(figsize=(10, 10), dpi=300)
    sns.heatmap(reordered, mask=mask, cmap=color_map, vmin=-1, vmax=1, square=False,
                cbar_kws={'label': 'Correlation (ρ)'}, linewidths=0.2, linecolor='white', ax=ax)

    # Annotate top-|ρ| pairs in title
    tril_vals = reordered.where(~mask)
    top_pairs = (tril_vals.stack().abs().sort_values(ascending=False).head(3))
    
    title_str = f"Event Correlation Heatmap — {clean_name} {('['+tag+']') if tag else ''}"
    if not top_pairs.empty:
        tops = "; ".join([f"{_pretty(a)}–{_pretty(b)}: {reordered.loc[a,b]:.2f}" for (a,b) in top_pairs.index])
        ax.set_title(f"{title_str}\nTop pairs: {tops}", fontsize=14)
    else:
        ax.set_title(title_str, fontsize=14)

    ax.set_xlabel("Event Name", fontsize=12)
    ax.set_ylabel("Event Name", fontsize=12)
    ax.set_xticklabels([_pretty(c) for c in reordered.columns], rotation=90, ha='right', fontsize=9)
    ax.set_yticklabels([_pretty(r) for r in reordered.index], rotation=0, va='center', fontsize=9)
    
    plt.tight_layout()
    outfile = os.path.join(plots_path, f"{clean_name}_{color_map}_corr{('_'+tag) if tag else ''}.png")
    plt.savefig(outfile, dpi=300)
    plt.close()
    print(f"[PLOTS] Correlation plot saved: {outfile}")

# --------------------------- PCA plots -----------------------------

def store_pca_plots(pca_transf, plots_path, name):
    # kept for backward compatibility (scatter of PC1/PC2 or line for PC1)
    os.makedirs(plots_path, exist_ok=True)
    clean_name = os.path.basename(name)
    fn = os.path.join(plots_path, f"{clean_name}_PCA.png")
    if pca_transf is None or len(pca_transf)==0:
        return
    if pca_transf.shape[1] < 2:
        plt.figure(figsize=(7,4))
        plt.plot(pca_transf[:,0], marker='o', lw=1)
        plt.xlabel("Sample index"); plt.ylabel("PC1 score")
        plt.title(f"PCA scores — {clean_name} (PC1)")
    else:
        plt.figure(figsize=(6,5))
        plt.scatter(pca_transf[:,0], pca_transf[:,1], s=25, alpha=0.8)
        plt.xlabel("PC1"); plt.ylabel("PC2"); plt.title(f"PCA scores — {clean_name}")
    plt.tight_layout(); plt.savefig(fn, dpi=180); plt.close()

def plot_pca_scree(explained_var_ratio, out_dir: str, bench: str, tag='timeseries', cumulative_threshold=0.9):
    os.makedirs(out_dir, exist_ok=True)
    if explained_var_ratio is None: return
    evr = np.asarray(explained_var_ratio, float)
    ks = np.arange(1, len(evr)+1)
    cum = np.cumsum(evr)
    
    # Find the elbow point (first PC where cumulative variance exceeds threshold)
    best_k_idx = np.argmax(cum >= cumulative_threshold)
    best_k = ks[best_k_idx] if best_k_idx >= 0 else 0
    
    plt.figure(figsize=(9, 6), dpi=300)
    
    # Bar plot for individual variance
    bars = plt.bar(ks, evr * 100, label="Individual Explained Variance", color='steelblue', alpha=0.8)
    
    # Line plot for cumulative variance
    plt.plot(ks, cum * 100, marker='o', color='crimson', linestyle='-', linewidth=2, label="Cumulative Explained Variance")
    
    # Add a 90% threshold line
    plt.axhline(y=cumulative_threshold * 100, color='gray', linestyle='--', linewidth=1.5, label=f'{cumulative_threshold*100:.0f}% Threshold')
    
    # Highlight the elbow point
    if best_k > 0:
        plt.scatter(best_k, cum[best_k-1] * 100, color='black', s=100, zorder=5, label=f'Elbow Point (k={best_k})')
    
    plt.xlabel("Principal Component", fontsize=12)
    plt.ylabel("Variance Explained (%)", fontsize=12)
    plt.title(f"PCA Scree Plot — {bench} ({tag})", fontsize=14)
    
    plt.xticks(ks)
    plt.yticks(np.arange(0, 101, 10))
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    plt.legend()
    
    plt.tight_layout()
    fn = os.path.join(out_dir, f"{bench}_pca_scree_{tag}.png")
    plt.savefig(fn, dpi=300)
    plt.close()

def plot_pca_loadings_heatmap(loadings_df: pd.DataFrame, out_dir: str, bench: str,
                              tag='timeseries', top_k_events=20, top_k_pcs=5):
    os.makedirs(out_dir, exist_ok=True)
    if loadings_df is None or loadings_df.empty: return
    pcs = loadings_df.columns[:top_k_pcs]
    abs_sum = loadings_df[pcs].abs().sum(axis=1)
    top_events = abs_sum.sort_values(ascending=False).head(top_k_events).index
    sub = loadings_df.loc[top_events, pcs]
    plt.figure(figsize=(min(16, 2+0.4*len(top_events)), 0.5*len(top_events)+2))
    sns.heatmap(sub, cmap="coolwarm", center=0, cbar_kws={'label':'Loading'})
    plt.yticks(rotation=0, labels=_short_ticks([_pretty(e) for e in top_events]))
    plt.title(f"PCA loadings — {bench} ({tag})")
    fn = os.path.join(out_dir, f"{bench}_pca_loadings_{tag}.png")
    plt.tight_layout(); plt.savefig(fn, dpi=200); plt.close()

def plot_pca_biplot(scores_2d: pd.DataFrame, loadings_2d: pd.DataFrame, out_dir: str,
                    bench: str, tag='timeseries', scale_vec=1.0):
    os.makedirs(out_dir, exist_ok=True)
    if scores_2d is None or loadings_2d is None or scores_2d.empty or loadings_2d.empty: return
    plt.figure(figsize=(7,6))
    if 'label' in scores_2d.columns:
        for lab, df in scores_2d.groupby('label'):
            plt.scatter(df['PC1'], df['PC2'], s=25, alpha=0.8, label=str(lab))
        plt.legend()
    else:
        plt.scatter(scores_2d['PC1'], scores_2d['PC2'], s=25, alpha=0.8)
    # vectors
    norms = np.sqrt(loadings_2d['PC1']**2 + loadings_2d['PC2']**2)
    top = loadings_2d.assign(norm=norms).sort_values('norm', ascending=False).head(15)
    for ev, row in top.iterrows():
        plt.arrow(0,0,row['PC1']*scale_vec,row['PC2']*scale_vec, head_width=0.02, alpha=0.7)
        plt.text(row['PC1']*scale_vec*1.06, row['PC2']*scale_vec*1.06, _pretty(ev), fontsize=8)
    plt.axhline(0, color='k', lw=0.5); plt.axvline(0, color='k', lw=0.5)
    plt.xlabel("PC1"); plt.ylabel("PC2"); plt.title(f"PCA biplot — {bench} ({tag})")
    fn = os.path.join(out_dir, f"{bench}_pca_biplot_{tag}.png")
    plt.tight_layout(); plt.savefig(fn, dpi=200); plt.close()

# --------------------------- Network graph --------------------------

def visualize_event_graph_to_file(similar_pairs, importance_df, bench: str, representatives=None, file_path='.', scaled=None):
    os.makedirs(file_path, exist_ok=True)
    tag = _tag_from_scaled(scaled)
    
    G = nx.Graph()
    for e1, e2, corr in similar_pairs:
        G.add_edge(e1, e2, weight=float(corr))
    
    all_nodes = set(importance_df.index)
    for event in all_nodes:
        if event not in G:
            G.add_node(event)
    
    if G.number_of_nodes() == 0:
        return
        
    # Node size ~ importance; edge width ~ |ρ|
    score = importance_df['score'] if 'score' in importance_df.columns else pd.Series(1.0, index=importance_df.index)
    min_score = score.min()
    max_score = score.max()
    node_sizes = [500 + 1000 * ((s - min_score) / (max_score - min_score + 1e-6)) for s in score.loc[list(G.nodes)]]
    edge_w = [1 + 3 * abs(G[u][v]['weight']) for u, v in G.edges()]
    
    pos = nx.spring_layout(G, seed=42, k=0.8 / np.sqrt(max(G.number_of_nodes(), 1)))
    plt.figure(figsize=(12, 8), dpi=300)
    
    # Node colors
    if representatives:
        rep_nodes = set(representatives)
        node_colors = ['crimson' if n in rep_nodes else 'steelblue' for n in G.nodes()]
    else:
        node_colors = 'steelblue'
    
    # Draw graph elements
    nx.draw_networkx_edges(G, pos, width=edge_w, alpha=0.5)
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, alpha=0.9)
    nx.draw_networkx_labels(G, pos, font_size=10, labels={n: _pretty(n) for n in G.nodes()})
    
    # Add a legend
    legend_handles = []
    if representatives:
        legend_handles.append(plt.Line2D([0], [0], marker='o', color='w', label='Representative', markerfacecolor='crimson', markersize=10))
        legend_handles.append(plt.Line2D([0], [0], marker='o', color='w', label='Other Event', markerfacecolor='steelblue', markersize=10))
    
    legend_handles.append(plt.Line2D([0], [0], linestyle='none', marker='o', color='w', markerfacecolor='w', markersize=0, label=''))
    legend_handles.append(plt.Line2D([0], [0], color='gray', lw=3, label='Edge Thickness ∝ Correlation'))
    legend_handles.append(plt.Line2D([0], [0], color='gray', lw=0, marker='o', markersize=10, label='Node Size ∝ Importance'))
    
    plt.legend(handles=legend_handles, loc='upper left', frameon=True)
    
    plt.title("Event Correlation Graph", fontsize=14)
    plt.axis('off')
    plt.tight_layout()
    
    outfile = os.path.join(file_path, f"{bench}_nx_event_graph{('_'+tag) if tag else ''}.png")
    plt.savefig(outfile, dpi=300)
    plt.close()
    print(f"[PLOTS] Graph saved: {outfile}")

# ------------------------- Variance filtering -----------------------

def plot_cov_histogram(variance_analysis: dict, out_dir: str, bench: str, threshold: float = 0.05):
    os.makedirs(out_dir, exist_ok=True)
    cov_vals = [d['coefficient_of_variation'] for d in variance_analysis.values()
                if 'coefficient_of_variation' in d]
    if not cov_vals: return
    
    cov_vals = np.asarray(cov_vals, float)
    
    plt.figure(figsize=(9, 6), dpi=300)
    
    # Histogram with KDE overlay
    sns.histplot(cov_vals, bins=50, kde=True, color='steelblue', stat="count", edgecolor='k', linewidth=0.5)
    
    # Add vertical threshold line
    plt.axvline(threshold, color='r', ls='--', lw=2, label=f"Threshold = {threshold:.2f}")
    
    # Annotate percentage of events above threshold
    above_threshold_count = np.sum(cov_vals >= threshold)
    total_count = len(cov_vals)
    if total_count > 0:
        pct = 100 * above_threshold_count / total_count
        plt.text(threshold + 0.01, plt.ylim()[1] * 0.9, f"{pct:.1f}% events ≥ threshold", color='r', ha='left', fontsize=11)
        
    plt.xlabel('Coefficient of Variation (CoV)', fontsize=12)
    plt.ylabel('Event Count', fontsize=12)
    plt.title(f'Distribution of Coefficient of Variation — {bench}', fontsize=14)
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    
    plt.tight_layout()
    fn = os.path.join(out_dir, f'{bench}_cov_hist.png')
    plt.savefig(fn, dpi=300)
    plt.close()

def plot_event_retention(before_count: int, after_events: list, out_dir: str, bench: str, stage_name='High-Variance Filter'):
    os.makedirs(out_dir, exist_ok=True)
    after_count = len(after_events)
    keep_pct = 100.0 * after_count / max(before_count, 1)
    
    plt.figure(figsize=(7, 5), dpi=300)
    
    bars = plt.bar(['Before', 'After'], [before_count, after_count], color=['#1f77b4', '#ff7f0e'])
    
    # Add labels with counts and percentages
    for rect, val in zip(bars, [before_count, after_count]):
        pct = 100 * val / max(before_count, 1)
        plt.text(rect.get_x() + rect.get_width() / 2, val + 0.02 * before_count,
                 f"{val} ({pct:.1f}%)", ha='center', fontsize=12)
                 
    plt.ylabel('Number of Events', fontsize=12)
    plt.title(f'Event Retention — {bench}', fontsize=14)
    
    # Subtitle explaining the filter
    subtitle = f"Stage: {stage_name} | Removed low-variance events that add little information."
    plt.suptitle(subtitle, y=0.92, fontsize=10, color='gray')
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fn = os.path.join(out_dir, f'{bench}_retention_{stage_name.replace(" ","_")}.png')
    plt.savefig(fn, dpi=300)
    plt.close()

def plot_event_presence_heatmap(raw_data_dict: dict, out_dir: str, bench: str, tag='post'):
    os.makedirs(out_dir, exist_ok=True)
    scenarios = list(raw_data_dict.keys())
    all_events = sorted({ev for df in raw_data_dict.values() for ev in df.columns})
    if not all_events: return
    presence = np.zeros((len(scenarios), len(all_events)), dtype=int)
    for i, scen in enumerate(scenarios):
        cols = set(raw_data_dict[scen].columns)
        presence[i] = [1 if ev in cols else 0 for ev in all_events]
    # drop all-ones / all-zeros columns (no variation)
    varying = presence.sum(axis=0)
    keep_cols = (varying > 0) & (varying < len(scenarios))
    if not keep_cols.any():
        # nothing varies; skip plot
        return
    presence = presence[:, keep_cols]
    events_kept = [all_events[j] for j, k in enumerate(keep_cols) if k]
    plt.figure(figsize=(min(18, 0.25*presence.shape[1]+3), 0.35*len(scenarios)+2))
    sns.heatmap(presence, annot=False, cbar_kws={'label':'Present (1) / Absent (0)'})
    plt.yticks(np.arange(0.5, len(scenarios)+0.5), scenarios, rotation=0)
    step = max(1, presence.shape[1]//40)
    xticks = np.arange(0.5, presence.shape[1]+0.5, step)
    plt.xticks(xticks, _short_ticks([_pretty(events_kept[j]) for j in range(0, len(events_kept), step)]), rotation=90)
    plt.title(f'Event presence per scenario ({tag}) — {bench} (only varying events)')
    fn = os.path.join(out_dir, f'{bench}_presence_heatmap_{tag}.png')
    plt.tight_layout(); plt.savefig(fn, dpi=180); plt.close()

# --------------------------- MI & SFS plots -------------------------

def plot_mi_scores(mi_scores: dict, out_dir: str, bench: str, top_n=30, top_k_highlight=3):
    os.makedirs(out_dir, exist_ok=True)
    if not mi_scores: return
    
    # Sort and select top N items
    items = sorted(mi_scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
    labels, scores = zip(*items)
    
    plt.figure(figsize=(12, 7), dpi=300)
    
    # Color the top-k features
    colors = ['steelblue'] * len(labels)
    for i in range(min(top_k_highlight, len(labels))):
        colors[i] = 'crimson'
        
    bars = plt.bar(range(len(labels)), scores, color=colors)
    
    plt.xticks(range(len(labels)), [_pretty(l) for l in labels], rotation=90, ha='center', fontsize=10)
    plt.ylabel('Mutual Information Score', fontsize=12)
    plt.title(f'Mutual Information Scores (Top-{top_n}) — {bench}', fontsize=14)
    
    # Add values on top of bars
    for i, s in enumerate(scores):
        plt.text(i, s + 0.01, f"{s:.2f}", ha='center', fontsize=9, rotation=0)
        
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    
    # Create legend patches
    highlight_patch = plt.Rectangle((0, 0), 1, 1, fc='crimson', label=f'Top {top_k_highlight} Features')
    other_patch = plt.Rectangle((0, 0), 1, 1, fc='steelblue', label='Other Features')
    plt.legend(handles=[highlight_patch, other_patch], loc='upper right')
    
    plt.tight_layout()
    fn = os.path.join(out_dir, f'{bench}_mi_scores_top{top_n}.png')
    plt.savefig(fn, dpi=300)
    plt.close()

# A helper function to create pretty labels from raw feature names
def _pretty(name: str):
    name = str(name).replace("l1d_", "L1D ").replace("cpu_", "CPU ").replace("cycles", "cycles")
    return name.replace("inst_", "Inst ").replace("_occ", " occ")

def plot_sfs_path(sfs_history: list, out_dir: str, bench: str, metric_name='R²', top_n_highlight=3):
    os.makedirs(out_dir, exist_ok=True)
    if not sfs_history:
        print("SFS history is empty. Cannot generate plot.")
        return

    scores = [d['score'] for d in sfs_history]
    labels = [d.get('added', '') for d in sfs_history]
    ks = [d['k'] for d in sfs_history]
    
    # Calculate the change in score for each step
    score_changes = [scores[0]] + [scores[i] - scores[i-1] for i in range(1, len(scores))]
    
    # Find the indices of the top N features based on the magnitude of score change
    #top_n_indices = np.argsort(np.abs(score_changes))[::-1][:top_n_highlight]
    
    plt.figure(figsize=(12, 8), dpi=300)
    
    # Create the bar graph for score changes
    colors = ['#1f77b4'] * len(labels)
    # for i in top_n_indices:
    #     colors[i] = '#d62728'  # Use a different color for top features
        
    plt.bar(range(len(labels)), score_changes, color=colors, alpha=0.7, label='Change in Score')
    
    # Create a line plot for the cumulative score
    plt.plot(range(len(labels)), scores, marker='o', linestyle='-', color='black', label=f'Cumulative Score ({metric_name})', zorder=5)
    
    # Add annotations and labels
    for i, (change, score, label) in enumerate(zip(score_changes, scores, labels)):
        plt.text(i, change + 0.005 if change >= 0 else change - 0.005, f"{change:+.3f}", ha='center', va='bottom' if change >= 0 else 'top', fontsize=8)
        plt.text(i, score, f"{_pretty(label)}", ha='center', va='bottom', rotation=45, fontsize=8)
    
    plt.xlabel("Step in SFS (Feature Added)", fontsize=12)
    plt.ylabel("Change in Cross-Validation Score", fontsize=12)
    plt.title(f"SFS Path: Impact of Each Feature Added — {bench}", fontsize=14)
    plt.xticks(range(len(labels)), [f'Step {i+1}' for i in range(len(labels))])
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    
    # Create a custom legend
    #highlight_patch = mpatches.Patch(color='#d62728', label=f'Top {top_n_highlight} Features')
    base_patch = mpatches.Patch(color='#1f77b4', label='Other Features')
    
    #plt.legend(handles=[highlight_patch, base_patch, plt.Line2D([], [], color='black', marker='o', linestyle='-', label=f'Cumulative Score ({metric_name})')])

    plt.tight_layout()
    fn = os.path.join(out_dir, f'{bench}_sfs_path.png')
    plt.savefig(fn, dpi=300)
    plt.close()
    print(f"[PLOTS] SFS path plot saved: {fn}")

# --------------------------- Overlap Venn ---------------------------

def plot_selection_overlap_venn(high_var_set, reps_set, mi_set, sfs_set, out_dir: str, bench: str):
    try:
        from matplotlib_venn import venn3, venn3_circles
    except Exception:
        return
    os.makedirs(out_dir, exist_ok=True)
    A = set(high_var_set); B = set(reps_set); C = set(mi_set) | set(sfs_set)
    plt.figure(figsize=(6.5,6.0))
    venn3([A,B,C], set_labels=('High-Var', 'Corr-Reps', 'MI∪SFS'))
    venn3_circles([A,B,C], linestyle='dashed')
    plt.title(f'Selection overlap — {bench}')
    fn = os.path.join(out_dir, f'{bench}_selection_overlap_venn.png')
    plt.tight_layout(); plt.savefig(fn, dpi=180); plt.close()