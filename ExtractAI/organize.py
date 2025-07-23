import os
import matplotlib.pyplot as plt
import pandas as pd
import re
from datetime import datetime
import seaborn as sns
import networkx as nx
import logging

### Name parsing

# Organized pattern dictionary
FILENAME_PATTERN = re.compile(
    r'^(?:(?P<vm1>[^_]+_ps_\d+_s_\d+)'  # optional VM spec
    r'_ev_(?P<event_code>0x[0-9A-Fa-f]+-0x[0-9A-Fa-f]+)'
    r'(?:_(?P<interf>interf_[^_]+_[^_]+_[^_]+))?'
    r'_(?P<workload>[^_]+(?:_[^_]+)*)'  # workload
    r'_)?(?P<interf_type>[a-z]+(?:_[A-Za-z0-9-]+)*)_'  # e.g. 'cache_w-C3-W256K'
    r'(?P<cpu_count>\d+)cpu_'
    r'(?P<monitor_type>pm|bm)_(?:counts|median)\.csv$'
)


def parse_filename(fname: str) -> dict:
    """
    Parse a PM/BM CSV filename into its components.
    Returns all metadata parts.
    """
    fname = os.path.basename(fname)
    m = FILENAME_PATTERN.match(fname)
    if not m:
        raise ValueError(f"Filename does not match expected pattern: {fname}")
    gd = m.groupdict()

    result = {
        'guest1': None,
        'period': None,
        'samples': None,
        'event_code': gd.get('event_code'),
        'guest2': None,
        'interf_type': gd.get('interf_type'),
        'workload': gd.get('workload'),
        'monitor_type': gd.get('monitor_type'),
        'cpu_count': int(gd.get('cpu_count')),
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

### Organize Files 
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


def store_correlations_plots(matrix, plots_path, name, color_map="crest"):
    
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
    plot_filename = os.path.join(plots_path, f"{clean_name}_{color_map}_correlation.png")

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

    
def visualize_event_graph_to_file(similar_pairs, importance_df, representatives=None, file_path='nx_event_graph.png'):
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
    plt.savefig(file_path+"/nx_event_graph.png")
    plt.close()


def save_pca_table_as_image(pca_top_events, output_path=None):
    """
    Create and save a table image showing ev_name and avg_contribution.

    Parameters:
    - pca_top_events (list of dict): List with keys 'ev_name' and 'avg_contribution'.
    - output_path (str): Path to save the image.
    """
    # Create DataFrame
    file_name = "pca_top_events_table.png" 
    if output_path is None:
        output_path = file_name
    else:
        output_path = os.path.join(output_path, file_name)
    df = pd.DataFrame(pca_top_events)
    table_data = df[["ev_name", "avg_contribution"]].sort_values("avg_contribution", ascending=False)

    # Create a matplotlib figure
    fig, ax = plt.subplots(figsize=(10, 0.5 * len(table_data)))
    ax.axis('off')

    # Add table to figure
    table = ax.table(
        cellText=table_data.values,
        colLabels=table_data.columns,
        loc='center',
        cellLoc='center'
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)

    # Save as image
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()

    print(f"[INFO] Table image saved to: {output_path}")
