import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from matplotlib.colors import ListedColormap


def plot_dendrogram(linkage_matrix, data_array, figsize=(12, 8),
                    labels=None, cluster_labels=None,
                    title="Hierarchical Clustering Dendrogram",
                    color_threshold=None, orientation='top', leaf_font_size=10,
                    scatter_plot=True, n_clusters=None):
    """
    Draws a dendrogram for the given linkage matrix and optionally adds a scatter plot
    of the two-dimensional data points.

    Parameters:
    -----------
    linkage_matrix : ndarray
        The linkage matrix from the hierarchical_cluster function
    data_array : array-like
        A two-dimensional array of data points (tuples or arrays)
    figsize : tuple, default=(12, 8)
        The size of the figure
    labels : list, optional
        The labels for each observation in the dendrogram
    cluster_labels : array-like, optional
        The cluster labels for each observation
    title : str, default="Hierarchical Clustering Dendrogram"
        The title of the plot
    color_threshold : float, optional
        The threshold at which different cluster colors are used
    orientation : str, default='top'
        The orientation of the dendrogram ('top', 'bottom', 'left', 'right')
    leaf_font_size : int, default=10
        The font size of the leaf labels
    scatter_plot : bool, default=True
        Whether to display a scatter plot of the data points
    n_clusters : int, optional
        Number of clusters to form and color (if cluster_labels is None)

    Returns:
    --------
    matplotlib.figure.Figure
        The Matplotlib figure
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.cluster.hierarchy import dendrogram, fcluster
    from matplotlib.colors import ListedColormap

    # Verify the data_array is properly formatted
    if not hasattr(data_array, '__len__'):
        raise ValueError("data_array must be an array-like object")

    data_array = np.array(data_array)

    if len(data_array.shape) != 2 or data_array.shape[1] != 2:
        raise ValueError("data_array must be a 2D array with shape (n_samples, 2)")

    # Create figure with subplots
    if scatter_plot:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    else:
        fig, ax1 = plt.subplots(figsize=figsize)

    # Draw dendrogram
    dendrogram_data = dendrogram(
        linkage_matrix,
        labels=labels,
        ax=ax1,
        orientation=orientation,
        color_threshold=color_threshold,
        leaf_font_size=leaf_font_size
    )

    ax1.set_title(title)
    ax1.set_xlabel("Observations")
    ax1.set_ylabel("Distance")

    # Add scatter plot with data points
    if scatter_plot:
        # If no cluster labels provided but n_clusters is, form clusters
        if cluster_labels is None and n_clusters is not None:
            # Form clusters based on the linkage matrix
            cluster_labels = fcluster(linkage_matrix, n_clusters, criterion='maxclust')

        # If cluster_labels are provided (either original or just formed), use them
        if cluster_labels is not None:
            n_clusters_actual = len(np.unique(cluster_labels))
            colors = plt.cm.tab10(np.linspace(0, 1, n_clusters_actual)) if n_clusters_actual <= 10 else plt.cm.viridis(
                np.linspace(0, 1, n_clusters_actual))
            cmap = ListedColormap(colors)
            scatter = ax2.scatter(data_array[:, 0], data_array[:, 1],
                                  c=cluster_labels, cmap=cmap, alpha=0.7)
            plt.colorbar(scatter, ax=ax2, label='Cluster')
        else:
            # If no cluster information is available, form clusters using the color threshold
            # or a default threshold to get a reasonable number of clusters
            if color_threshold is None:
                # If no color_threshold is provided, cut the dendrogram to get about 5 clusters
                max_dist = np.max(linkage_matrix[:, 2])
                color_threshold = 0.7 * max_dist

            # Form clusters based on the distance threshold
            cluster_labels = fcluster(linkage_matrix, color_threshold, criterion='distance')
            n_clusters_actual = len(np.unique(cluster_labels))

            # Generate colors for the clusters
            colors = plt.cm.tab10(np.linspace(0, 1, n_clusters_actual)) if n_clusters_actual <= 10 else plt.cm.viridis(
                np.linspace(0, 1, n_clusters_actual))
            cmap = ListedColormap(colors)

            # Plot with the derived cluster labels
            scatter = ax2.scatter(data_array[:, 0], data_array[:, 1],
                                  c=cluster_labels, cmap=cmap, alpha=0.7)
            plt.colorbar(scatter, ax=ax2, label=f'Cluster (auto: {n_clusters_actual})')

        ax2.set_title("Scatter Plot: Data Points")
        ax2.set_xlabel("Dimension 1")
        ax2.set_ylabel("Dimension 2")
        ax2.grid(True, linestyle='--', alpha=0.7)

    plt.tight_layout()
    return fig