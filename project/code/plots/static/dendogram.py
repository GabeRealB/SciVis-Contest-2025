import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from matplotlib.colors import ListedColormap


def plot_dendrogram(linkage_matrix, df, selected_dims, labels=None, figsize=(12, 8),
                    cluster_labels=None, title="Hierarchisches Clustering Dendrogramm",
                    color_threshold=None, orientation='top', leaf_font_size=10,
                    scatter_plot=True):
    """
    Zeichnet ein Dendrogramm für die gegebene Linkage-Matrix und fügt optional einen Scatter-Plot
    mit zwei ausgewählten Dimensionen hinzu.

    Parameters:
    -----------
    linkage_matrix : ndarray
        Die Linkage-Matrix aus der hierarchical_cluster-Funktion
    df : pandas.DataFrame
        Der originale DataFrame
    selected_dims : list or tuple
        Die zwei Dimensionen (Spaltennamen), die für den Scatter-Plot verwendet werden sollen
    labels : list, optional
        Die Labels für jede Beobachtung im Dendrogramm
    figsize : tuple, default=(12, 8)
        Die Größe der Abbildung
    cluster_labels : array-like, optional
        Die Cluster-Labels für jede Beobachtung
    title : str, default="Hierarchisches Clustering Dendrogramm"
        Der Titel des Plots
    color_threshold : float, optional
        Der Schwellenwert, ab dem verschiedene Cluster-Farben verwendet werden
    orientation : str, default='top'
        Die Orientierung des Dendrogramms ('top', 'bottom', 'left', 'right')
    leaf_font_size : int, default=10
        Die Schriftgröße der Leaf-Labels
    scatter_plot : bool, default=True
        Ob ein Scatter-Plot der ausgewählten Dimensionen angezeigt werden soll

    Returns:
    --------
    matplotlib.figure.Figure
        Die Matplotlib-Figur
    """
    # Überprüfen, ob die ausgewählten Dimensionen im DataFrame existieren
    if len(selected_dims) != 2:
        raise ValueError("selected_dims muss genau zwei Dimensionen enthalten")

    for dim in selected_dims:
        if dim not in df.columns:
            raise ValueError(f"Dimension '{dim}' nicht im DataFrame gefunden")

    # Erstellen der Abbildung mit Subplots
    if scatter_plot:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    else:
        fig, ax1 = plt.subplots(figsize=figsize)

    # Dendrogramm zeichnen
    dendrogram_data = dendrogram(
        linkage_matrix,
        labels=labels,
        ax=ax1,
        orientation=orientation,
        color_threshold=color_threshold,
        leaf_font_size=leaf_font_size
    )

    ax1.set_title(title)
    ax1.set_xlabel("Beobachtungen")
    ax1.set_ylabel("Distanz")

    # Scatter-Plot mit ausgewählten Dimensionen hinzufügen
    if scatter_plot:
        # Standard-Farben für Cluster oder eine Farbe, wenn keine Cluster definiert sind
        if cluster_labels is not None:
            n_clusters = len(np.unique(cluster_labels))
            colors = plt.cm.tab10(np.linspace(0, 1, n_clusters)) if n_clusters <= 10 else plt.cm.viridis(
                np.linspace(0, 1, n_clusters))
            cmap = ListedColormap(colors)
            scatter = ax2.scatter(df[selected_dims[0]], df[selected_dims[1]],
                                  c=cluster_labels, cmap=cmap, alpha=0.7)
            plt.colorbar(scatter, ax=ax2, label='Cluster')
        else:
            ax2.scatter(df[selected_dims[0]], df[selected_dims[1]], alpha=0.7)

        ax2.set_title(f"Scatter-Plot: {selected_dims[0]} vs {selected_dims[1]}")
        ax2.set_xlabel(selected_dims[0])
        ax2.set_ylabel(selected_dims[1])
        ax2.grid(True, linestyle='--', alpha=0.7)

    plt.tight_layout()
    return fig