from sklearn.cluster import KMeans
import pandas as pd
import numpy as np
from utils.cfg import *
from sklearn.preprocessing import StandardScaler
from utils.dimension_reduction import get_reduced_dataset_cached
from random import randrange
import os
import json
import time

def calculate_metrics(original_dataframe, reps, metrics_path=None):
    """
    Calculate various metrics for the clustering results.
    
    Args:
        original_dataframe: The original dataset
        reps: The representatives/cluster centers
        metrics_path: Optional path to save the metrics to
    
    Returns:
        dict: Dictionary containing the calculated metrics
    """
    t0 = time.time()
    
    # Calculate minimum distances
    min_distances = []
    for _, row in original_dataframe.iterrows():
        distances = np.linalg.norm(reps - row.values, axis=1)
        min_distances.append(np.min(distances))
    
    min_distances = np.array(min_distances)
    
    # Coverage Distribution als Dictionary: epsilon -> Anteil abgedeckter Punkte
    coverage_dict = {}
    # Wähle epsilon-Werte (500 logarithmisch verteilte Werte von 1 bis 2.000.000)
    epsilons = np.logspace(np.log10(1), np.log10(2_000_000), 500)
    n = len(min_distances)
    for eps in epsilons:
        covered = np.sum(min_distances <= eps)
        coverage_dict[float(eps)] = covered / n  # Anteil (0..1)
    
    # Calculate metrics
    metrics = {
        'min_min_distance': float(np.min(min_distances)),
        'avg_min_distance': float(np.mean(min_distances)),
        'median_min_distance': float(np.median(min_distances)),
        'max_min_distance': float(np.max(min_distances)),
        'reconstruction_error': float(np.mean(min_distances**2)),
        'coverage_distribution': coverage_dict  # Dictionary: epsilon -> Anteil
    }
    
    # Save metrics if path is provided
    if metrics_path:
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=4)
    
    print(f"[Timing] Metrics calculation: {time.time() - t0:.3f} s")
    return metrics

def simplify_data(df, k, algorithm='kmeans'):
    """
    Simplify a dataframe by reducing it to representative points using different clustering algorithms.
    Multiple cluster sizes can be specified, and results are computed efficiently by using previous results.

    Parameters:
    -----------
    df : pandas DataFrame
        The input dataframe containing numeric data
    k : list[int]
        List of cluster sizes to compute
    algorithm : str
        Clustering algorithm to use: 'kmeans', 'dbscan', 'sample', 'hierarchical', 'random'

    Returns:
    --------
    dict
        Dictionary mapping cluster sizes to their respective simplified dataframes
    """
    # Test if given algorithm is supported
    supported_algorithms = ['kmeans', 'random_2d']
    if algorithm not in supported_algorithms:
        raise ValueError(f"'{algorithm}' is not supported. Use one of {supported_algorithms}")

    # Convert single k to list if necessary
    if isinstance(k, int):
        k = [k]
    
    # Sort k in descending order
    k = sorted(k, reverse=True)

    # Normalize the numeric data
    scaler = StandardScaler()
    df_scaled = pd.DataFrame(scaler.fit_transform(df), columns=df.columns, index=df.index)

    print(f"Simplifying data with {algorithm} algorithm for cluster sizes: {k}...")

    # Dictionary to store results for each k
    results = {}
    current_df = df_scaled

    # Process each cluster size
    for cluster_size in k:
        print(f"\nProcessing cluster size: {cluster_size}")
        
        # Get clusters using the appropriate function
        if algorithm == 'kmeans':
            clusters = kmeans_cluster(current_df, cluster_size)
        elif algorithm == 'random_2d':
            clusters = random_2d_cluster(current_df, cluster_size)

        # Create simplified dataframe from representative points
        centers = [df.iloc[rep_idx] for rep_idx in clusters.keys()]
        simplified_df = pd.DataFrame(centers, columns=df.columns)
        results[cluster_size] = simplified_df

        # Create directory structure
        base_dir = data(algorithm)
        cluster_dir = os.path.join(base_dir, str(cluster_size))
        os.makedirs(cluster_dir, exist_ok=True)

        # Save the simplified data frame
        data_file = os.path.join(cluster_dir, 'data.txt')
        simplified_df.to_csv(data_file, sep='\t', index=False)
        print(f"Simplified data frame with {len(simplified_df)} points was successfully stored in '{data_file}'.")

        # Save the cluster dictionary
        dict_file = os.path.join(cluster_dir, 'dict.txt')
        with open(dict_file, 'w') as f:
            for rep_idx, cluster_indices in clusters.items():
                f.write(f"{rep_idx}\t{','.join(map(str, cluster_indices))}\n")
        print(f"Cluster dictionary was successfully stored in '{dict_file}'.")

        print(f"Calculating metrics")
        # Calculate and save metrics
        metrics_path = os.path.join(cluster_dir, 'metrics.json')
        calculate_metrics(df, simplified_df.values, metrics_path)
        print(f"Metrics were successfully stored in '{metrics_path}'.")

        # Use the current simplified dataframe as input for the next iteration
        current_df = simplified_df

    return results

def kmeans_cluster(df, n_clusters):
    # Führe KMeans durch
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=1, max_iter=100)
    cluster_labels = kmeans.fit_predict(df)
    
    # Initialisiere das Dictionary
    clusters = {}

    print("KMeans clustering completed, now creating dictionary...")
    
    # Für jeden Cluster
    for i in range(n_clusters):
        # Finde die Indizes der Punkte in diesem Cluster
        cluster_indices = np.where(cluster_labels == i)[0]
        
        # Finde den Punkt, der am nächsten am Clusterzentrum liegt
        cluster_points = df.iloc[cluster_indices]
        center = kmeans.cluster_centers_[i]
        distances = np.linalg.norm(cluster_points - center, axis=1)
        representative_idx = cluster_indices[np.argmin(distances)]
        
        # Stelle sicher, dass der Repräsentant im Array ist
        if representative_idx not in cluster_indices:
            cluster_indices = np.append(cluster_indices, representative_idx)
        
        # Speichere den repräsentativen Punkt als Key und die Cluster-Indizes als Value
        clusters[representative_idx] = cluster_indices
        
        # Drucke Fortschritt
        print(f"\rKMeans clustering progress: {((i+1)/n_clusters)*100:.1f}%", end="")
    print()  # Neue Zeile am Ende
    return clusters

def random_2d_cluster(df, n_clusters):
    """
    Generates random points in 2D space and finds the closest points from the PCA dataset.
    Then assigns each point to its nearest cluster center.
    
    Args:
        df: The original dataset
        n_clusters: Number of points to generate
    
    Returns:
        dict: Dictionary mapping representative indices to lists of their cluster members
    """
    print(f"\nStarting random 2D clustering with {n_clusters} clusters...")
    
    # Load PCA reduced data
    print("Loading PCA reduced data...")
    pca_data = pd.read_csv(data('Dataset-pca.txt'), sep='\t').values
    print(f"Loaded {len(pca_data)} PCA points")
    
    # Find closest points for each random point
    print("\nFinding cluster centers...")
    representative_indices = []

    while len(representative_indices) < n_clusters:
        random_point = (np.random.uniform(-20, 20), np.random.uniform(-10, 20))
        
        distances = np.linalg.norm(pca_data - random_point, axis=1)
        
        neighbor_count = np.sum(distances < 0.5)

        closest_idx = np.argmin(distances)

        if closest_idx not in representative_indices and neighbor_count > 3:
            representative_indices.append(closest_idx)
            print(f"\rRandom points found: {(len(representative_indices)/n_clusters)*100:.1f}%", end="")

    print("\nFound all cluster centers")
    
    # Initialize clusters dictionary with empty lists
    clusters = {idx: [] for idx in representative_indices}
    
    # Assign each point to its nearest cluster center
    print("\nAssigning points to clusters...")
    total_points = len(pca_data)
    for point_idx in range(total_points):
        # Calculate distances to all cluster centers
        distances = np.linalg.norm(pca_data[representative_indices] - pca_data[point_idx], axis=1)
        # Get index of closest cluster center
        closest_cluster_idx = representative_indices[np.argmin(distances)]
        # Add point to its cluster
        clusters[closest_cluster_idx].append(point_idx)
        
        if (point_idx + 1) % 1000 == 0 or point_idx == total_points - 1:
            print(f"\rAssigning points: {((point_idx+1)/total_points)*100:.1f}% ({point_idx+1}/{total_points})", end="")
    
    return clusters