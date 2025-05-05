from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.cluster import KMeans
import pandas as pd
import numpy as np
from utils.utils import data

def simplify_data(df, k, algorithm='kmeans'):
    """
    Simplify a dataframe by reducing it to representative points using different clustering algorithms.

    Parameters:
    -----------
    df : pandas DataFrame
        The input dataframe containing numeric data
    k : int
        Number of clusters for kmeans or sample methods
    algorithm : str
        Clustering algorithm to use: 'kmeans', 'dbscan', or 'sample'

    Returns:
    --------
    pandas DataFrame
        A simplified dataframe containing representative points
    """
    # Test if given algorithm is supported
    supported_algorithms = ['kmeans', 'dbscan', 'sample']
    if algorithm not in supported_algorithms:
        raise ValueError(f"'{algorithm}' is not supported. Use one of {supported_algorithms}")

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df = df[numeric_cols].fillna(df.mean())

    print(f"Simplifying data with {algorithm} algorithm...")

    if algorithm == 'kmeans':
        clusterer = KMeans(n_clusters=k, random_state=42, n_init=10)
        cluster_labels = clusterer.fit_predict(df)

        print("Clusters have been identified")

        centers = []

        for i in range(k):
            cluster_points = df[cluster_labels == i]
            center = clusterer.cluster_centers_[i]

            distances = np.linalg.norm(cluster_points - center, axis=1)
            closest_index = np.argmin(distances)
            centers.append(cluster_points.iloc[closest_index])

    elif algorithm == 'dbscan':
        from sklearn.cluster import DBSCAN

        # Apply DBSCAN
        clusterer = DBSCAN(eps=0.5, min_samples=5)
        cluster_labels = clusterer.fit_predict(df)

        # Get unique labels (-1 is noise)
        unique_labels = set(cluster_labels)
        if -1 in unique_labels:
            unique_labels.remove(-1)  # Remove noise label

        print(f"DBSCAN identified {len(unique_labels)} clusters and {sum(cluster_labels == -1)} noise points")

        # For each cluster, find the point closest to the center
        centers = []

        for label in unique_labels:
            cluster_points = df[cluster_labels == label]
            cluster_center = cluster_points.mean().values

            # Find the point closest to the cluster center
            distances = np.linalg.norm(cluster_points - cluster_center, axis=1)
            closest_index = np.argmin(distances)
            centers.append(cluster_points.iloc[closest_index])

        # If we have noise points and fewer centers than k, add some noise points
        noise_points = df[cluster_labels == -1]
        if not noise_points.empty and len(centers) < k:
            # Add some representative noise points to reach k centers if possible
            num_noise_to_add = min(k - len(centers), len(noise_points))
            if num_noise_to_add > 0:
                # Use K-means to find representative noise points
                if len(noise_points) > num_noise_to_add:
                    noise_kmeans = KMeans(n_clusters=num_noise_to_add, random_state=42, n_init=10)
                    noise_labels = noise_kmeans.fit_predict(noise_points)

                    for i in range(num_noise_to_add):
                        noise_cluster = noise_points[noise_labels == i]
                        noise_center = noise_kmeans.cluster_centers_[i]
                        distances = np.linalg.norm(noise_cluster - noise_center, axis=1)
                        closest_index = np.argmin(distances)
                        centers.append(noise_cluster.iloc[closest_index])
                else:
                    # If we have fewer noise points than needed, take all of them
                    for _, noise_point in noise_points.iterrows():
                        centers.append(noise_point)

    elif algorithm == 'sample':
        centers = df.sample(n=k, random_state=42)
    else:
        centers = []

    # Simplify the data frame
    if isinstance(centers, list):
        simplified_df = pd.DataFrame(centers, columns=df.columns)
    else:
        simplified_df = centers.reset_index(drop=True)

    # Save the data frame to a file
    filename = data(f"Dataset-{algorithm}-{k}.txt")
    simplified_df.to_csv(filename, sep='\t', index=False)

    print(f"Simplified data frame with {len(simplified_df)} points was successfully stored in '{filename}'.")

    return simplified_df


def hierarchical_cluster(df, method='ward', metric='euclidean', n_clusters=None, distance_threshold=None):
    """
    Führt hierarchisches Clustering auf einem Pandas DataFrame durch.

    Parameters:
    -----------
    df : pandas.DataFrame
        Der DataFrame, der geclustert werden soll. Jede Zeile ist eine Beobachtung, jede Spalte eine Dimension.
    method : str, default='ward'
        Die Linkage-Methode für das hierarchische Clustering.
        Optionen: 'single', 'complete', 'average', 'weighted', 'centroid', 'median', 'ward'
    metric : str, default='euclidean'
        Das Distanzmaß, das verwendet werden soll.
        Optionen: 'euclidean', 'manhattan', 'correlation', 'cosine', etc.
    n_clusters : int, optional
        Die Anzahl der Cluster, in die das Dendrogramm geschnitten werden soll.
        Wenn None, wird kein Cutting durchgeführt.
    distance_threshold : float, optional
        Ein Distanzschwellenwert, bei dem das Dendrogramm geschnitten werden soll.
        Wird nur verwendet, wenn n_clusters None ist.

    Returns:
    --------
    tuple
        (linkage_matrix, cluster_labels)
        - linkage_matrix: Die berechnete Linkage-Matrix
        - cluster_labels: Die Cluster-Labels für jede Beobachtung im originalen DataFrame
    """
    # Sicherstellen, dass nur numerische Daten verwendet werden
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] < df.shape[1]:
        print(
            f"Warnung: Nicht-numerische Spalten wurden ignoriert. {numeric_df.shape[1]} von {df.shape[1]} Spalten werden verwendet.")

    # NaN-Werte behandeln
    if numeric_df.isnull().any().any():
        print("Warnung: NaN-Werte gefunden. Sie werden durch den Mittelwert der jeweiligen Spalte ersetzt.")
        numeric_df = numeric_df.fillna(numeric_df.mean())

    # Linkage-Matrix berechnen
    linkage_matrix = linkage(numeric_df.values, method=method, metric=metric)

    # Cluster-Labels basierend auf der Linkage-Matrix zuweisen
    if n_clusters is not None:
        cluster_labels = fcluster(linkage_matrix, n_clusters, criterion='maxclust')
    elif distance_threshold is not None:
        cluster_labels = fcluster(linkage_matrix, distance_threshold, criterion='distance')
    else:
        cluster_labels = None

    return linkage_matrix, cluster_labels