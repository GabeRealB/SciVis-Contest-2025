import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans

parquet_path = "/home/luser/repos/group-01/project/data/dataset_v3.parquet"

def load_data_to_dataframe(filepath=None):
    if filepath is None:
        print("Fast load DF")
        return pd.read_parquet(parquet_path)
    else:
        raise RuntimeError("Provide your own data filepath if not using data.parquet")

def find_representative(X, indices, center):
    dists = np.linalg.norm(X[indices] - center, axis=1)
    min_idx = np.argmin(dists)
    return indices[min_idx]

def decide_branch(n_points, min_size, max_branch=100):
    branch = min(n_points // min_size, max_branch)
    return max(2, branch)

def hierarchical_kmeans_collect(X, indices, level, min_size, per_level_clusters, first_level_size=100):
    n_points = len(indices)
    # Decide how many clusters for this split
    if level == 0:
        branch = first_level_size
    else:
        branch = decide_branch(n_points, min_size)
    # Base case: don't split more
    if n_points <= min_size or branch >= n_points:
        # Add this as a cluster at this level
        rep_idx = indices[0]
        if level not in per_level_clusters:
            per_level_clusters[level] = []
        per_level_clusters[level].append((rep_idx, indices.copy()))
        return
    # Do KMeans and collect clusters for this level
    kmeans = MiniBatchKMeans(n_clusters=branch, random_state=42+level, max_iter=100, batch_size=2048)
    labels = kmeans.fit_predict(X[indices])
    if level not in per_level_clusters:
        per_level_clusters[level] = []
    for c in range(branch):
        cluster_indices = indices[labels == c]
        if len(cluster_indices) == 0:
            continue
        center = kmeans.cluster_centers_[c]
        rep_idx = find_representative(X, cluster_indices, center)
        per_level_clusters[level].append((rep_idx, cluster_indices.copy()))
        # Recurse further for this cluster
        hierarchical_kmeans_collect(X, cluster_indices, level+1, min_size, per_level_clusters, first_level_size)

def write_all_level_clusters(per_level_clusters, output_folder):
    for level, clusters in per_level_clusters.items():
        num_clus = len(clusters)
        folder_name = f"level_{level}_{num_clus}"
        folder_path = os.path.join(output_folder, folder_name)
        os.makedirs(folder_path, exist_ok=True)
        dict_path = os.path.join(folder_path, "dict.txt")
        with open(dict_path, "w") as f:
            for rep_idx, pts in clusters:
                pts_str = ",".join(str(i) for i in pts)
                f.write(f"{rep_idx}\t{pts_str}\n")
        print(f"Wrote {num_clus} clusters at level {level} to {dict_path}")

if __name__ == "__main__":
    output_path = "/home/luser/repos/group-01/project/data/kmeans_pyramid"
    os.makedirs(output_path, exist_ok=True)
    print("Loading data...")
    df = load_data_to_dataframe()
    X = df.values.astype(np.float32)
    print(f"Data shape: {X.shape}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print("Scaling done.")

    per_level_clusters = dict()
    print("Collecting hierarchical kmeans cluster indices per level...")
    hierarchical_kmeans_collect(
        X_scaled,
        np.arange(X_scaled.shape[0]),
        level=0,
        min_size=50,
        per_level_clusters=per_level_clusters,
        first_level_size=100
    )
    write_all_level_clusters(per_level_clusters, output_path)
    print(f"Done!")