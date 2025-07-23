import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans, AgglomerativeClustering
os.environ["LOKY_MAX_CPU_COUNT"] = "8" 

# loading the dataframe, here i just put static path...
def load_data_to_dataframe(filepath=None):
    parquet_path = r"F:\repos\group-01\project\data\dataset_v3.parquet"
    if filepath is None:
        print("Fast load DF")
        return pd.read_parquet(parquet_path)
    else:
        return pd.read_parquet(filepath)
# code to find closest point to center of a cluster
def find_representative(X, indices, center):
    dists = np.linalg.norm(X[indices] - center, axis=1)
    min_idx = np.argmin(dists)
    return indices[min_idx]

#code to write out a cluster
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

def build_depth_array(per_point_depth):
    # Returns a pandas Series: index = point index, value = max(depth) this point appears in (deepest cluster)
    return pd.Series(per_point_depth)

def save_all_parquet(depth_array, children_dict, parent_dict, folder):
    depth_array.to_frame("depth").to_parquet(os.path.join(folder, "depth_array.parquet"))
    # Children dict: make a flat table for easy loading
    rows = []
    for level, rep2children in children_dict.items():
        for rep_idx, children in rep2children.items():
            for (child_level, child_rep) in children:
                rows.append({
                    'parent_level': level, 'parent_rep_idx': rep_idx,
                    'child_level': child_level, 'child_rep_idx': child_rep
                })
    pd.DataFrame(rows).to_parquet(os.path.join(folder, 'popout_dict.parquet'))
    # Parent dict
    rows = []
    for level, rep2parent in parent_dict.items():
        for rep_idx, (parent_level, parent_rep_idx) in rep2parent.items():
            rows.append({
                'child_level': level, 'child_rep_idx': rep_idx,
                'parent_level': parent_level, 'parent_rep_idx': parent_rep_idx
            })
    pd.DataFrame(rows).to_parquet(os.path.join(folder, 'parent_dict.parquet'))
def cluster_indices(X, method='kmeans', n_clusters=2, random_state=0):
    """
    Returns: labels, centers (if applicable)
    Supports: kmeans, kmedoids, random, single, closeness, furthest, agglomerative, dbscan

    Parameters
    ----------
    X : ndarray, shape (n_points, n_features)
    method : str
      - "kmeans"           - MiniBatchKMeans
      - "kmedoids"         - Scikit-learn-extra KMedoids
      - "random"           - assign points randomly (for baseline)
      - "single"           - each point its own cluster
      - "closeness"        - assign points to nearest of randomly sampled seeds
      - "furthest"         - assign points to farthest-representative (farthest first)
      - "agglomerative"    - AgglomerativeClustering (bottom-up)
      - "dbscan"           - density-based, not for hierarchical splitting
    n_clusters : int
      Number of clusters if applicable.
    random_state : int or None

    Returns
    -------
    labels : ndarray, shape (n_points,)
    centers : ndarray or None
    """

    from sklearn.cluster import AgglomerativeClustering
    np.random.seed(random_state)
    if method == 'kmeans':
        from sklearn.cluster import MiniBatchKMeans
        kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=random_state, max_iter=100, batch_size=2048)
        labels = kmeans.fit_predict(X)
        return labels, kmeans.cluster_centers_

    elif method == 'kmedoids':
        if X.shape[0] > 5500:
            print(f"KMedoids: cluster too large ({X.shape[0]} points), using kmeans instead.")
            from sklearn.cluster import MiniBatchKMeans
            kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=random_state)
            labels = kmeans.fit_predict(X)
            return labels, kmeans.cluster_centers_
        from sklearn_extra.cluster import KMedoids
        kmedoids = KMedoids(n_clusters=n_clusters, random_state=random_state)
        labels = kmedoids.fit_predict(X)
        return labels, kmedoids.cluster_centers_

    elif method == 'random':
        n_points = X.shape[0]
        labels = np.random.randint(0, n_clusters, size=n_points)
        return labels, None

    elif method == 'single': 
        labels = np.arange(X.shape[0])
        return labels, X

    elif method == 'closeness':
        n_points = X.shape[0]
        # Pick n_clusters random seeds
        seed_indices = np.random.choice(n_points, n_clusters, replace=False)
        centers = X[seed_indices]
        # Compute nearest center for each point
        dists = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
        labels = np.argmin(dists, axis=1)
        return labels, centers

    elif method == 'furthest':
        # Farthest First Traversal (k-Center greedy)
        n_points = X.shape[0]
        centers = []
        chosen = set()
        # Start: random point
        i = np.random.randint(n_points)
        centers.append(X[i])
        chosen.add(i)
        for c in range(1, n_clusters):
            # Compute min dist to any current center for all not chosen
            dists = np.array([np.min([np.linalg.norm(x - ctr) for ctr in centers]) for x in X])
            # Mask out already chosen
            dists[list(chosen)] = -1
            j = np.argmax(dists)
            centers.append(X[j])
            chosen.add(j)
        centers_arr = np.stack(centers, axis=0)
        dists2 = np.linalg.norm(X[:, None, :] - centers_arr[None, :, :], axis=2)
        labels = np.argmin(dists2, axis=1)
        return labels, centers_arr

    elif method == 'agglomerative':
        # Bottom-up, not for recursive pyramid use, but provided for completeness
        clustering = AgglomerativeClustering(n_clusters=n_clusters)
        labels = clustering.fit_predict(X)
        # Compute simple mean as cluster "center" (for possible use, not strictly a "medoid")
        centers = np.array([X[labels == k].mean(axis=0) for k in range(n_clusters)])
        return labels, centers

    elif method == 'dbscan':
        from sklearn.cluster import DBSCAN
        clustering = DBSCAN(eps=0.5, min_samples=max(5, X.shape[0] // n_clusters))
        labels = clustering.fit_predict(X)
        # Compute means as centers for clusters that exist (ignore noise)
        clusters = [X[labels == k] for k in set(labels) if k != -1]
        if clusters:
            centers = np.array([c.mean(axis=0) for c in clusters])
        else:
            centers = None
        return labels, centers

    else:
        raise ValueError(f"Unknown clustering method {method}")
def universal_cluster_pyramid_collect(
    X, indices, level, min_size, per_level_clusters, children_dict, parent_dict, per_point_depth,
    first_level_size=100, parent_tuple=None, method='kmeans', random_state=0
):
    n_points = len(indices)
    if n_points == 0:
        return
    if level == 0:
        branch = first_level_size
    else:
        branch = max(2, min(n_points // min_size, 100))
    if n_points <= min_size or branch >= n_points:
        rep_idx = indices[0]
        if level not in per_level_clusters:
            per_level_clusters[level] = []
        per_level_clusters[level].append((rep_idx, indices.copy()))
        # ---- Update children/parent dicts with [level] ---
        if parent_tuple is not None:
            parent_level, parent_rep = parent_tuple
            # Children dict: from parent to (level, rep_idx)
            children_dict.setdefault(parent_level, dict()).setdefault(parent_rep, []).append( (level, rep_idx) )
            # Parent dict: from (level, rep_idx) to parent
            parent_dict.setdefault(level, dict())[rep_idx] = (parent_level, parent_rep)
        for i in indices:
            per_point_depth[i] = max(per_point_depth[i], level)
        return

    labels, centers = cluster_indices(X[indices], method=method, n_clusters=branch, random_state=random_state+level)
    if level not in per_level_clusters:
        per_level_clusters[level] = []
    my_rep_idxs = []
    for c in range(branch):
        cluster_indices_in_c = indices[labels == c]
        if len(cluster_indices_in_c) == 0:
            continue
        if centers is not None:
            center = centers[c]
            rep_idx = find_representative(X, cluster_indices_in_c, center)
        else:
            rep_idx = cluster_indices_in_c[0]
        per_level_clusters[level].append((rep_idx, cluster_indices_in_c.copy()))
        my_rep_idxs.append(rep_idx)

    if parent_tuple is not None:
        parent_level, parent_rep = parent_tuple
        for rep_idx in my_rep_idxs:
            children_dict.setdefault(parent_level, dict()).setdefault(parent_rep, []).append( (level, rep_idx) )
            parent_dict.setdefault(level, dict())[rep_idx] = (parent_level, parent_rep)

    for c, rep_idx in enumerate(my_rep_idxs):
        cluster_indices_in_c = indices[labels == c]
        universal_cluster_pyramid_collect(
            X, cluster_indices_in_c, level+1, min_size, per_level_clusters, children_dict, parent_dict,
            per_point_depth, first_level_size, (level, rep_idx), method, random_state
        )

# ======= Main runner, mostly unchanged =======

if __name__ == "__main__":
    output_path = "./kmeans_pyramid"
    os.makedirs(output_path, exist_ok=True)
    print("Loading data...")
    df = load_data_to_dataframe()
    X = df.values.astype(np.float32)
    print(f"Data shape: {X.shape}")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print("Scaling done.")

    N = X_scaled.shape[0]
    all_methods = [ "kmeans", "kmedoids", "furthest", "random", "closeness" ]

    for method in all_methods:
        print(f"Running method: {method}")
        per_level_clusters = dict()
        children_dict = dict()    # [level][rep_idx] → list of (child_level, child_rep_idx)
        parent_dict = dict()      # [level][rep_idx] → (parent_level, parent_rep_idx)
        per_point_depth = np.zeros(N, dtype=np.int32)

        method_folder = os.path.join(output_path, method)
        os.makedirs(method_folder, exist_ok=True)

        universal_cluster_pyramid_collect(
            X_scaled,
            np.arange(N),
            level=0,
            min_size=50,
            per_level_clusters=per_level_clusters,
            children_dict=children_dict,
            parent_dict=parent_dict,
            per_point_depth=per_point_depth,
            first_level_size=100,
            parent_tuple=None,
            method=method
        )

        write_all_level_clusters(per_level_clusters, method_folder)
        depth_array = build_depth_array(per_point_depth)
        save_all_parquet(depth_array, children_dict, parent_dict, method_folder)

        print(f"Stored to {method_folder}:")
        print("  - depth_array.parquet")
        print("  - popout_dict.parquet")
        print("  - parent_dict.parquet")
        print("Done!\n")
		