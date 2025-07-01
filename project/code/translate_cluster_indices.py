#!/usr/bin/env python3
"""
Script to translate relative cluster indices to absolute indices.

This script processes kmeans clustering results where smaller cluster files
contain indices that reference the next larger cluster file. The goal is to
convert all indices to absolute indices that reference the original dataset.

Usage:
    python translate_cluster_indices.py
"""

import os
import json
from pathlib import Path

def load_cluster_dict(file_path):
    """
    Load cluster dictionary from a dict.txt file.
    
    Args:
        file_path: Path to the dict.txt file
        
    Returns:
        dict: Dictionary mapping representative index to list of member indices
    """
    clusters = {}
    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                parts = line.split('\t')
                if len(parts) == 2:
                    rep_idx = int(parts[0])
                    member_indices = [int(idx) for idx in parts[1].split(',')]
                    clusters[rep_idx] = member_indices
    return clusters

def save_cluster_dict(clusters, file_path):
    """
    Save cluster dictionary to a dict.txt file.
    
    Args:
        clusters: Dictionary mapping representative index to list of member indices
        file_path: Path to save the dict.txt file
    """
    with open(file_path, 'w') as f:
        for rep_idx, member_indices in clusters.items():
            member_str = ','.join(map(str, member_indices))
            f.write(f"{rep_idx}\t{member_str}\n")

def create_index_mapping_from_larger_file(next_larger_file):
    """
    Create a mapping from line index to the representative index in the next larger cluster file.
    Args:
        next_larger_file: Path to the next larger cluster's dict.txt file
    Returns:
        dict: Mapping from line index (0, 1, ...) to representative index in next larger cluster
    """
    mapping = {}
    with open(next_larger_file, 'r') as f:
        for i, line in enumerate(f):
            line = line.strip()
            if line:
                parts = line.split('\t')
                if len(parts) == 2:
                    rep_idx = int(parts[0])
                    mapping[i] = rep_idx
    return mapping

def translate_indices(clusters, index_mapping):
    """
    Translate all indices (rep and members) using the provided mapping.
    Args:
        clusters: Dictionary with relative indices
        index_mapping: Dictionary mapping line indices to absolute indices
    Returns:
        dict: Dictionary with absolute indices
    """
    translated_clusters = {}
    for rep_idx, member_indices in clusters.items():
        # rep_idx is the line number in the next larger cluster file
        abs_rep_idx = index_mapping[rep_idx]
        abs_member_indices = [index_mapping[midx] for midx in member_indices]
        translated_clusters[abs_rep_idx] = abs_member_indices
    return translated_clusters

def main():
    # Define the base directory and cluster sizes in descending order
    base_dir = Path("../data/kmeans")
    cluster_sizes = [100000, 50000, 25000, 12500, 6250, 3125, 1562, 500]
    print("Starting index translation process...")
    print(f"Cluster sizes to process: {cluster_sizes}")
    # Start with the largest cluster (100000) - this one already has absolute indices
    # For the next smaller, always use the previous as mapping
    for i in range(1, len(cluster_sizes)):
        next_larger_size = cluster_sizes[i-1]
        current_size = cluster_sizes[i]
        next_larger_file = base_dir / str(next_larger_size) / "dict.txt"
        current_file = base_dir / str(current_size) / "dict.txt"
        if not next_larger_file.exists() or not current_file.exists():
            print(f"Warning: File not found: {next_larger_file} or {current_file}")
            continue
        print(f"\nProcessing cluster size: {current_size}")
        print(f"Loading mapping from: {next_larger_file}")
        index_mapping = create_index_mapping_from_larger_file(next_larger_file)
        print(f"Loading clusters from: {current_file}")
        current_clusters = load_cluster_dict(current_file)
        print(f"Translating indices...")
        translated_clusters = translate_indices(current_clusters, index_mapping)
        translated_file = base_dir / str(current_size) / "dict_absolute.txt"
        print(f"Saving translated file: {translated_file}")
        save_cluster_dict(translated_clusters, translated_file)
    print("\nIndex translation completed!")
    print("All cluster files have been processed and saved with '_absolute.txt' suffix.")

if __name__ == "__main__":
    main() 