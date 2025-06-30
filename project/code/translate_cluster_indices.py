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

def translate_indices(clusters, index_mapping):
    """
    Translate relative indices to absolute indices using the provided mapping.
    
    Args:
        clusters: Dictionary with relative indices
        index_mapping: Dictionary mapping relative indices to absolute indices
        
    Returns:
        dict: Dictionary with absolute indices
    """
    translated_clusters = {}
    
    for rep_idx, member_indices in clusters.items():
        # Translate representative index
        if rep_idx in index_mapping:
            abs_rep_idx = index_mapping[rep_idx]
        else:
            print(f"Warning: Representative index {rep_idx} not found in mapping")
            abs_rep_idx = rep_idx
        
        # Translate member indices
        abs_member_indices = []
        for member_idx in member_indices:
            if member_idx in index_mapping:
                abs_member_indices.append(index_mapping[member_idx])
            else:
                print(f"Warning: Member index {member_idx} not found in mapping")
                abs_member_indices.append(member_idx)
        
        translated_clusters[abs_rep_idx] = member_indices
    
    return translated_clusters

def create_index_mapping_from_clusters(next_larger_cluster_file):
    """
    Create a mapping from line indices to the rep index in the next larger cluster file.
    For each index (line) in the current cluster file, the mapping is to the rep index
    in the next larger cluster file at that line.
    
    Args:
        next_larger_cluster_file: Path to the next larger cluster dict file
    Returns:
        dict: Mapping from line index (0, 1, 2, ...) to rep index in next larger cluster
    """
    mapping = {}
    with open(next_larger_cluster_file, 'r') as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if line:
                parts = line.split('\t')
                if len(parts) == 2:
                    rep_idx = int(parts[0])
                    mapping[line_idx] = rep_idx
    return mapping

def main():
    # Define the base directory and cluster sizes in descending order
    base_dir = Path("../data/kmeans")
    cluster_sizes = [500, 100]
    
    print("Starting index translation process...")
    print(f"Cluster sizes to process: {cluster_sizes}")
    
    # Start with the largest cluster (100000) - this one already has absolute indices
    largest_size = cluster_sizes[0]
    largest_file = base_dir / str(largest_size) / "dict.txt"
    
    if not largest_file.exists():
        print(f"Error: Largest cluster file not found: {largest_file}")
        return
    
    print(f"\nLoading largest cluster file: {largest_file}")
    largest_clusters = load_cluster_dict(largest_file)
    print(f"Loaded {len(largest_clusters)} clusters from {largest_size} cluster file")
    
    # Create initial index mapping from the largest cluster
    current_mapping = create_index_mapping_from_clusters(largest_file)
    print(f"Created initial mapping with {len(current_mapping)} entries")
    
    # Process each smaller cluster size
    for i in range(1, len(cluster_sizes)):
        current_size = cluster_sizes[i]
        current_file = base_dir / str(current_size) / "dict.txt"
        
        if not current_file.exists():
            print(f"Warning: Cluster file not found: {current_file}")
            continue
        
        print(f"\nProcessing cluster size: {current_size}")
        print(f"Loading file: {current_file}")
        
        # Load current cluster file
        current_clusters = load_cluster_dict(current_file)
        print(f"Loaded {len(current_clusters)} clusters")
        
        # Translate indices using current mapping
        print("Translating indices...")
        translated_clusters = translate_indices(current_clusters, current_mapping)
        
        # Save translated file
        translated_file = base_dir / str(current_size) / "dict_absolute.txt"
        print(f"Saving translated file: {translated_file}")
        save_cluster_dict(translated_clusters, translated_file)
        
        # Update mapping for next iteration
        print("Updating index mapping...")
        new_mapping = create_index_mapping_from_clusters(current_file)
        current_mapping = new_mapping
        print(f"Updated mapping has {len(current_mapping)} entries")
    
    print("\nIndex translation completed!")
    print("All cluster files have been processed and saved with '_absolute.txt' suffix.")

if __name__ == "__main__":
    main() 