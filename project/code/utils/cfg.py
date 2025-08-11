import os
from utils.utils import load_data_to_dataframe,load_computed_columns,create_dictionaries , load_all_cluster_pyramids,build_full_popout_dict,compute_all_descendant_members
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import pickle,json
import numpy as np
import glob
import pandas as pd
from collections import defaultdict

ROOT_DIR     = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR     = os.path.join(ROOT_DIR, "data")
ML_MODEL_DIR = os.path.join(DATA_DIR, "trained_models")
OUTPUT_DIR   = os.path.join(ROOT_DIR, "out")


def out(file):
    return os.path.join(OUTPUT_DIR, file)

def data(file):
    return os.path.join(DATA_DIR, file)

original_dataframe=load_data_to_dataframe()
computated_columns=load_computed_columns(DATA_DIR)

#all_clusterdicts, row_masks=create_dictionaries(original_dataframe,DATA_DIR) TODO this was for the flat level ones
all_cluster_data = load_all_cluster_pyramids(DATA_DIR+"/clusters/pyramid")

 

def load_all_embeddings_grouped(root_dir, original_dataframe=None):
    """
    Loads all embed_position_*.csv and classical_*.csv files,
    returns a nested dictionary: embeddings[dimension][method][name] = df,
    Each df will also have a column 'orig_idx' corresponding to the row of original_dataframe.
    """
    embeddings = defaultdict(lambda: defaultdict(dict))

    # Pattern 1: Deep learning embeddings (embed_position_*.csv)
    pattern1 = os.path.join(root_dir, '**', 'embed_position_*.csv')
    file_list1 = glob.glob(pattern1, recursive=True)
    for file_path in file_list1:
        filename = os.path.basename(file_path)
        if filename.startswith('embed_position_') and filename.endswith('.csv'):
            name = filename[len('embed_position_'):-len('.csv')]
        else:
            continue
        parent_folder = os.path.basename(os.path.dirname(file_path)).lower()
        # Determine dimension
        if '2d' in parent_folder:
            dimension = '2d'
        elif '3d' in parent_folder:
            dimension = '3d'
        else:
            dimension = 'other'
        # Determine method (deep learning)
        if 'ae' in parent_folder:
            method = 'AE'
        elif 'vae' in parent_folder:
            method = 'VAE'
        elif 'triplet' in parent_folder:
            method = 'triplet'
        else:
            method = 'other'
        df = pd.read_csv(file_path)
        # Remove possible unnamed index column
        if df.columns[0].startswith('Unnamed') or df.columns[0] == '':
            df = df.drop(df.columns[0], axis=1)
        # Add global/original index column
        if original_dataframe is not None:
            # If using all rows, use original index in order
            df['orig_idx'] = original_dataframe.index.values[:len(df)]
        else: 
            df['orig_idx'] = range(len(df))
        embeddings[dimension][method][name] = df

    # Pattern 2: Classical methods (classical_*.csv)
    pattern2 = os.path.join(root_dir, '**', 'classical_*.csv')
    file_list2 = glob.glob(pattern2, recursive=True)
    for file_path in file_list2:
        filename = os.path.basename(file_path)
        # Example: classical_umap_properties_2d.csv
        if not filename.startswith('classical_') or not filename.endswith('.csv'):
            continue
        short = filename[len('classical_'):-len('.csv')]
        split = short.split('_')
        if len(split) < 3:  # e.g. ['umap', 'properties', '2d']
            continue
        method = "classical_" + split[0]  # e.g. 'classical_umap'
        dimension = split[-1]
        name = '_'.join(split[1:-1])
        df = pd.read_csv(file_path)
        if df.columns[0].startswith('Unnamed') or df.columns[0] == '':
            df = df.drop(df.columns[0], axis=1)
        if original_dataframe is not None:
            df['orig_idx'] = original_dataframe.index.values[:len(df)]
        else:
            df['orig_idx'] = range(len(df))
        embeddings[dimension][method][name] = df

    return embeddings

# Usage
root_dir = DATA_DIR+"/embedding_models"
embeddings = load_all_embeddings_grouped(root_dir, original_dataframe=original_dataframe)

# Example listing all
for dimension in embeddings:
    for method in embeddings[dimension]:
        for name in embeddings[dimension][method]:
            print(f"{dimension} | {method} | {name} | shape: {embeddings[dimension][method][name].shape}")


#create normalized dataframes for multi attr coloring etc 
# Identify numeric columns (for safety/ completeness. we already have only numeric ones but whatever)
numeric_cols = original_dataframe.select_dtypes(include=['number']).columns

# StandardScaler
zscored_arr = StandardScaler().fit_transform(original_dataframe[numeric_cols])
zscored_dataframe = original_dataframe.copy()
zscored_dataframe[numeric_cols] = zscored_arr

# MinMaxScaler
minmax_arr = MinMaxScaler().fit_transform(original_dataframe[numeric_cols])
minmax_dataframe = original_dataframe.copy()
minmax_dataframe[numeric_cols] = minmax_arr
 
with open(DATA_DIR+"/mutual_info_matrix.pkl", "rb") as f:
    mi_matrix = pickle.load(f)  
inpt_sens_vol_corr=None
with open(DATA_DIR+"/inpt_sens-vol-corr_dict.json") as json_file:
    inpt_sens_vol_corr = json.load(json_file)



# interval data global bounds globally stored 

ALL_ATTRS = [
    c for c in original_dataframe.columns 
    if c not in {'index','id'} and np.issubdtype(original_dataframe[c].dtype, np.number)
]
GLOBAL_MIN = {attr: float(original_dataframe[attr].min()) for attr in ALL_ATTRS}
GLOBAL_MAX = {attr: float(original_dataframe[attr].max()) for attr in ALL_ATTRS}
  