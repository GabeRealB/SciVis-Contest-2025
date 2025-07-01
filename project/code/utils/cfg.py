import os
from utils.utils import load_data_to_dataframe,load_computed_columns,create_dictionaries

ROOT_DIR     = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR     = os.path.join(ROOT_DIR, "data")
ML_MODEL_DIR = os.path.join(DATA_DIR, "trained_models")
OUTPUT_DIR   = os.path.join(ROOT_DIR, "out")


def out(file):
    return os.path.join(OUTPUT_DIR, file)

def data(file):
    return os.path.join(DATA_DIR, file)

dict_str = 'dict_absolute.txt'
original_dataframe=load_data_to_dataframe()
computated_columns=load_computed_columns(DATA_DIR)
all_clusterdicts, row_masks=create_dictionaries(original_dataframe,DATA_DIR)