import os
from utils.utils import load_data_to_dataframe,load_computed_columns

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