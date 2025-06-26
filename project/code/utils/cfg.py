import os
from utils.utils import load_data_to_dataframe

ROOT_DIR     = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR     = os.path.join(ROOT_DIR, "data")
ML_MODEL_DIR = os.path.join(DATA_DIR, "trained_models")
OUTPUT_DIR   = os.path.join(ROOT_DIR, "out")


def out(file):
    return os.path.join(OUTPUT_DIR, file)

<<<<<<< HEAD

def data(file=None):
    base_dir = r"F:/repos/group-01/project/data"
    if file is None:
        return base_dir
    else:
        return os.path.join(base_dir, file)
=======
def data(file):
    return os.path.join(DATA_DIR, file)
    
# Use whatever dataframe you want
original_dataframe = load_data_to_dataframe()
>>>>>>> origin/main
