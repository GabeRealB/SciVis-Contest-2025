import os
import utils.utils as utils


# Anchor root directory based on the configs location
CONFIG_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(CONFIG_DIR, ".."))  # points to project root 
DATA_DIR   = os.path.join(ROOT_DIR, "data")
OUTPUT_DIR = os.path.join(ROOT_DIR, "out")
ML_MODEL_DIR = os.path.join(DATA_DIR,"trained_models")

DATA_FILE  = os.path.join(DATA_DIR, "Dataset_VisContest_Rapid_Alloy_development_v3.txt")

DATA_FRAME = utils.load_data_to_dataframe(DATA_FILE)
DATA_FRAME_REDUCED = DATA_FRAME.head(5000)

debug_mode = False # Controls whether to use the full dataset or only the first 5000 records



def df():
    return DATA_FRAME_REDUCED if debug_mode else DATA_FRAME