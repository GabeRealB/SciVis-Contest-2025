import os
import utils.utils as utils



ROOT_DIR   = os.path.join("..") # expected execution path is "project/code"
DATA_DIR   = os.path.join(ROOT_DIR, "data")
OUTPUT_DIR = os.path.join(ROOT_DIR, "out")

DATA_FILE  = os.path.join(DATA_DIR, "Dataset_VisContest_Rapid_Alloy_development_v3.txt")

DATA_FRAME = utils.load_data_to_dataframe(DATA_FILE)
DATA_FRAME_REDUCED = DATA_FRAME.head(5000)

debug_mode = False # Controls whether to use the full dataset or only the first 5000 records



def df():
    return DATA_FRAME_REDUCED if debug_mode else DATA_FRAME