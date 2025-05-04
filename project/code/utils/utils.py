import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import os

def load_data_to_dataframe(filepath, encoding="latin-1"):
    """
    Loads data from a text file into a Pandas DataFrame.
    Attempts to convert all columns to numeric, replacing non-numeric values with NaN.
    Optionally filters out columns with too many NaN values.
    """
    try:
        # Read the data from the file with specified encoding
        with open(filepath, "r", encoding=encoding) as f:
            lines = f.readlines()

        # Extract the header row
        header = lines[0].strip().split("\t")

        # Extract the data rows
        data = lines[1:]

        # Split each data line into fields
        data = [[field.strip() for field in line.strip().split("\t")] for line in data]

        # Create the DataFrame
        df = pd.DataFrame(data, columns=header)

        # Replace "nan" strings with NaN values
        df = df.replace("nan", np.nan)

        # Attempt to convert all columns to numeric
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        nan_threshold = 0.5  # Filter out columns with > 50% NaN values
        for col in df.columns:
            if df[col].isnull().sum() / len(df) > nan_threshold:
                print("DROP",col,"nan percentage",df[col].isnull().sum() / len(df))
                df = df.drop(col, axis=1)  # Drop the column

        return df

    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        return None
    except Exception as e:
        print(f"An error occurred: {e}")
        return None

def get_categories(df):
    """ Get a mapping for the columns that are semantically connected
    """
    input_cols = ["KS1295[%]", "6082[%]", "2024[%]", "bat-box[%]", "3003[%]", "4032[%]"]
    chem_cols = ["Al", "Si", "Cu", "Ni", "Mg", "Mn", "Fe", "Cr", "Ti", "Zr", "V", "Zn"]
    micro_cols = [
        c
        for c in df.columns
        if c.startswith("Vf_")
        or c.startswith("T_")
        or c.startswith("eut.")
        or c.startswith("delta_T")
        or c.strip() == "CSC"
    ]
    property_cols = [
        "YS(MPa)",
        "hardness(Vickers)",
        "CTEvol(1/K)(20.0-300.0°C)",
        "Density(g/cm3)",
        "Volume(m3/mol)",
        "El.conductivity(S/m)",
        "El. resistivity(ohm m)",
        "heat capacity(J/(mol K))",
        "Therm.conductivity(W/(mK))",
        "Therm. diffusivity(m2/s)",
        "Therm.resistivity(mK/W)",
        "Linear thermal expansion (1/K)(20.0-300.0°C)",
        "Technical thermal expansion (1/K)(20.0-300.0°C)",
    ]

    existing_columns = set(df.columns)

    filtered_input_cols = [col for col in input_cols if col in existing_columns]
    filtered_chem_cols = [col for col in chem_cols if col in existing_columns]
    filtered_property_cols = [col for col in property_cols if col in existing_columns]

    category_dict = {
        "Inputs": filtered_input_cols,
        "Chemistry": filtered_chem_cols,
        "Microstructure": micro_cols,
        "Properties": filtered_property_cols,
    }

    return category_dict


def normalize(df):
    return pd.DataFrame(
        StandardScaler().fit_transform(df.copy()),
        columns=df.columns,
        index=df.index
    )


# This function is used to create a new dataset file with clustered data
def simplify_data(df, k, algorithm='kmeans'):

    # Test if given algorithm is supported
    supported_algorithms = ['kmeans']
    if algorithm not in supported_algorithms:
        raise ValueError(f"'{algorithm}' is not supported.")

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df = df[numeric_cols].fillna(df.mean())

    if algorithm == 'kmeans':
        clusterer = KMeans(n_clusters=k, random_state=42, n_init=10)
        cluster_labels = clusterer.fit_predict(df)

        centers = []

        for i in range(k):
            cluster_points = df[cluster_labels == i]
            center = clusterer.cluster_centers_[i]

            distances = np.linalg.norm(cluster_points - center, axis=1)
            closest_index = np.argmin(distances)
            centers.append(cluster_points.iloc[closest_index])

    else:
        centers = []

    # Simplify the data frame
    simplified_df = pd.DataFrame(centers, columns=df.columns)

    # Save the data frame to a file
    filename = out(f"Dataset-{algorithm}-{k}.txt")
    simplified_df.to_csv(filename, sep='\t', index=False)

    print(f"Simplified data frame with {k} clusters was successfully stored in '{filename}'.")

    return simplified_df


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR   = os.path.join(ROOT_DIR, "data")
OUTPUT_DIR = os.path.join(ROOT_DIR, "out")

def test():
    with open(os.path.join(DATA_DIR, "test.txt"), 'w') as file:
        pass

# Dataframes
def get_data_frame():
    return load_data_to_dataframe(os.path.join(DATA_DIR, "Dataset.txt"))

def get_head_data_frame(count=5000):
    return get_data_frame().head(count)

def get_clustered_data_frame():
    return load_data_to_dataframe(os.path.join(DATA_DIR, "Dataset-5000.txt"))

# Use whatever dataframe you want
dataframe = get_clustered_data_frame()

def out(file):
    return os.path.join(OUTPUT_DIR, file)