import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import umap
import glob
import os

def create_dictionaries(original_dataframe,data_dir):
    #here we read in all clusterings and store them properly in a dictionary. Also we create boolmasks for the clusters
    all_dicts = {}
    top_level_dirs = [d for d in glob.glob(os.path.join(data_dir, '*')) if os.path.isdir(d)]
    exclude = {'trained_models'}  # Set of dirs to exclude

    for top_dir in top_level_dirs:
        top_name = os.path.basename(top_dir)
        if top_name in exclude:
            continue
        all_dicts[top_name] = {}
        for subdir in glob.glob(os.path.join(top_dir, '*')):
            if not os.path.isdir(subdir):
                continue
            dict_path = os.path.join(subdir, "dict.txt")
            if not os.path.isfile(dict_path):
                continue
            sub_name = os.path.basename(subdir)
            with open(dict_path, "r") as f:
                d = {}
                for line in f:
                    if not line.strip():
                        continue
                    key, vals = line.strip().split("\t")
                    d[int(key)] = [int(x) for x in vals.split(',')]
                all_dicts[top_name][sub_name] = d


    boolmasks = {}

    for top_name, subfolders in all_dicts.items():
        boolmasks[top_name] = {}
        for sub_name, cluster_dict in subfolders.items():
            mask_index = set(cluster_dict.keys())
            # We only check the indices to see what matches
            mask = pd.Index(original_dataframe.index).isin(mask_index) 
            boolmasks[top_name][sub_name] = mask

    return all_dicts, boolmasks


def load_computed_columns(data_dir, exclude_files=('original_dataframe.csv',)):
    #to optionally exclude other csvs IF we ever added them. Remember to change the exclude files default then!
    computed_columns = {}
    for fname in os.listdir(data_dir):
        if not fname.endswith('.csv'):
            continue
        if fname in exclude_files:
            continue
        key = os.path.splitext(fname)[0]
        computed_columns[key] = pd.read_csv(os.path.join(data_dir, fname), index_col=0)
    return computed_columns

def data(filename):
    """
    Gibt den absoluten Pfad zu einer Datei im data-Verzeichnis zurück.
    
    Args:
        filename (str): Name der Datei im data-Verzeichnis
        
    Returns:
        str: Absoluter Pfad zur Datei
    """
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, '..', '..', 'data', filename)

def load_data_to_dataframe(filepath=None, encoding="latin-1", load_from_textfile_ovverride=False):
    """
    Loads data from a text file into a Pandas DataFrame.
    Attempts to convert all columns to numeric, replacing non-numeric values with NaN.
    Optionally filters out columns with too many NaN values.
    """
    if (filepath is None or "Dataset_VisContest_Rapid_Alloy_development_v3.txt" in filepath) and not load_from_textfile_ovverride:
        #if loading the default dataset is wanted, load fast variant 
        here = os.path.dirname(os.path.abspath(__file__)) 
        default_path = os.path.join(here, '..', '..', 'data', 'dataset_v3.parquet')
        filepath = os.path.abspath(default_path)
        print("Fast load DF")
        return pd.read_parquet(default_path)
    try:
        if filepath is None:
            here = os.path.dirname(os.path.abspath(__file__)) 
            default_path = os.path.join(here, '..', '..', 'data', 'Dataset_VisContest_Rapid_Alloy_development_v3.txt')
            filepath = os.path.abspath(default_path)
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
    input_cols = ["KS1295[%]", "6082[%]", "2024[%]", "bat-box[%]", "3003[%]", "4032[%]"] #6 inputs 
    chem_cols = ["Al", "Si", "Cu", "Ni", "Mg", "Mn", "Fe", "Cr", "Ti", "Zr", "V", "Zn"]
    micro_cols = [
        c
        for c in df.columns
        if c.startswith("Vf_")
        or c.startswith("T_")
        or c.startswith("eut.")
        or c.startswith("delta_T") 
        or c=="T(sol)"
        or c=="T(liqu)"
    ]
    property_cols = [#3 mechanical 11 thermophysical
        "CSC", #mech
        "YS(MPa)", #mech
        "hardness(Vickers)", #mech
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
        "Technical thermal expansion (1/K)(20.0-300.0°C)"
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

def get_attribute_options(df):
    options = []
    for col in df.columns:
        options.append({'label': col, 'value': col})
    return options

def get_categories_finer(df):
    """Get mappings for semantically connected column categories and finer subcategories with explanations."""
    # Input categories
    input_cols = [
        "KS1295[%]", "6082[%]", "2024[%]", "Batterybox [%]", "4043 [%]", "3003 [%]"
    ]
    chem_cols = [
        "Al", "Si", "Cu", "Ni", "Mg", "Mn", "Fe", "Cr", "Ti", "Zr", "V", "Zn"
    ]

    # Property subcategories:
    mechanical_cols = ["CSC", "YS(MPa)", "hardness(Vickers)"]
    thermophysical_cols = [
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
        "Technical thermal expansion (1/K)(20.0-300.0°C)"
    ]
    property_cols = mechanical_cols + thermophysical_cols

    # Microstructure, phase fractions, etc.
    micro_cols = [
        c for c in df.columns
        if c.startswith("Vf_") or c.startswith("T_") or c.startswith("eut.") or c.startswith("delta_T")
    ]

    category_dict = {
        "Inputs": input_cols,
        "Chemistry": chem_cols,
        "Microstructure": micro_cols,
        "Properties": property_cols,
        # Finer categories:
        "Properties_Mechanical": mechanical_cols,
        "Properties_Thermophysical": thermophysical_cols,
    }

    # (optional) reverse lookup: map each column to its category name
    flat_map = {}
    for maincat, collist in category_dict.items():
        for c in collist:
            flat_map[c] = maincat

    return category_dict, flat_map

    
#data explanations as per the contests website
col_explanations = {
    # Inputs
    "KS1295[%]": "Mixing ratio of first scrap alloy (Al-Si piston alloy) [%]",
    "6082[%]": "Mixing ratio of second scrap alloy (6082 Al alloy) [%]",
    "2024[%]": "Mixing ratio of third scrap alloy (2024 Al alloy) [%]",
    "Batterybox [%]": "Mixing ratio of battery box scrap (mixture of 6xxx Al alloys) [%]",
    "4043 [%]": "Mixing ratio of 4043 Al alloy scrap [%]",
    "3003 [%]": "Mixing ratio of 3003 Al alloy scrap [%]",

    # Chemistry
    "Al": "Aluminum content after mixing [%]",
    "Si": "Silicon content after mixing [%]",
    "Cu": "Copper content after mixing [%]",
    "Ni": "Nickel content after mixing [%]",
    "Mg": "Magnesium content after mixing [%]",
    "Mn": "Manganese content after mixing [%]",
    "Fe": "Iron content after mixing [%]",
    "Cr": "Chromium content after mixing [%]",
    "Ti": "Titanium content after mixing [%]",
    "Zr": "Zirconium content after mixing [%]",
    "V": "Vanadium content after mixing [%]",
    "Zn": "Zinc content after mixing [%]",

    # Properties: Mechanical
    "CSC": "Hot crack susceptibility coefficient",
    "YS(MPa)": "Yield strength (MPa)",
    "hardness(Vickers)": "Hardness (Vickers scale)",

    # Properties: Thermophysical
    "CTEvol(1/K)(20.0-300.0°C)": "Volumetric thermal expansion coefficient (1/K, 20-300°C)",
    "Density(g/cm3)": "Alloy density (g/cm³)",
    "Volume(m3/mol)": "System volume (m³/mol)",
    "El.conductivity(S/m)": "Electrical conductivity (S/m)",
    "El. resistivity(ohm m)": "Electrical resistivity (Ω·m)",
    "heat capacity(J/(mol K))": "Heat capacity (J/(mol·K))",
    "Therm.conductivity(W/(mK))": "Thermal conductivity (W/(m·K))",
    "Therm. diffusivity(m2/s)": "Thermal diffusivity (m²/s)",
    "Therm.resistivity(mK/W)": "Thermal resistivity (mK/W)",
    "Linear thermal expansion (1/K)(20.0-300.0°C)": "Linear thermal expansion coefficient (1/K, 20-300°C)",
    "Technical thermal expansion (1/K)(20.0-300.0°C)": "Technical linear thermal expansion coefficient (1/K, 20-300°C)",

    # Microstructure: general structure like this: 
    # "Vf_XYZ": "Volume fraction of phase XYZ",
    # "T_XYZ": "Solidification temperature of phase XYZ (°C)",
    # ... 
    # use lower function to dynamically create them
}

# For microstructure columns that change (like Vf_*, T_*), we automatically generate explanations:
def explain_micro_col(col):
    if col.startswith("Vf_"):
        return f"Volume fraction of phase {col[3:]}"
    elif col.startswith("T_"):
        return f"Solidification temperature of phase {col[2:]} (°C)"
    elif col.startswith("eut."):
        return f"Eutectic-related variable: {col}"
    elif col.startswith("delta_T"):
        return f"Solidification interval: {col}"
    else:
        return "Unknown microstructure column"

def generate_dim_reduced_files(input_path, output_pca_path=None, output_umap_path=None):
    """
    Reduziert einen Datensatz auf 2 Dimensionen mit PCA und UMAP und speichert die Ergebnisse als neue Dateien.
    Die Reihenfolge der Punkte bleibt erhalten.
    Args:
        input_path (str): Pfad zur Input-Datei
        output_pca_path (str): Pfad zur PCA-Ausgabedatei (optional, Standard: input_pca.txt im gleichen Verzeichnis)
        output_umap_path (str): Pfad zur UMAP-Ausgabedatei (optional, Standard: input_umap.txt im gleichen Verzeichnis)
    """
    df = pd.read_csv(input_path, sep='\t', encoding='latin1')
    X = df.values

    # PCA
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X)
    df_pca = pd.DataFrame(X_pca, columns=['PCA1', 'PCA2'])
    if output_pca_path is None:
        base, ext = os.path.splitext(input_path)
        output_pca_path = f"{base}-pca{ext}"
    df_pca.to_csv(output_pca_path, sep='\t', index=False)

    # UMAP
    reducer = umap.UMAP(n_components=2, random_state=42)
    X_umap = reducer.fit_transform(X)
    df_umap = pd.DataFrame(X_umap, columns=['UMAP1', 'UMAP2'])
    if output_umap_path is None:
        base, ext = os.path.splitext(input_path)
        output_umap_path = f"{base}-umap{ext}"
    df_umap.to_csv(output_umap_path, sep='\t', index=False)

    print(f"PCA und UMAP Dateien wurden erstellt: {output_pca_path}, {output_umap_path}")

def get_cluster_indices(base_name):
    """
    Liest die Cluster-Indizes aus einer Dictionary-Datei aus.
    
    Args:
        base_name (str): Der Basisname des Datensatzes (z.B. 'random_2d-500')
        
    Returns:
        numpy.ndarray: Array mit den Cluster-Indizes
    """
    from utils.cfg import data
    
    # Konstruiere den Dateinamen
    dict_filename = data(f"Dataset-{base_name}-dict.txt")
    
    # Lese die Datei und extrahiere die Indizes
    indices = []
    with open(dict_filename, 'r') as f:
        for line in f:
            # Teile die Zeile am Tab und nehme nur den ersten Teil (den Index)
            index = int(line.split('\t')[0])
            indices.append(index)
    
    return np.array(indices)

import os
import re
import os
import re

def get_available_cluster_sizes(algorithm):
    import os
    import re
    from utils.cfg import data

    results = []
    algorithm_path = data(algorithm)
    if not os.path.exists(algorithm_path):
        return []
    for dirname in os.listdir(algorithm_path):
        dirpath = os.path.join(algorithm_path, dirname)
        if not os.path.isdir(dirpath):
            continue
        dictfile = os.path.join(dirpath, 'dict.txt')
        if not os.path.exists(dictfile):
            continue
        if dirname.isdigit():
            results.append((f"{dirname} clusters", dirname))
        else:
            m = re.match(r'level_(\d+)_(\d+)', dirname)
            if m:
                level = m.group(1)
                size = m.group(2)
                results.append((f"Level {level}: {size} clusters", dirname))
    # Sort level first, then classic numerically
    def sortkey(t):
        v = t[1]
        if v.isdigit():
            return (0, int(v))
        elif v.startswith('level_'):
            parts = v.split('_')
            return (1, int(parts[1]), int(parts[2]))
        return (2, 0, 0)
    results.sort(key=sortkey)
    return results
def get_next_cluster_size(algorithm, current_size):
    sizes_and_labels = get_available_cluster_sizes_and_labels(algorithm)
    value_list = [val for lbl, val in sizes_and_labels]
    if not value_list:
        return None
    if current_size is None:
        return value_list[0]
    try:
        idx = value_list.index(current_size)
        if idx + 1 < len(value_list):
            return value_list[idx + 1]
        else:
            return value_list[idx]  # last
    except ValueError:
        # Not found, just return first
        return value_list[0]

def get_indices(full_filename):
    dict_file = os.path.join(data(full_filename), 'dict.txt')

    with open(dict_file, 'r') as f:
        indices = []
        for line in f:
            indices.append(int(line.strip().split('\t')[0]))

    return indices
