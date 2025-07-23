#utils.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from collections import defaultdict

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


def convert_clustering_folder_structure(data_dir):
    ...

def get_available_clusterdata(data_dir):
    ...
    #scans the data dir for available folders (with subfolders) that contain files that have cluster_ in the name and gives them back ordered in a list depending on the int that are int he string!

def load_all_cluster_pyramids(base_path):
    all_data = {}
    method_names = [d for d in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, d))]
    for method in method_names:
        print(f"Loading method: {method}")
        folder = os.path.join(base_path, method)
        result = {}
        popout_path = os.path.join(folder, "popout_dict.parquet")
        parent_path = os.path.join(folder, "parent_dict.parquet")
        depth_path = os.path.join(folder, "depth_array.parquet")
        result['popout_df'] = pd.read_parquet(popout_path)
        result['parent_df'] = pd.read_parquet(parent_path)
        result['depth_array'] = pd.read_parquet(depth_path)['depth'].to_numpy()
 
        all_cluster_members = {}  # (level, rep_idx) -> list of indices
        level_reps = defaultdict(list)  # level -> list of rep indices

        for subfolder in os.listdir(folder):
            if subfolder.startswith("level_"):
                try:
                    parts = subfolder.split("_")
                    level = int(parts[1])
                except Exception:
                    continue
                dict_path = os.path.join(folder, subfolder, "dict.txt")
                if not os.path.exists(dict_path):
                    continue
                with open(dict_path, "r") as f:
                    for line in f:
                        rep_str, members_str = line.strip().split('\t')
                        rep = int(rep_str)
                        indices = [int(idx) for idx in members_str.split(',') if idx]
                        all_cluster_members[(level, rep)] = indices
                        level_reps[level].append(rep)

        # Prepare dicts 
        level_reps = {lvl: sorted(reps) for lvl, reps in level_reps.items()}
        result['all_cluster_members'] = all_cluster_members
        result['level_reps'] = level_reps

        # Here's the new bit:
        popout_df = result['popout_df']
        parent_df = result['parent_df']
        full_popout_dict = build_full_popout_dict(popout_df, parent_df, all_cluster_members)
        # Now decorate it:
        full_popout_dict = compute_all_descendant_members(full_popout_dict, all_cluster_members)
        result['full_popout_dict'] = full_popout_dict

        all_data[method] = result
    print("[INFO] Loaded", ', '.join(all_data.keys()))
    return all_data


def build_full_popout_dict(popout_df, parent_df, all_cluster_members):
    """
    Build the full_popout_dict for a method, then returns it.
    """
    # Build children/parent dicts
    children_per_node = {}
    for row in popout_df.itertuples(index=False):
        parent_key = (row.parent_level, row.parent_rep_idx)
        child_key = (row.child_level, row.child_rep_idx)
        children_per_node.setdefault(parent_key, []).append(child_key)
    parent_per_node = {}
    for row in parent_df.itertuples(index=False):
        child_key = (row.child_level, row.child_rep_idx)
        parent_key = (row.parent_level, row.parent_rep_idx)
        parent_per_node[child_key] = parent_key
    # Find roots (never appear as child)
    all_parents = set(children_per_node.keys())
    all_children = set(parent_per_node.keys())
    root_keys = list(all_parents - all_children)
    # Recursively fill
    full_popout_dict = {}
    def fill_node(level, rep_idx):
        key = (level, rep_idx)
        parent = parent_per_node.get(key, None)
        children = children_per_node.get(key, [])
        if not children:
            leaf_members = all_cluster_members.get(key, [])
            total_members = len(leaf_members)
        else:
            leaf_members = None
            total_members = 0
            for cl, cr in children:
                if (cl, cr) not in full_popout_dict:
                    fill_node(cl, cr)
                total_members += full_popout_dict[(cl, cr)]["total_members"]
        full_popout_dict[key] = {
            "parent": parent,
            "children": children,
            "leaf_members": leaf_members,
            "total_members": total_members
        }
    for (rl, rr) in root_keys:
        fill_node(rl, rr)
    return full_popout_dict
def compute_all_descendant_members(full_popout_dict, all_cluster_members):
    """
    For each (level, rep) key, compute the list of *all* descendant leaf member indices,
    including its own direct leaf_members if it is a leaf.
    Writes them into full_popout_dict[key]['all_descendant_members'].
    """
    memo = {}
    def get_descendants(key):
        if key in memo:
            return memo[key]
        children = full_popout_dict[key]["children"]
        result = set()
        if not children:
            # It's a leaf: leaf_members
            leafs = full_popout_dict[key]["leaf_members"]
            if leafs is None:
                # Defensive, fallback to all_cluster_members if missing
                leafs = all_cluster_members.get(key, [])
            result |= set(leafs)
        else:
            # Internal node: recursively gather all descendants
            for child_key in children:
                result |= set(get_descendants(child_key))
        memo[key] = result
        return result
    # Now, fill full_popout_dict for all nodes
    for key in full_popout_dict:
        leaves = get_descendants(key)
        full_popout_dict[key]['all_descendant_members'] = sorted(leaves)
    return full_popout_dict 
