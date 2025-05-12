import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import os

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
