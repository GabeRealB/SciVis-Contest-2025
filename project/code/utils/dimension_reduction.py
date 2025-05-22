from .ml_models import Autoencoder
from utils.cfg import ML_MODEL_DIR, data, original_dataframe
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import torch
import joblib
import re
import pandas as pd

def get_latent_dim(AE_to_use):
    # naive approach: assume last char(s) before 'D' is the latent dim 
    match = re.search(r'_(\d+)D$', AE_to_use)
    if match:
        return int(match.group(1))
    # For category AEs we always know dims=2, if its wrong we have to deal with an error
    return 2 

def get_reduced_dataset(df, method="PCA", columns=None, embedding_dimensions=2, AE_to_use=None):
    """
    Gibt die vorberechneten 2D-Daten für PCA oder UMAP zurück (aus Datei),
    für Subsets werden die gewünschten Indizes extrahiert.
    """
    if method == "PCA":
        file_path = data('Dataset-pca.txt')
        reduced_df = pd.read_csv(file_path, sep='\t')
        arr = reduced_df.values
    elif method == "UMAP":
        file_path = data('Dataset-umap.txt')
        reduced_df = pd.read_csv(file_path, sep='\t')
        arr = reduced_df.values
    else:
        # Fallback: Original Verhalten für AE oder andere Methoden
        AE_Models_available = {
            "Inputs": "best_autoencoder_Inputs",
            "Chemistry": "best_autoencoder_Chemistry",
            "Microstructure": "best_autoencoder_Microstructure",
            "Properties": "best_autoencoder_Properties",
            "OUT_3D": "AE_ALL_3D",
            "OUT_8D": "AE_ALL_8D"
        }
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        df_sub = df[columns].copy().values
        if method == "AE":
            if AE_to_use is not None:
                assert AE_to_use in list(AE_Models_available.values()), "The specified AE is not available (yet?)"
            else:
                assert False, "Please specify a model name to use!"
            model_path = ML_MODEL_DIR+"/" + AE_to_use + ".pt"
            scaler_path = ML_MODEL_DIR+"/scaler_" + AE_to_use + ".joblib"
            input_dim = len(columns)
            latent_dim = get_latent_dim(AE_to_use)
            print("Data input dimension", input_dim, "latent dim in AE", latent_dim, "wanted output dim", embedding_dimensions)
            model = Autoencoder(input_dim, latent_dim).to(device)
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.eval()
            scaler = joblib.load(scaler_path)
            X_scaled = scaler.transform(df_sub)
            X_tensor = torch.from_numpy(X_scaled).float().to(device)
            with torch.no_grad():
                latent = model.encoder(X_tensor).cpu().numpy()
            if latent.shape[1] > embedding_dimensions:
                pca = PCA(n_components=embedding_dimensions)
                X_reduced = pca.fit_transform(latent)
            else:
                X_reduced = latent
            return X_reduced
        elif method == "UMAP":
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(df_sub)
            import umap
            reducer = umap.UMAP(n_components=embedding_dimensions, random_state=1337)
            X_reduced = reducer.fit_transform(X_scaled)
            return X_reduced
        else:
            assert False, "The method is not supported for dimension reduction"
        return None
    # Wenn df ein Subset ist, filtere die entsprechenden Zeilen
    if len(df) < len(arr):
        # Annahme: df ist ein Subset des Originaldatensatzes, Indizes stimmen überein
        indices = df.index.values
        arr = arr[indices]
    return arr

def get_reduced_dataset_cached(indices, method="PCA"):
    """
    Gibt die vorberechneten 2D-Daten für PCA oder UMAP zurück (aus Datei),
    für die angegebenen Indizes.
    
    Args:
        indices (numpy.ndarray): Array von Indizes für das original_dataframe
        method (str): Entweder "PCA" oder "UMAP"
        
    Returns:
        numpy.ndarray: Die reduzierten Daten für die angegebenen Indizes
    """
    if method == "PCA":
        file_path = data('Dataset-pca.txt')
    elif method == "UMAP":
        file_path = data('Dataset-umap.txt')
    else:
        raise ValueError("Method must be either 'PCA' or 'UMAP'")
    
    reduced_df = pd.read_csv(file_path, sep='\t')
    arr = reduced_df.values
    
    # Extrahiere die entsprechenden Zeilen aus den reduzierten Daten
    arr = arr[indices]
    
    return arr

 