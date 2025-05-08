from .ml_models import Autoencoder
from utils.cfg import ML_MODEL_DIR
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import torch
import joblib
import re

def get_latent_dim(AE_to_use):
    # naive approach: assume last char(s) before 'D' is the latent dim 
    match = re.search(r'_(\d+)D$', AE_to_use)
    if match:
        return int(match.group(1))
    # For category AEs we always know dims=2, if its wrong we have to deal with an error
    return 2 

def get_reduced_dataset(df,method="PCA",columns=None,embedding_dimensions=2,AE_to_use=None):
    # if columns is none, then all data columns are reduced. If not, we try to only reduce the ones that are given. For AE this only gives a matched AE latent embedding, doesnt train a new one if not found!
    AE_Models_available = {
    "Inputs": "best_autoencoder_Inputs",
    "Chemistry": "best_autoencoder_Chemistry",
    "Microstructure": "best_autoencoder_Microstructure",
    "Properties": "best_autoencoder_Properties",
    "OUT_3D": "AE_ALL_3D",
    "OUT_8D": "AE_ALL_8D"
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if method=="PCA":
        #scale data and return pca data #TODO maybe as well as pca object for other stats
        df_sub = df[columns].copy().values 
        if method == "PCA":
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(df_sub)
            pca = PCA(n_components=embedding_dimensions)
            X_reduced = pca.fit_transform(X_scaled)
            return X_reduced
    


    if method =="AE":
        if AE_to_use!=None:
            assert AE_to_use in list(AE_Models_available.values()),"The specified AE is not available (yet?)"
        else:
            assert False, "Please specify a model name to use!"
        # Now we load the AE and reduce if dimension is lower than the embedding dimensions!
        model_path = ML_MODEL_DIR+"/" + AE_to_use + ".pt"
        scaler_path = ML_MODEL_DIR+"/scaler_" + AE_to_use + ".joblib"
        input_dim = len(columns)
        latent_dim = get_latent_dim(AE_to_use)
        print("Data input dimension", input_dim, "latent dim in AE", latent_dim, "wanted output dim", embedding_dimensions)
        model = Autoencoder(input_dim, latent_dim).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        scaler = joblib.load(scaler_path)

        # Scale the data
        df_sub = df[columns].copy().values
        X_scaled = scaler.transform(df_sub)

        # To torch
        X_tensor = torch.from_numpy(X_scaled).float().to(device)
        with torch.no_grad():
            latent = model.encoder(X_tensor).cpu().numpy()

        # If AE latent dim > embedding_dimensions, apply post-PCA, else just return
        if latent.shape[1] > embedding_dimensions:
            pca = PCA(n_components=embedding_dimensions)
            X_reduced = pca.fit_transform(latent)
        else:
            X_reduced = latent
        return X_reduced    
 
    
    elif method == "UMAP":
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(df_sub)
        reducer = umap.UMAP(n_components=embedding_dimensions, random_state=1337)
        X_reduced = reducer.fit_transform(X_scaled)
        return X_reduced
    else:
        assert False, "The method is not supported for dimension reduction"
        return None

 