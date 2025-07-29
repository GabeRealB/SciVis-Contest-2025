import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from sklearn.preprocessing import StandardScaler
import os
import joblib 
import csv
import matplotlib.pyplot as plt
import pandas as pd 

#this line is used to have the device set automatically upon import!
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    
# ----------- Model definitions ---------------

class ConditionalAutoencoder(nn.Module):
    def __init__(self, input_dim, output_dim, latent_dim=2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        out = self.decoder(z)
        return out
    
class Autoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim=2):
        super().__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(True),
            nn.Linear(128, 32),
            nn.ReLU(True),
            nn.Linear(32, latent_dim),
        )
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(True),
            nn.Linear(32, 128),
            nn.ReLU(True),
            nn.Linear(128, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return x_recon
    
class ImprovedAutoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim=8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(),
            nn.Linear(64, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(),
            nn.Linear(64, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, input_dim)
        )

    def forward(self, x):
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return x_recon
    
# ----------- training definitions ---------------
import torch
from torch.utils.data import DataLoader
import numpy as np
import os

def train_autoencoder_2d(
    data: np.ndarray,
    save_path: str,
    num_epochs=200,
    batch_size=256,
    patience=10,
    ModelClass=None,
    model_kwargs=None,
    latent_dim=2,
    device=None,
    optimizer_class=torch.optim.Adam,
    optimizer_kwargs=None,
    lr_scheduler_class=None,
    lr_scheduler_kwargs=None,
    criterion="mse",  # "mse", "mae", "huber", or list like [("mse", 0.7), ("mae", 0.3)]
    verbose=True,
    input_noise_std=0.0,  # >0 for denoising AE
    grad_clip=None,  # e.g. 1.0 for gradient clipping
    load_if_possible=True
):
    """Train an autoencoder with more flexibility."""

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model_kwargs is None:
        model_kwargs = dict()
    if optimizer_kwargs is None:
        optimizer_kwargs = dict()
    if ModelClass is None:
        raise ValueError("You must provide a ModelClass argument!")

    # Handle criterion: allow str, list of (str, weight), or callable
    def get_loss_fn(lossname):
        if lossname == "mse":
            return torch.nn.MSELoss()
        elif lossname == "mae" or lossname == "l1":
            return torch.nn.L1Loss()
        elif lossname == "huber":
            return torch.nn.SmoothL1Loss()
        else:
            raise ValueError(f"Unknown loss: {lossname}")
    if callable(criterion):
        def composite_loss(y_pred, y_true):
            return criterion(y_pred, y_true)
    elif isinstance(criterion, str):
        loss_fn = get_loss_fn(criterion)
        def composite_loss(y_pred, y_true):
            return loss_fn(y_pred, y_true)
    elif isinstance(criterion, list):
        loss_fns = [(get_loss_fn(name), weight) for name, weight in criterion]
        def composite_loss(y_pred, y_true):
            return sum(w * f(y_pred, y_true) for f, w in loss_fns)
    else:
        raise ValueError(f"Unknown criterion: {criterion}")

    n_samples = data.shape[0]
    n_val = int(0.1 * n_samples)
    n_train = n_samples - n_val
    indices = np.arange(n_samples)
    np.random.shuffle(indices)
    train_idx, val_idx = indices[:n_train], indices[n_train:]
    train_tensor = torch.from_numpy(data[train_idx]).float()
    val_tensor = torch.from_numpy(data[val_idx]).float()

    train_loader = DataLoader(train_tensor, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_tensor, batch_size=batch_size, shuffle=False)

    input_dim = data.shape[1]
    model = ModelClass(input_dim, latent_dim, **model_kwargs).to(device)
    lr = optimizer_kwargs.pop("lr", 1e-3)
    optimizer = optimizer_class(model.parameters(), lr=lr, **optimizer_kwargs)
    if lr_scheduler_class is not None:
        if lr_scheduler_kwargs is None:
            lr_scheduler_kwargs = {}
        lr_scheduler = lr_scheduler_class(optimizer, **lr_scheduler_kwargs)
    else:
        lr_scheduler = None

    best_val_loss = float("inf")
    epochs_no_improve = 0

    train_losses, val_losses = [], []
    if not(load_if_possible and os.path.exists(save_path)):

        for epoch in range(num_epochs):
            model.train()
            train_loss = 0.0
            for batch_x in train_loader:
                batch_x = batch_x.to(device)
                if input_noise_std > 0:
                    noise = torch.randn_like(batch_x) * input_noise_std
                    batch_x_noisy = batch_x + noise
                else:
                    batch_x_noisy = batch_x
                optimizer.zero_grad()
                recon = model(batch_x_noisy)
                loss = composite_loss(recon, batch_x)
                loss.backward()
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                train_loss += loss.item() * batch_x.size(0)
            train_loss /= n_train

            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch_x in val_loader:
                    batch_x = batch_x.to(device)
                    recon = model(batch_x)
                    loss = composite_loss(recon, batch_x)
                    val_loss += loss.item() * batch_x.size(0)
            val_loss /= n_val

            train_losses.append(train_loss)
            val_losses.append(val_loss)

            if verbose:
                print(f"Epoch {epoch+1}: Train Loss={train_loss:.6f}, Val Loss={val_loss:.6f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), save_path)
                epochs_no_improve = 0
                if verbose:
                    print(f"   (New best model saved: {save_path})")
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    if verbose:
                        print("Early stopping triggered.")
                    break
            
            if lr_scheduler is not None:
                lr_scheduler.step(val_loss if "plateau" in lr_scheduler_class.__name__.lower() else None)

    model.load_state_dict(torch.load(save_path))
    model.eval()
    return model, (train_losses, val_losses)



def train_conditional_autoencoder(
    X,
    Y,
    save_path,
    num_epochs=200,
    batch_size=256,
    patience=10,
    latent_dim=2,
    verbose=True,
    load_if_possible=True
):
    n_samples = X.shape[0]
    n_val = int(0.1 * n_samples)
    n_train = n_samples - n_val
    indices = np.arange(n_samples)
    np.random.shuffle(indices)
    train_idx, val_idx = indices[:n_train], indices[n_train:]
    X_train = X[train_idx]
    Y_train = Y[train_idx]
    X_val = X[val_idx]
    Y_val = Y[val_idx]

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(Y_train))
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(Y_val))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    input_dim = X.shape[1]
    output_dim = Y.shape[1]
    model = ConditionalAutoencoder(input_dim, output_dim, latent_dim).to(device)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_val_loss = np.inf
    epochs_no_improve = 0
    if not(load_if_possible and os.path.exists(save_path)):
        #train
        for epoch in range(num_epochs):
            model.train()
            train_loss = 0.0
            for bx, by in train_loader:
                bx, by = bx.float().to(device), by.float().to(device)
                optimizer.zero_grad()
                out = model(bx)
                loss = loss_fn(out, by)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * bx.size(0)
            train_loss /= n_train

            # Validation
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for bx, by in val_loader:
                    bx, by = bx.float().to(device), by.float().to(device)
                    out = model(bx)
                    loss = loss_fn(out, by)
                    val_loss += loss.item() * bx.size(0)
            val_loss /= n_val

            if verbose:
                print(
                    f"Epoch {epoch + 1}: Train Loss={train_loss:.6f}, Val Loss={val_loss:.6f}"
                )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), save_path)
                epochs_no_improve = 0
                if verbose:
                    print(f"  (New best model saved: {save_path})")
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    if verbose:
                        print("Early stopping triggered.")
                    break

    model.load_state_dict(torch.load(save_path))
    model.eval()
    return model

# Calculation/Fetching Method for categoral Autoencoders

def get_category_scalers_models(category_dict,df,save_folder):
    scalers={}
    latent_models={}
    for cname, ccols in category_dict.items():
        print(f"\n== Fitting 2D autoencoder for category: {cname} ==")
        save_path_model = f"{save_folder}/best_autoencoder_{cname}.pt"
        save_path_scaler = f"{save_folder}/scaler_{cname}.joblib"

        if not os.path.exists(save_path_model):
            data = df[ccols].dropna().values.astype(np.float32)
            data = data[~np.isnan(data).any(axis=1)]
            scaler = StandardScaler()
            data_scaled = scaler.fit_transform(data).astype(np.float32)
            scalers[cname] = scaler

            model,(train_losses, val_losses) = train_autoencoder_2d(data_scaled, save_path=save_path_model,ModelClass=Autoencoder)
            losses_path = os.path.join(os.path.dirname(save_path_model), f"losses_{cname}.csv")
            with open(losses_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["epoch", "train_loss", "val_loss"])
                for i, (tr, va) in enumerate(zip(train_losses, val_losses)):
                    writer.writerow([i+1, tr, va])

            
            # Plot losses and save
            plt.figure()
            plt.plot(train_losses, label="Train loss")
            plt.plot(val_losses, label="Validation loss")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.title(f"Loss curves: {cname}")
            plt.legend()
            plt.tight_layout()
            plot_path = os.path.join(os.path.dirname(save_path_model), f"losses_{cname}.png")
            plt.savefig(plot_path, format="png", dpi=300)
            plt.close()

            torch.save(model.state_dict(), save_path_model)  # save weights only
            joblib.dump(scaler, save_path_scaler)

            print(f"Saved best model for {cname} at {save_path_model}")
            print(f"Saved scaler for {cname} at {save_path_scaler}")
            latent_models[cname] = model
            scalers[cname] = scaler
        else:
            try:
                # Re-instantiate the model class, then load weights
                model = Autoencoder(df[ccols].shape[1], 2).to(device)
                model.load_state_dict(torch.load(save_path_model))
                model.eval()
                scaler = joblib.load(save_path_scaler)
                latent_models[cname] = model
                scalers[cname] = scaler
                print("Loaded best model and scaler")
            except Exception as e:
                print(f"Error loading model or scaler for {cname}: {e}")
                latent_models[cname] = None
                scalers[cname] = None
    return latent_models, scalers


def save_latent_embeddings(model, scaler, data, index, out_path, prefix="AE"):
    """
    Saves latent embedding positions for the given data using the provided model.
    """
    data_scaled = scaler.transform(data).astype(np.float32)
    input_tensor = torch.from_numpy(data_scaled).to(model.encoder[0].weight.device)
    with torch.no_grad():
        latent = model.encoder(input_tensor).cpu().numpy()
    columns = [f"{prefix}_latent_{i+1}" for i in range(latent.shape[1])]
    df_latent = pd.DataFrame(latent, columns=columns, index=index)
    df_latent.to_csv(out_path, index_label="index")
    print(f"Saved latent embeddings to: {out_path}")
    return df_latent
		