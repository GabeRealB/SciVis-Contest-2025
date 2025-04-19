import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from sklearn.preprocessing import StandardScaler
import os
import joblib 


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class JointAutoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim=2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Linear(32, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return x_recon
    
    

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
    
def train_autoencoder_2d(
    data: np.ndarray,
    save_path: str,
    num_epochs=200,
    batch_size=256,
    patience=10,
    verbose=True,
    ModelClass=Autoencoder,
    latent_dim=2
):
    
    # Split
    n_samples = data.shape[0]
    n_val = int(0.1 * n_samples)
    n_train = n_samples - n_val
    indices = np.arange(n_samples)
    np.random.shuffle(indices)
    train_idx, val_idx = indices[:n_train], indices[n_train:]
    train_tensor = torch.from_numpy(data[train_idx])
    val_tensor = torch.from_numpy(data[val_idx])

    train_loader = DataLoader(train_tensor, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_tensor, batch_size=batch_size, shuffle=False)

    # Model
    input_dim = data.shape[1]
    model = ModelClass(input_dim, latent_dim).to(device)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Early stopping
    best_val_loss = np.inf
    epochs_no_improve = 0

    for epoch in range(num_epochs):
        # Train
        model.train()
        train_loss = 0.0
        for batch_x in train_loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            recon = model(batch_x)
            loss = loss_fn(recon, batch_x)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch_x.size(0)
        train_loss /= n_train

        # Validate
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_x in val_loader:
                batch_x = batch_x.to(device)
                recon = model(batch_x)
                loss = loss_fn(recon, batch_x)
                val_loss += loss.item() * batch_x.size(0)
        val_loss /= n_val

        if verbose:
            print(
                f"Epoch {epoch + 1}: Train Loss={train_loss:.6f}, Val Loss={val_loss:.6f}"
            )

        # Checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)
            epochs_no_improve = 0
            if verbose:
                print("  (New best model saved: {})".format(save_path))
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                if verbose:
                    print("Early stopping triggered.")
                break

    # Load best model before returning
    model.load_state_dict(torch.load(save_path))
    model.eval()
    return model


def get_category_scalers_models(category_dict,df):
    scalers={}
    latent_models={}
    for cname, ccols in category_dict.items():
        print(f"\n== Fitting 2D autoencoder for category: {cname} ==")
        save_path_model = f"best_autoencoder_{cname}.pt"
        save_path_scaler = f"scaler_{cname}.joblib"

        if not os.path.exists(save_path_model):
            data = df[ccols].dropna().values.astype(np.float32)
            data = data[~np.isnan(data).any(axis=1)]
            scaler = StandardScaler()
            data_scaled = scaler.fit_transform(data).astype(np.float32)
            scalers[cname] = scaler

            model = train_autoencoder_2d(data_scaled, save_path_model)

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