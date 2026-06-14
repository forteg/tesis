
# ============================================================
# IMPORTS
# ============================================================
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import grad as torch_grad
from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# 1. ACTIVACIONES
# ============================================================

def get_activation(name):
    return {
        "relu": F.relu,
        "leaky_relu": F.leaky_relu,
        "tanh": torch.tanh,
        "sigmoid": torch.sigmoid,
        "none": None,
    }[name]


# ============================================================
# 2. CROSSNET LAYER
# ============================================================

class Cross(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.w = nn.Parameter(torch.randn(dim))
        self.b = nn.Parameter(torch.zeros(dim))

    def forward(self, x0, x):
        dot = torch.sum(x * self.w, dim=1, keepdim=True)
        return x0 * dot + self.b + x


# ============================================================
# 3. GENERATOR UNIVERSAL + ADAPTATIVO
# ============================================================

class Generator(nn.Module):
    def __init__(self, base_dim=128, n_cross=1, activation="relu"):
        super().__init__()

        self.base_dim = base_dim
        self.activation = get_activation(activation)

        # Pesos universales
        self.fc_h1 = nn.Linear(base_dim, base_dim)
        self.cross = nn.ModuleList([Cross(base_dim) for _ in range(n_cross)])
        self.fc_h2 = nn.Linear(base_dim, base_dim)

        # Capas adaptativas
        self.fc_in = None
        self.fc_out = None

    def adapt(self, input_dim, output_dim=None):
        if output_dim is None:
            output_dim = input_dim
        self.fc_in = nn.Linear(input_dim, self.base_dim)
        self.fc_out = nn.Linear(self.base_dim, output_dim)

    def forward(self, x):
        h = self.activation(self.fc_in(x))
        h0 = h

        for c in self.cross:
            h = c(h0, h)

        h = self.activation(self.fc_h1(h))
        h = self.activation(self.fc_h2(h))

        return self.fc_out(h)

    def sample(self, n, feature_dim):
        z = torch.randn(n, feature_dim)
        return self.forward(z).detach()


# ============================================================
# 4. DISCRIMINATOR UNIVERSAL + ADAPTATIVO
# ============================================================

class Discriminator(nn.Module):
    def __init__(self, base_dim=128, n_cross=1, activation="leaky_relu"):
        super().__init__()

        self.base_dim = base_dim
        self.activation = get_activation(activation)

        self.fc_h1 = nn.Linear(base_dim, base_dim)
        self.cross = nn.ModuleList([Cross(base_dim) for _ in range(n_cross)])
        self.fc_h2 = nn.Linear(base_dim, base_dim)

        self.fc_in = None
        self.fc_out = nn.Linear(base_dim, 1)

    def adapt(self, input_dim):
        self.fc_in = nn.Linear(input_dim, self.base_dim)

    def forward(self, x):
        h = self.activation(self.fc_in(x))
        h0 = h

        for c in self.cross:
            h = c(h0, h)

        h = self.activation(self.fc_h1(h))
        h = self.activation(self.fc_h2(h))

        return self.fc_out(h)


# ============================================================
# 5. WGAN-GP UNIVERSAL
# ============================================================

class WGANGP:
    def __init__(self, base_dim=128, gp_weight=10, lr=1e-4):
        self.G = Generator(base_dim=base_dim)
        self.D = Discriminator(base_dim=base_dim)

        self.opt_G = torch.optim.Adam(self.G.parameters(), lr=lr, betas=(0.0, 0.9))
        self.opt_D = torch.optim.Adam(self.D.parameters(), lr=lr, betas=(0.0, 0.9))

        self.gp_weight = gp_weight
        self.lr = lr

    # --------------------------------------------------------
    def save(self, path="gan_checkpoint.pth"):
        torch.save({"G": self.G.state_dict(), "D": self.D.state_dict()}, path)
        print(f"✓ Pesos guardados en {path}")

    def load(self, path="gan_checkpoint.pth"):
        ckpt = torch.load(path, map_location="cpu")
        self.G.load_state_dict(ckpt["G"], strict=False)
        self.D.load_state_dict(ckpt["D"], strict=False)
        print(f"✓ Pesos cargados desde {path} (solo capas universales)")

    # --------------------------------------------------------
    def _gradient_penalty(self, real, fake):
        alpha = torch.rand(real.size(0), 1)
        interp = alpha * real + (1 - alpha) * fake
        interp.requires_grad_(True)

        pred = self.D(interp)

        grad = torch_grad(pred, interp, grad_outputs=torch.ones_like(pred),
                          create_graph=True)[0]

        grad_norm = grad.view(grad.size(0), -1).norm(2, dim=1)
        return ((grad_norm - 1) ** 2).mean()

    # --------------------------------------------------------
    def train_step(self, X_real, n_critic=3):
        bs = X_real.size(0)

        for _ in range(n_critic):
            self.opt_D.zero_grad()

            z = torch.randn(bs, X_real.size(1))
            fake = self.G(z).detach()

            d_real = self.D(X_real).mean()
            d_fake = self.D(fake).mean()
            gp = self._gradient_penalty(X_real, fake)

            loss_D = -(d_real - d_fake) + self.gp_weight * gp
            loss_D.backward()
            self.opt_D.step()

        self.opt_G.zero_grad()
        z = torch.randn(bs, X_real.size(1))
        fake = self.G(z)
        loss_G = -self.D(fake).mean()
        loss_G.backward()
        self.opt_G.step()

        return loss_D.item(), loss_G.item()

    # --------------------------------------------------------
    def fit(self, X, epochs=80, batch_size=64):
        X = torch.tensor(X, dtype=torch.float32)
        for ep in range(epochs):
            idx = torch.randperm(X.size(0))
            X = X[idx]
            for i in range(0, X.size(0), batch_size):
                self.train_step(X[i:i+batch_size])


# ============================================================
# 6. FUNCIONES PARA INFERENCIA 
# ============================================================

def freeze_universal(model):
    for name, p in model.named_parameters():
        if ("fc_in" in name) or ("fc_out" in name):
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)


def calibrate_adaptative_layers(gan, X_min, epochs=250, batch_size=64):
    gan.G.train()
    gan.D.train()

    params = []
    if gan.G.fc_in is not None:
        params += list(gan.G.fc_in.parameters())
    if gan.G.fc_out is not None:
        params += list(gan.G.fc_out.parameters())
    if gan.D.fc_in is not None:
        params += list(gan.D.fc_in.parameters())

    opt = torch.optim.Adam(params, lr=1e-4)

    X_min = torch.tensor(X_min, dtype=torch.float32)
    loader = DataLoader(X_min, batch_size=batch_size, shuffle=True)

    for ep in range(epochs):
        for batch in loader:
            opt.zero_grad()

            real = batch
            bs, fd = real.shape

            z = torch.randn(bs, fd)
            fake = gan.G(z)

            d_real = gan.D(real).mean()
            d_fake = gan.D(fake).mean()
            loss = -(d_real - d_fake)

            loss.backward()
            opt.step()


def simple_gan_oversample(X, y, gan, minority_class=1, seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)

    X = np.asarray(X)
    y = np.asarray(y)
    feature_dim = X.shape[1]

    X_min = X[y == minority_class]
    maj = len(X) - len(X_min)
    n_samples = max(maj - len(X_min), len(X_min))

    fake = gan.G.sample(n_samples, feature_dim).numpy()
    y_fake = np.full(n_samples, minority_class)

    X_bal = np.vstack([X, fake])
    y_bal = np.hstack([y, y_fake])

    return X_bal, y_bal


def gan_pipeline(X, y, minority_class=1, seed=42,
                 verbose=False, checkpoint_path="./gan_pretrained/gan_checkpoint.pth"):

    X = np.asarray(X)
    y = np.asarray(y)

    feature_dim = X.shape[1]

    gan = WGANGP(base_dim=128, lr=1e-4)
    gan.G.adapt(feature_dim)
    gan.D.adapt(feature_dim)

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(checkpoint_path)

    gan.load(checkpoint_path)

    freeze_universal(gan.G)
    freeze_universal(gan.D)

    X_min = X[y == minority_class]

    if verbose:
        print("→ Ajustando capas adaptativas al dataset…")

    calibrate_adaptative_layers(gan, X_min)

    if verbose:
        print("→ Generando muestras sintéticas…")

    return simple_gan_oversample(X, y, gan, minority_class, seed)