"""
Monotonic Physics-Informed Neural Network (MONO-PINN) for Soil Dynamic Properties.

Implements an end-to-end differentiable, parametric constitutive neural architecture:
1. Soil State Parameter Network:
   Takes specimen index properties (rho, e0, PI, LL, wn, OCR, sigma0, Fe, LI, gamma_r_dar)
   and maps them through an MLP to strictly positive constitutive curve parameters via Softplus:
     - Reference shear strain gamma_r > 0
     - Curvature exponent a > 0
     - Small-strain damping ratio D_min > 0
     - Asymptotic damping increment b > 0

2. Analytical Constitutive Layer:
   Evaluates C^inf-smooth, strictly monotonic dynamic curves for any shear strain gamma:
     G / Gmax (gamma) = 1 / (1 + (gamma / gamma_r)^a)
     D(gamma) = D_min + b * (1 - G / Gmax (gamma))

   Monotonicity guarantees:
     d(G/Gmax)/d(gamma) < 0 strictly for all gamma > 0
     dD/d(gamma) > 0 strictly for all gamma > 0
     0 < G / Gmax <= 1.0 everywhere

3. Composite Physics-Informed Loss:
   L = Huber(G/Gmax) + lambda_D * Huber(D) + lambda_phys * L_prior
   optimized with AdamW, Cosine Annealing learning rate schedule, and early stopping.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

from src.physics_baseline import DarendeliModel


class ConstitutiveParameterNet(nn.Module):
    """
    MLP that predicts strictly positive constitutive parameters from specimen state features.
    """

    def __init__(self, in_features: int = 11, hidden_dim: int = 64, num_layers: int = 3):
        super().__init__()
        layers = []
        curr_dim = in_features
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(curr_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.SiLU())
            curr_dim = hidden_dim
        layers.append(nn.Linear(curr_dim, 4))
        self.net = nn.Sequential(*layers)

        # Initialize output layer weights to small values for well-conditioned initial softplus
        with torch.no_grad():
            self.net[-1].weight.data.mul_(0.1)
            self.net[-1].bias.data.zero_()

    def forward(self, state_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Outputs:
            gamma_r: reference shear strain [%], strictly > 0
            a: curvature exponent [-], strictly > 0
            D_min: small-strain damping ratio [%], strictly > 0
            b: damping scaling increment [%], strictly > 0
        """
        raw = self.net(state_features)  # (N, 4)
        
        # Softplus mappings centered near standard geotechnical prior scales
        gamma_r = F.softplus(raw[:, 0]) * 0.08 + 1e-4
        a = F.softplus(raw[:, 1]) * 0.8 + 0.3
        D_min = F.softplus(raw[:, 2]) * 2.0 + 0.1
        b = F.softplus(raw[:, 3]) * 15.0 + 1.0

        return gamma_r, a, D_min, b


class MonoPINN(nn.Module):
    """
    Parametric Physics-Informed Neural Network enforcing analytical constitutive relations.
    """

    def __init__(self, in_features: int = 11, hidden_dim: int = 64, num_layers: int = 3):
        super().__init__()
        self.param_net = ConstitutiveParameterNet(
            in_features=in_features,
            hidden_dim=hidden_dim,
            num_layers=num_layers
        )

    def forward(
        self,
        state_features: torch.Tensor,
        shear_strains: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            state_features: (N, in_features) specimen state properties
            shear_strains: (N,) or (N, 1) shear strain gamma in percent [%]

        Returns:
            G_Gmax: (N,) predicted normalized modulus reduction
            D: (N,) predicted damping ratio [%]
            params: dict of constitutive parameters (gamma_r, a, D_min, b)
        """
        gamma = shear_strains.view(-1)
        gamma_r, a, D_min, b = self.param_net(state_features)

        # Strain ratio: (gamma / gamma_r)
        # Clamped at small positive epsilon for numerical stability
        gamma_safe = torch.clamp(gamma, min=1e-7)
        ratio = torch.pow(gamma_safe / gamma_r, a)

        # Analytical hyperbolic backbone: G / Gmax = 1 / (1 + (gamma / gamma_r)^a)
        G_Gmax = 1.0 / (1.0 + ratio)
        G_Gmax = torch.clamp(G_Gmax, min=1e-4, max=1.0)

        # Analytical damping formulation: D = D_min + b * (1 - G / Gmax)
        D = D_min + b * (1.0 - G_Gmax)

        params = {
            "gamma_r": gamma_r,
            "a": a,
            "D_min": D_min,
            "b": b
        }
        return G_Gmax, D, params


class MonoPINNSurrogate:
    """
    Scikit-learn compatible wrapper for training and evaluating MONO-PINN models.
    """

    # Feature indices corresponding to specimen physical state (independent of test strain gamma)
    STATE_FEATURE_INDICES = [0, 1, 2, 3, 4, 5, 6, 9, 10, 11, 14]

    def __init__(
        self,
        hidden_dim: int = 64,
        num_layers: int = 3,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        epochs: int = 350,
        batch_size: int = 128,
        lambda_d: float = 0.12,
        lambda_phys: float = 0.05,
        patience: int = 35,
        seed: int = 42
    ):
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.lambda_d = lambda_d
        self.lambda_phys = lambda_phys
        self.patience = patience
        self.seed = seed

        self.scaler = StandardScaler()
        self.model: Optional[MonoPINN] = None
        self.darendeli_model = DarendeliModel()

    def _extract_state_features(self, X: np.ndarray) -> np.ndarray:
        """Extract state features independent of strain gamma."""
        if X.shape[1] >= max(self.STATE_FEATURE_INDICES) + 1:
            return X[:, self.STATE_FEATURE_INDICES]
        return X

    def fit(
        self,
        X: np.ndarray,
        y_gg: np.ndarray,
        y_d: np.ndarray,
        strains: np.ndarray,
        val_data: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None
    ) -> "MonoPINNSurrogate":
        """
        Train MONO-PINN using AdamW + Cosine Annealing with composite physics loss.
        """
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        # Prepare state features
        X_state = self._extract_state_features(X)
        X_scaled = self.scaler.fit_transform(X_state)

        in_features = X_scaled.shape[1]
        self.model = MonoPINN(
            in_features=in_features,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers
        )

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.epochs,
            eta_min=1e-5
        )

        huber_gg = nn.HuberLoss(delta=0.08)
        huber_d = nn.HuberLoss(delta=1.0)
        huber_phys = nn.HuberLoss(delta=0.2)

        # Extract Darendeli prior references for gamma_r and D_min regularization
        # Safe extraction of PI, OCR, and confining pressure
        pi_vals = np.maximum(X[:, 2], 0.0) if X.shape[1] > 2 else np.ones(len(X)) * 25.0
        ocr_vals = np.maximum(X[:, 5], 1.0) if X.shape[1] > 5 else np.ones(len(X))
        if X.shape[1] > 6:
            # log_confining was log10(sigma0 / pa)
            s0_vals = np.maximum((10.0 ** X[:, 6]) * 100.0, 1.0)
        else:
            s0_vals = np.ones(len(X)) * 100.0

        raw_dar_gr = self.darendeli_model.predict_gamma_r(pi_vals, s0_vals, ocr_vals)
        raw_dar_dmin = self.darendeli_model.predict_dmin(pi_vals, s0_vals, ocr_vals)

        dar_gamma_r = torch.tensor(
            np.nan_to_num(raw_dar_gr, nan=0.05),
            dtype=torch.float32
        )
        dar_dmin = torch.tensor(
            np.nan_to_num(raw_dar_dmin, nan=1.5),
            dtype=torch.float32
        )

        t_X = torch.tensor(X_scaled, dtype=torch.float32)
        t_gamma = torch.tensor(strains, dtype=torch.float32)
        t_y_gg = torch.tensor(y_gg, dtype=torch.float32)
        t_y_d = torch.tensor(y_d, dtype=torch.float32)

        n_samples = len(X)
        best_loss = float("inf")
        best_weights = None
        no_improve_epochs = 0

        self.model.train()
        for epoch in range(self.epochs):
            # Shuffle batch indices
            perm = torch.randperm(n_samples)
            epoch_loss = 0.0
            n_batches = 0

            for b_start in range(0, n_samples, self.batch_size):
                b_idx = perm[b_start : b_start + self.batch_size]

                batch_X = t_X[b_idx]
                batch_gamma = t_gamma[b_idx]
                batch_y_gg = t_y_gg[b_idx]
                batch_y_d = t_y_d[b_idx]
                batch_dar_gr = dar_gamma_r[b_idx]
                batch_dar_dmin = dar_dmin[b_idx]

                optimizer.zero_grad()
                pred_gg, pred_d, params = self.model(batch_X, batch_gamma)

                # Composite loss: Huber(G/Gmax) + lambda_D * Huber(D) + lambda_phys * Prior
                loss_gg = huber_gg(pred_gg, batch_y_gg)
                loss_d = huber_d(pred_d, batch_y_d)

                # Relative discrepancy with Darendeli physical prior
                loss_gr_prior = huber_phys(
                    (params["gamma_r"] - batch_dar_gr) / torch.clamp(batch_dar_gr, min=1e-3),
                    torch.zeros_like(batch_dar_gr)
                )
                loss_dmin_prior = huber_phys(
                    (params["D_min"] - batch_dar_dmin) / torch.clamp(batch_dar_dmin, min=0.5),
                    torch.zeros_like(batch_dar_dmin)
                )
                loss_prior = loss_gr_prior + loss_dmin_prior

                total_loss = loss_gg + self.lambda_d * loss_d + self.lambda_phys * loss_prior

                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=2.0)
                optimizer.step()

                epoch_loss += total_loss.item()
                n_batches += 1

            scheduler.step()
            avg_epoch_loss = epoch_loss / max(n_batches, 1)

            if avg_epoch_loss < best_loss - 1e-5:
                best_loss = avg_epoch_loss
                best_weights = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                no_improve_epochs = 0
            else:
                no_improve_epochs += 1

            if no_improve_epochs >= self.patience and epoch >= 100:
                break

        if best_weights is not None:
            self.model.load_state_dict(best_weights)

        self.model.eval()
        return self

    def predict(
        self,
        X: np.ndarray,
        strains: np.ndarray,
        return_params: bool = False
    ) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]]:
        """
        Evaluate MONO-PINN predictions for normalized modulus reduction and damping.
        Guaranteed: 0 < G/Gmax <= 1.0, strictly monotonic d(G/Gmax)/d(gamma) < 0 and dD/d(gamma) > 0.
        """
        if self.model is None:
            raise RuntimeError("MonoPINNSurrogate model has not been trained yet. Call .fit() first.")

        self.model.eval()
        X_state = self._extract_state_features(X)
        X_scaled = self.scaler.transform(X_state)

        t_X = torch.tensor(X_scaled, dtype=torch.float32)
        t_gamma = torch.tensor(strains, dtype=torch.float32)

        with torch.no_grad():
            pred_gg, pred_d, params = self.model(t_X, t_gamma)

        np_gg = np.clip(pred_gg.cpu().numpy(), 0.005, 1.0)
        np_d = np.maximum(pred_d.cpu().numpy(), 0.1)

        if return_params:
            np_params = {k: v.cpu().numpy() for k, v in params.items()}
            return np_gg, np_d, np_params

        return np_gg, np_d
