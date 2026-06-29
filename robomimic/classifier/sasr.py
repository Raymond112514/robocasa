import math
import torch
import torch.nn as nn
from torch.distributions.beta import Beta
import os

class SASR(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        kde_bandwidth: float = 0.2,
        rff_dim: int = 500,
        kde_sample_burn_in: int = 0,
        retention_rate: float = 0.1,   # <-- add
        device: torch.device = torch.device("cpu"),
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.kde_bandwidth = float(kde_bandwidth)
        self.kde_sample_burn_in = int(kde_sample_burn_in)
        self.retention_rate = float(retention_rate)
        self.device = device if device is not None else torch.device("cpu")

        if self.kde_bandwidth <= 0:
            raise ValueError("kde_bandwidth must be > 0.")
        if not (0 < self.retention_rate <= 1):
            raise ValueError("retention_rate must be in (0, 1].")

        self.S_pool = None
        self.F_pool = None

        self.use_rff = (rff_dim is not None) and (int(rff_dim) > 0)
        if self.use_rff:
            M = int(rff_dim)
            W = torch.randn(M, self.obs_dim, device=self.device) / self.kde_bandwidth
            b = torch.rand(M, device=self.device) * (2.0 * math.pi)
            self.register_buffer("rff_W", W)
            self.register_buffer("rff_b", b)
            self._rff_norm = math.sqrt(2.0 / M)

        self.register_buffer("_global_step", torch.tensor(0, dtype=torch.long))

    def update(self, buffer, batch_size=1, n_epochs=1, **kwargs):
        self._global_step = torch.tensor(int(len(buffer)), dtype=torch.long, device=self.device)

        sasr_buf = getattr(buffer, "buffer", buffer)
        S_np, F_np = sasr_buf.export_pools()

        self.S_pool = torch.as_tensor(S_np, device=self.device, dtype=torch.float32) if S_np.size else None
        self.F_pool = torch.as_tensor(F_np, device=self.device, dtype=torch.float32) if F_np.size else None

        return {
            "sasr/S_size": float(0 if self.S_pool is None else self.S_pool.shape[0]),
            "sasr/F_size": float(0 if self.F_pool is None else self.F_pool.shape[0]),
            "sasr/global_step": float(int(self._global_step.item())),
        }

    @torch.no_grad()
    def rewards(self, obs: torch.Tensor, action=None, **kwargs) -> torch.Tensor:
        if obs.dim() != 2 or obs.shape[1] != self.obs_dim:
            raise ValueError(f"obs must be [B, {self.obs_dim}]")
        obs = obs.to(self.device)

        B = obs.shape[0]
        dS = self._kde(self.S_pool, obs) if self._pool_ready(self.S_pool) else torch.zeros(B, device=self.device)
        dF = self._kde(self.F_pool, obs) if self._pool_ready(self.F_pool) else torch.zeros(B, device=self.device)

        scale = float(int(self._global_step.item())) * self.retention_rate  # <-- match original
        alpha = (dS * scale + 1.0).clamp_min(1e-6)
        beta = (dF * scale + 1.0).clamp_min(1e-6)
        return Beta(alpha, beta).sample()

    def _pool_ready(self, pool) -> bool:
        return (pool is not None) and (pool.shape[0] > self.kde_sample_burn_in)  # <-- match original

    def _kde(self, pool: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        return self._kde_rff(pool, batch) if self.use_rff else self._kde_exact(pool, batch)

    def _kde_exact(self, pool: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        d2 = torch.sum((batch[:, None, :] - pool[None, :, :]) ** 2, dim=-1)
        h2 = self.kde_bandwidth ** 2
        C = (1.0 / ((2.0 * math.pi * h2) ** (self.obs_dim / 2.0)))
        return torch.sum(C * torch.exp(-d2 / (2.0 * h2)), dim=-1)

    def _kde_rff(self, pool: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        z_pool = self._rff_norm * torch.cos(pool @ self.rff_W.T + self.rff_b)
        z_batch = self._rff_norm * torch.cos(batch @ self.rff_W.T + self.rff_b)
        mu = torch.sum(z_pool, dim=0, keepdim=True)
        return torch.sum(z_batch * mu, dim=-1)

    def save(self, path):
        dirname = os.path.dirname(path)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.state_dict(),
                "S_pool": self.S_pool,
                "F_pool": self.F_pool,
                "obs_dim": self.obs_dim,
                "kde_bandwidth": self.kde_bandwidth,
                "kde_sample_burn_in": self.kde_sample_burn_in,
                "retention_rate": self.retention_rate,
                "use_rff": self.use_rff,
            },
            path
        )

    def load(self, path, device):
        checkpoint = torch.load(path, map_location=device)
        self.load_state_dict(checkpoint["model_state_dict"])
        self.S_pool = checkpoint.get("S_pool", None)
        self.F_pool = checkpoint.get("F_pool", None)
        return checkpoint
