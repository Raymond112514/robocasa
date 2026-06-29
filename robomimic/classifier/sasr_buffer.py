import os
import numpy as np
import torch

class SASRBuffer:
    def __init__(self, obs_dim: int, act_dim: int, retention_rate: float = 0.1, max_size: int = 10000000):
        if not (0 < retention_rate <= 1):
            raise ValueError("retention_rate must be in (0, 1].")
        self.obs_dim = int(obs_dim)
        self.retention_rate = float(retention_rate)
        self.max_size = int(max_size)
        self.S_obs = np.zeros((self.max_size, self.obs_dim), dtype=np.float32)
        self.F_obs = np.zeros((self.max_size, self.obs_dim), dtype=np.float32)
        self.S_size = 0
        self.F_size = 0

    def __len__(self):
        return self.S_size + self.F_size

    def add(self, trajectory, is_success: int):
        if trajectory is None or len(trajectory) == 0:
            return
        retention_interval = int(1 / self.retention_rate) + 1
        if retention_interval >= len(trajectory):
            return
        traj_sub = trajectory[::retention_interval]
        is_success = int(is_success)
        if is_success == 1:
            for step in traj_sub:
                obs = np.asarray(step["obs"], dtype=np.float32).reshape(-1)
                if obs.shape[0] != self.obs_dim:
                    raise ValueError(f"obs dim mismatch: got {obs.shape[0]} expected {self.obs_dim}")
                self.S_obs[self.S_size] = obs
                self.S_size += 1
                if self.S_size >= self.max_size:
                    self.S_size = 0  
        else:
            for step in traj_sub:
                obs = np.asarray(step["obs"], dtype=np.float32).reshape(-1)
                if obs.shape[0] != self.obs_dim:
                    raise ValueError(f"obs dim mismatch: got {obs.shape[0]} expected {self.obs_dim}")
                self.F_obs[self.F_size] = obs
                self.F_size += 1
                if self.F_size >= self.max_size:
                    self.F_size = 0  

    def export_pools(self):
        return self.S_obs[: self.S_size].copy(), self.F_obs[: self.F_size].copy()

    def save(self, path: str):
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        np.savez_compressed(
            path,
            S_obs=self.S_obs[: self.S_size],
            F_obs=self.F_obs[: self.F_size],
            S_size=self.S_size,
            F_size=self.F_size,
            obs_dim=self.obs_dim,
            max_size=self.max_size,
            retention_rate=self.retention_rate,
        )

    def load(self, path: str):
        data = np.load(path, allow_pickle=True)
        self.S_size = int(data["S_size"])
        self.F_size = int(data["F_size"])
        if self.S_size > self.max_size or self.F_size > self.max_size:
            raise ValueError("Checkpoint larger than current max_size.")
        self.S_obs[: self.S_size] = data["S_obs"].astype(np.float32)
        self.F_obs[: self.F_size] = data["F_obs"].astype(np.float32)
        return len(self)
