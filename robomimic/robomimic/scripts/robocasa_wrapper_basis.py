import numpy as np
from gymnasium import spaces

from robocasa_wrapper import PolicyEnvWrapper


class PolicyBasisEnvWrapper(PolicyEnvWrapper):
    """Residual RL in a PCA action basis: policy outputs basis coefficients z."""

    def __init__(
        self,
        env,
        checkpoint_path,
        config_path,
        num_env=1,
        basis_scale=0.1,
        lang="pick the banana from the counter and place it in the cabinet",
        videos_dir=None,
        n_basis=8,
        action_mag=20,
    ):
        self.n_basis = n_basis
        self.basis_scale = basis_scale
        self.basis_V = None
        self.action_mag = action_mag
        self._last_residual_ratio = None
        super().__init__(
            env=env,
            checkpoint_path=checkpoint_path,
            config_path=config_path,
            num_env=num_env,
            residual_scale=1.0,
            lang=lang,
            videos_dir=videos_dir,
        )
        self.action_space = spaces.Box(
            low=-action_mag * np.ones(n_basis),
            high=action_mag * np.ones(n_basis),
            dtype=np.float32,
        )

    def set_basis(self, V):
        V = np.asarray(V, dtype=np.float32)
        if V.shape[0] != self.ac_dim:
            raise ValueError(
                f"Basis feature dim {V.shape[0]} != action dim {self.ac_dim}"
            )
        self.basis_V = V

    def get_base_action_flat(self):
        if self.base_actions is None:
            return None
        return np.asarray(self.base_actions, dtype=np.float32)

    def _basis_to_residual(self, actions):
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim == 1:
            actions = actions[None, :]
        if self.basis_V is None:
            return np.zeros((actions.shape[0], self.ac_dim), dtype=np.float32)
        return actions @ self.basis_V.T

    @staticmethod
    def _residual_to_base_ratio(scaled_residual, base_action):
        scaled = scaled_residual.reshape(scaled_residual.shape[0], -1)
        base = base_action.reshape(base_action.shape[0], -1)
        return (np.linalg.norm(scaled, axis=1) / (np.linalg.norm(base, axis=1) + 1e-8)).mean()

    def _record_residual_ratio(self, base_action, residual):
        scaled = self.basis_scale * residual
        self._last_residual_ratio = self._residual_to_base_ratio(scaled, base_action)

    def _inject_residual_ratio(self, infos):
        ratio = self._last_residual_ratio
        if ratio is None:
            return infos
        for info in infos:
            info["residual_to_base_ratio"] = ratio
        return infos

    def step_async(self, actions):
        residual = self.basis_scale * self._basis_to_residual(actions)
        if self.base_actions is not None:
            self._record_residual_ratio(self.base_actions, residual)
        super().step_async(residual)

    def step_wait(self):
        obs, rewards, dones, infos = super().step_wait()
        return obs, rewards, dones, self._inject_residual_ratio(infos)
