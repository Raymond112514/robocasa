import numpy as np


class LabelBuffer:
    def __init__(self, obs_dim=1024, act_dim=28, action_horizon=4, max_size=1000000):
        self.max_size = max_size
        self.obs = np.zeros((max_size, obs_dim))
        self.action = np.zeros((max_size, act_dim))
        self.label = np.zeros((max_size))
        self.val_obs = np.zeros((max_size, obs_dim))
        self.val_action = np.zeros((max_size, act_dim))
        self.val_label = np.zeros((max_size))
        self.size = 0
        self.val_size = 0
        self.action_horizon = action_horizon

    def add(self, obs, action, result):
        self.obs[self.size] = obs
        self.action[self.size] = action
        self.label[self.size] = result
        self.size += 1
        if self.size >= self.max_size:
            self.size = 0

    def add_val(self, obs, action, result):
        self.val_obs[self.val_size] = obs
        self.val_action[self.val_size] = action
        self.val_label[self.val_size] = result
        self.val_size += 1
        if self.val_size >= self.max_size:
            self.val_size = 0

    def __len__(self):
        return self.size

    def sample(self, batch_size):
        if self.size == 0:
            raise ValueError("Cannot sample from an empty buffer.")

        labels = self.label[: self.size].astype(np.int64)
        idx1 = np.where(labels == 1)[0]
        idx0 = np.where(labels == 0)[0]

        # Desired balanced split
        n1_desired = batch_size // 2
        n0_desired = batch_size - n1_desired

        n1 = min(n1_desired, len(idx1))
        n0 = min(n0_desired, len(idx0))

        chosen = []

        # Sample from class 1
        if n1 > 0:
            chosen.append(np.random.choice(idx1, size=n1, replace=False))

        # Sample from class 0
        if n0 > 0:
            chosen.append(np.random.choice(idx0, size=n0, replace=False))

        chosen = np.concatenate(chosen) if chosen else np.array([], dtype=np.int64)

        # Fill remaining slots from the other class if needed
        remaining = batch_size - chosen.size
        if remaining > 0:
            used = np.zeros(self.size, dtype=bool)
            used[chosen] = True

            remaining_idx1 = (
                idx1[~used[idx1]] if len(idx1) > 0 else np.array([], dtype=np.int64)
            )
            remaining_idx0 = (
                idx0[~used[idx0]] if len(idx0) > 0 else np.array([], dtype=np.int64)
            )

            fill_pool = np.concatenate([remaining_idx1, remaining_idx0])

            # If not enough unique samples, sample with replacement
            replace = remaining > fill_pool.size
            fill = np.random.choice(fill_pool, size=remaining, replace=replace)

            chosen = np.concatenate([chosen, fill])

        # Final shuffle so classes are mixed
        np.random.shuffle(chosen)

        return self.obs[chosen], self.action[chosen], self.label[chosen]
