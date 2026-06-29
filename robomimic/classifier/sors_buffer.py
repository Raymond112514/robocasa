from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Optional
import numpy as np
import random
import pickle
import os

@dataclass
class Trajectory:
    obs: np.ndarray  
    acts: np.ndarray 
    reward: float

    @property
    def T(self) -> int:
        return self.obs.shape[0]

class SORSBuffer:
    def __init__(
        self,
        gamma,
        capacity = 10000,
        seed = None,
    ):
        self.capacity = int(capacity)
        self.gamma = gamma
        self._rng = random.Random(seed)
        self._storage = []
        self._next_idx = 0 

    def __len__(self):
        return len(self._storage)

    def add_trajectory(self, obs, acts, reward):
        if len(self._storage) < self.capacity:
            self._storage.append(Trajectory(obs=np.asarray(obs), acts=np.asarray(acts), reward=reward))
        else:
            self._storage[self._next_idx] = Trajectory(obs=np.asarray(obs), acts=np.asarray(acts), reward=reward)
            self._next_idx = (self._next_idx + 1) % self.capacity
        return True
      
    def add(self, trajectory):
      obs = []
      acts = []
      rewards = []
      for transition in trajectory:
        obs.append(transition['obs'])
        acts.append(transition['action'])
        rewards.append(transition['reward'])
      discounted_reward = 0.0
      for r in reversed(rewards):
        discounted_reward = r + self.gamma * discounted_reward
      self.add_trajectory(obs, acts, discounted_reward)

    def sample(
        self,
        batch_size,
    ):
        n = len(self._storage)
        idx1 = self._rng.sample(range(n), batch_size)
        idx2 = self._rng.sample(range(n), batch_size)
        batch1 = [self._storage[i] for i in idx1]
        batch2 = [self._storage[i] for i in idx2]
        preferences = []
        for traj1, traj2 in zip(batch1, batch2):
            if traj1.reward > traj2.reward:
                preferences.append(0)
            elif traj2.reward > traj1.reward:
                preferences.append(1)
            else:
                preferences.append(-1)
        return batch1, batch2, np.array(preferences)
      
    def save(self, path):
        dirname = os.path.dirname(path)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        data = {
            'capacity': self.capacity,
            'gamma': self.gamma,
            'rng_state': self._rng.getstate(),
            'storage': self._storage,
            'next_idx': self._next_idx,
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)
    
    def load(self, path):
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.capacity = data['capacity']
        self.gamma = data.get('gamma', 0.99)
        self._storage = data['storage']
        self._next_idx = data['next_idx']
        self._rng.setstate(data['rng_state'])
