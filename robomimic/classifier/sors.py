import torch
import torch.nn as nn
import torch.nn.functional as F

class SORS(nn.Module):
    def __init__(self,
                 obs_dim,
                 action_dim,
                 device,
                 hidden_dim=256,
                 num_layers=2,
                 lr=1e-4,
                 clamp_range=20):
        super(SORS, self).__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.device = device
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.clamp_range = clamp_range
        self.net = nn.ModuleList()
        self.net.append(nn.Linear(obs_dim + action_dim, hidden_dim))
        self.net.append(nn.ReLU())
        for _ in range(num_layers):
            self.net.append(nn.Linear(hidden_dim, hidden_dim))
            self.net.append(nn.ReLU())
        self.net.append(nn.Linear(hidden_dim, 1))
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)

    def forward(self, obs, action):
        x = torch.cat([obs, action], dim=1).to(self.device)
        for layer in self.net:
            x = layer(x)
        return x
      
    def trajectory_reward(self, trajectory):
        obs = torch.FloatTensor(trajectory.obs).unsqueeze(0).to(self.device)
        acts = torch.FloatTensor(trajectory.acts).unsqueeze(0).to(self.device)
        with torch.no_grad():
            reward = self.forward(obs, acts)
        return reward.item()
      
    def update(self, batch1, batch2, preferences):
        valid_traj1 = []
        valid_traj2 = []
        valid_prefs = []
        
        for traj1, traj2, pref in zip(batch1, batch2, preferences):
            if pref == -1:
                continue
            valid_traj1.append(traj1)
            valid_traj2.append(traj2)
            valid_prefs.append(pref)
        
        if len(valid_prefs) == 0:
            return 0.0
        
        R1_list = []
        R2_list = []
        
        for traj1, traj2 in zip(valid_traj1, valid_traj2):
            obs1 = torch.FloatTensor(traj1.obs)
            acts1 = torch.FloatTensor(traj1.acts)
            obs2 = torch.FloatTensor(traj2.obs)
            acts2 = torch.FloatTensor(traj2.acts)
            
            step_rewards1 = self.forward(obs1, acts1).squeeze(-1)
            step_rewards2 = self.forward(obs2, acts2).squeeze(-1)
            
            R1 = step_rewards1.sum()
            R2 = step_rewards2.sum()
            
            R1_list.append(R1)
            R2_list.append(R2)
        
        R1_tensor = torch.stack(R1_list)
        R2_tensor = torch.stack(R2_list)
        prefs_tensor = torch.FloatTensor(valid_prefs).to(self.device)

        logits = R1_tensor - R2_tensor
        targets = 1.0 - prefs_tensor
        loss = F.binary_cross_entropy_with_logits(logits, targets)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
      
    #def update(self, buffer, batch_size, n_epochs):
    #    total_loss = 0
    #    for _ in range(n_epochs):
    #        batch1, batch2, preferences = buffer.sample(batch_size)
    #        loss = self.update_batch(batch1, batch2, preferences)
    #        total_loss += loss
    #    return total_loss / n_epochs

    def rewards(self, obs, action):
        rewards = self.forward(obs, action).squeeze(-1)
        rewards = torch.clamp(rewards, -self.clamp_range, self.clamp_range)
        return rewards

    def save(self, path):
        import os
        dirname = os.path.dirname(path)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'obs_dim': self.obs_dim,
            'action_dim': self.action_dim,
            'hidden_dim': self.hidden_dim,
            'num_layers': self.num_layers,
            'lr': self.optimizer.param_groups[0]['lr'],
            'clamp_range': self.clamp_range,
            'device': str(self.device),
        }
        torch.save(checkpoint, path)

    def load(self, path, device):
        checkpoint = torch.load(path, map_location=device)
        self.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
