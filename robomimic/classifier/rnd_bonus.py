import os
import torch
import torch.nn as nn
import torch.nn.functional as F

class RNDBonus(nn.Module):
    def __init__(self,
                 obs_dim,
                 action_dim,
                 device,
                 hidden_dim=256,
                 num_layers=2,
                 lr=1e-4,
                 clamp_range=20):
        super(RNDBonus, self).__init__()
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.clamp_range = clamp_range
        self.device = device
        self.predictor = self.build_network().to(device)
        self.init_network(self.predictor, "xavier")
    
        self.target = self.build_network().to(device)
        self.init_network(self.target, "kaiming")
        for param in self.target.parameters():
            param.requires_grad = False
        self.target.eval()
        
        self.optimizer = torch.optim.Adam(self.predictor.parameters(), lr=lr)
        
    def build_network(self):
        layers = []
        layers.append(nn.Linear(self.obs_dim, self.hidden_dim))
        layers.append(nn.ReLU())
        for _ in range(self.num_layers):
            layers.append(nn.Linear(self.hidden_dim, self.hidden_dim))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(self.hidden_dim, self.hidden_dim))
        return nn.Sequential(*layers)
      
    def init_network(self, net, init_type="xavier"):
        if init_type == "xavier":
            for layer in net:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.zeros_(layer.bias)
        elif init_type == "kaiming":
            for layer in net:
                if isinstance(layer, nn.Linear):
                    nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
                    nn.init.zeros_(layer.bias)
        elif init_type == "normal":
            for layer in net:
                if isinstance(layer, nn.Linear):
                    nn.init.normal_(layer.weight)
                    nn.init.zeros_(layer.bias)
        else:
            raise ValueError(f"Invalid initialization type: {init_type}")
      
    def update(self, obs, action, label):
        with torch.no_grad():
            target_output = self.target(obs)
        predictor_output = self.predictor(obs)
        loss = F.mse_loss(predictor_output, target_output)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()
       
    def rewards(self, obs, action):
        with torch.no_grad():
            predictor_output = self.predictor(obs)
            target_output = self.target(obs)
            error = F.mse_loss(predictor_output, target_output, reduction='none').mean(dim=-1)
            return torch.clamp(error, -self.clamp_range, self.clamp_range)
        
    def save(self, path):
        dirname = os.path.dirname(path)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        torch.save(
            {
                "predictor_state_dict": self.predictor.state_dict(),
                "target_state_dict": self.target.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
            },
            path
        )

    def load(self, path, device, load_optimizer=True):
        checkpoint = torch.load(path, map_location=device)
        self.predictor.load_state_dict(checkpoint["predictor_state_dict"])
        self.target.load_state_dict(checkpoint["target_state_dict"])
        if load_optimizer:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        return checkpoint
