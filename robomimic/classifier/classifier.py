import torch
import torch.nn as nn
import torch.nn.functional as F
import os


class Classifier(nn.Module):
    def __init__(
        self,
        obs_dim,
        action_dim,
        hidden_dim=256,
        num_layers=2,
        lr=1e-4,
        classifier_type="default",
    ):
        super(Classifier, self).__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.classifier_type = classifier_type
        print(f"Classifier type: {classifier_type}")
        assert classifier_type in [
            "default",
            "gail",
            "half",
            "prob",
            "log_prob",
            "exp_logit",
            "quotient",
        ]

        self.net = nn.ModuleList()
        self.net.append(nn.Linear(obs_dim + action_dim, hidden_dim))
        self.net.append(nn.ReLU())
        for _ in range(num_layers):
            self.net.append(nn.Linear(hidden_dim, hidden_dim))
            self.net.append(nn.ReLU())
        self.net.append(nn.Linear(hidden_dim, 1))
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)

    def forward(self, obs, action):
        x = torch.cat([obs, action], dim=1)
        for layer in self.net:
            x = layer(x)
        return x

    def update(self, obs, action, label):
        logits = self.forward(obs, action).squeeze(-1)
        labels = label.float()
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def loss(self, obs, action, label):
        self.eval()
        logits = self.forward(obs, action).squeeze(-1)
        labels = label.float()
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        self.train()
        return loss

    def rewards(self, obs, action):
        logits = self.forward(obs, action).squeeze(-1)
        logits = torch.clamp(logits, -20, 20)
        if self.classifier_type == "log_prob":
            logits = -F.softplus(-logits)
            return logits
        elif self.classifier_type == "gail":
            # print(f"Using gail reward")
            return F.softplus(logits)
        elif self.classifier_type == "prob":
            logits = torch.sigmoid(logits)
            return torch.clamp(logits, -20, 20)
        elif self.classifier_type == "quotient":
            logits = torch.sigmoid(logits)
            return torch.clamp(logits / (1 - logits + 1e-6), -20, 20)
        elif self.classifier_type == "half":
            p = torch.sigmoid(logits)
            return torch.clamp(-torch.log(1 - p + 1e-6), -20, 20)
        else:
            return logits

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "obs_dim": self.obs_dim,
                "action_dim": self.action_dim,
                "hidden_dim": self.hidden_dim,
                "num_layers": self.num_layers,
                "classifier_type": self.classifier_type,
            },
            path,
        )

    # def load(self, path, device, load_optimizer=True):
    #     checkpoint = torch.load(path, map_location=device)
    #     self.load_state_dict(checkpoint["model_state_dict"])
    #     self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    #     return checkpoint
