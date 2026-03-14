import torch
import torch.nn as nn
import torch.nn.functional as F

class GeneratingFunction(nn.Module):
    """Learned scalar S_θ : R^n → R, acts as the generating function
    for a canonical transformation. The softplus floor keeps S strictly
    convex near zero and prevents NaN in the Hessian."""

    def __init__(self, n: int = 7) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.stability_floor = nn.Parameter(torch.tensor(0.01))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.net(x)
        floor = F.softplus(self.stability_floor)
        stabiliser = floor * (x ** 2).sum(dim=-1, keepdim=True)
        return raw + stabiliser
