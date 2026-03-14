from typing import Literal, Tuple
import torch
import torch.nn as nn
from sympflow.core.coupling import CouplingTransform

_DEFAULT_DEPTH = 6

class CanonicalFlowMap(nn.Module):
    """Full compositional symplectic map g = L_N ∘ … ∘ L_1, alternating
    momentum and position coupling transforms."""

    def __init__(self, n_dof: int = 7, depth: int = _DEFAULT_DEPTH) -> None:
        super().__init__()
        self.n_dof = n_dof
        self.depth = depth
        layers = []
        for i in range(depth):
            mode: Literal["momentum", "position"] = "momentum" if i % 2 == 0 else "position"
            layers.append(CouplingTransform(mode, n_dof))
        self.layers = nn.ModuleList(layers)

    def forward(self, q: torch.Tensor, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        for layer in self.layers:
            q, p = layer(q, p)
        return q, p

    def inverse(self, q: torch.Tensor, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        for layer in reversed(self.layers):
            q, p = layer.inverse(q, p)
        return q, p

def phase_space_map(model: CanonicalFlowMap, z: torch.Tensor) -> torch.Tensor:
    n = model.n_dof
    q, p = z[..., :n], z[..., n:]
    q_out, p_out = model(q, p)
    return torch.cat([q_out, p_out], dim=-1)
