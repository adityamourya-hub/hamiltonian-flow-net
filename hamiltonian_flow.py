"""
HamiltonianFlowNet — canonical symplectic maps via learned generating functions.

Each layer is a discrete canonical transformation on R^{2n} phase space,
constructed so J^T Ω J = Ω holds exactly by the symmetry of the Hessian.
Composition of symplectic maps is symplectic, so depth is free.
"""

from __future__ import annotations
from typing import Literal, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_DEFAULT_DEPTH = 6   # empirical sweet spot for n_dof=7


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
        # empirically stable; not sure why 0.01 is better than 0.1
        self.stability_floor = nn.Parameter(torch.tensor(0.01))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.net(x)
        floor = F.softplus(self.stability_floor)
        stabiliser = floor * (x ** 2).sum(dim=-1, keepdim=True)
        return raw + stabiliser


class CouplingTransform(nn.Module):
    """One symplectic shear — either a momentum update p' = p + ∇_q S(q)
    or a position update q' = q + ∇_p S(p). The Jacobian's off-diagonal
    block is a Hessian (symmetric by Schwarz), so J^T Ω J = Ω for free."""

    def __init__(self, coupling_mode: Literal["momentum", "position"], n: int = 7) -> None:
        super().__init__()
        if coupling_mode not in ("momentum", "position"):
            raise ValueError(f"bad coupling_mode: {coupling_mode}")
        self.coupling_mode = coupling_mode
        self.potential = GeneratingFunction(n)

    def _gradient(self, inp: torch.Tensor) -> torch.Tensor:
        # gradient w.r.t. inp — this is ∂S/∂x, not a weight update
        inp = inp.requires_grad_(True)
        s_val = self.potential(inp)
        grad = torch.autograd.grad(
            outputs=s_val,
            inputs=inp,
            grad_outputs=torch.ones_like(s_val),
            create_graph=True,   # needed so backprop can see the Hessian
            retain_graph=True,
        )[0]
        return grad

    def forward(self, q: torch.Tensor, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.coupling_mode == "momentum":
            return q, p + self._gradient(q)
        else:
            return q + self._gradient(p), p

    def inverse(self, q: torch.Tensor, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # reverse order + subtract = exact time reversal, no approximation
        if self.coupling_mode == "momentum":
            return q, p - self._gradient(q)
        else:
            return q - self._gradient(p), p


class CanonicalFlowMap(nn.Module):
    """Full compositional symplectic map g = L_N ∘ … ∘ L_1, alternating
    momentum and position coupling transforms. Invertible by traversing
    in reverse and subtracting instead of adding."""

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


# concatenated map z=(q,p) → z'=(q',p') for Jacobian computation
def phase_space_map(model: CanonicalFlowMap, z: torch.Tensor) -> torch.Tensor:
    n = model.n_dof
    q, p = z[..., :n], z[..., n:]
    q_out, p_out = model(q, p)
    return torch.cat([q_out, p_out], dim=-1)
