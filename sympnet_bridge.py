"""
Project Omega — Gradient-based Symplectic Neural Network (G-SympNet)

A mathematically rigorous implementation of symplectic diffeomorphism layers
for invariant field dynamics on a 2n-dimensional phase space (n=7, dim=14).

Every forward map g: Z → P satisfies  J_g^T Ω J_g = Ω  by construction,
guaranteeing Liouville phase-space volume conservation and preventing
geometric hallucinations.

Classes
-------
ScalarPotential : nn.Module
    Learnable scalar function  S_θ : R^n → R  with numerical stability floor.
SympNetLayer : nn.Module
    Single symplectic affine coupling layer (momentum or position update).
SympNetBridge : nn.Module
    Full compositional symplectic map built from alternating layers.
"""

from __future__ import annotations

from typing import Literal, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# §2.1 — Scalar Potential  S_θ : R^n → R
# ---------------------------------------------------------------------------

class ScalarPotential(nn.Module):
    """Learnable scalar potential with a softplus stability floor (§3.2).

    Architecture
    ------------
    MLP:  n → 64 → 64 → 1   with Tanh activations (C∞ smooth).

    Stability floor
    ---------------
    output += softplus(floor_param) · Σ(x²)

    This prevents singularities when metric tensor fluctuations drive
    the squared-input sums toward zero.
    """

    def __init__(self, n: int = 7) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        # Learned, strictly-positive floor parameter (§3.2)
        self.floor_param = nn.Parameter(torch.tensor(0.01))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute S_θ(x) ∈ R  for each sample in the batch.

        Parameters
        ----------
        x : Tensor of shape (batch, n)

        Returns
        -------
        Tensor of shape (batch, 1)
        """
        raw = self.net(x)                                    # (B, 1)
        floor = F.softplus(self.floor_param)                 # scalar > 0
        stabiliser = floor * (x ** 2).sum(dim=-1, keepdim=True)  # (B, 1)
        return raw + stabiliser


# ---------------------------------------------------------------------------
# §2.2 / §2.3 — Symplectic Coupling Layer
# ---------------------------------------------------------------------------

class SympNetLayer(nn.Module):
    """A single symplectic affine coupling layer.

    - **momentum** update (§2.2):  (q, p) ↦ (q,  p + ∇_q S(q))
    - **position** update (§2.3):  (q, p) ↦ (q + ∇_p S(p),  p)

    The Jacobian of each variant has the symplectic shear structure
    whose off-diagonal block is a symmetric Hessian, therefore
    J^T Ω J = Ω  by construction.

    Exact inverse (§3.3) subtracts the gradient instead of adding it.
    """

    def __init__(
        self,
        layer_type: Literal["momentum", "position"],
        n: int = 7,
    ) -> None:
        super().__init__()
        if layer_type not in ("momentum", "position"):
            raise ValueError(f"layer_type must be 'momentum' or 'position', got '{layer_type}'")
        self.layer_type = layer_type
        self.potential = ScalarPotential(n)

    # ---- helpers -----------------------------------------------------------

    def _gradient(self, inp: torch.Tensor) -> torch.Tensor:
        """Compute ∇ S_θ(inp) with graph creation enabled (§3.1).

        Uses ``torch.autograd.grad`` with ``create_graph=True`` so that
        higher-order (Hessian) information is tracked for back-propagation.
        """
        inp = inp.requires_grad_(True)
        s = self.potential(inp)               # (B, 1)
        grad = torch.autograd.grad(
            outputs=s,
            inputs=inp,
            grad_outputs=torch.ones_like(s),
            create_graph=True,                # §3.1 — critical
            retain_graph=True,
        )[0]                                  # (B, n)
        return grad

    # ---- forward / inverse -------------------------------------------------

    def forward(self, q: torch.Tensor, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Symplectic forward map."""
        if self.layer_type == "momentum":
            # p' = p + ∇_q S(q)
            return q, p + self._gradient(q)
        else:
            # q' = q + ∇_p S(p)
            return q + self._gradient(p), p

    def inverse(self, q: torch.Tensor, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact time-reversal (§3.3): subtract instead of add."""
        if self.layer_type == "momentum":
            return q, p - self._gradient(q)
        else:
            return q - self._gradient(p), p


# ---------------------------------------------------------------------------
# §2 (Composition) — Full Symplectic Bridge
# ---------------------------------------------------------------------------

class SympNetBridge(nn.Module):
    """Compositional G-SympNet:  g = L_N ∘ … ∘ L_2 ∘ L_1.

    Alternates momentum and position coupling layers so that the
    full Jacobian is a product of symplectic matrices — hence symplectic.

    Parameters
    ----------
    n_dim : int
        Number of generalised coordinates (and conjugate momenta).  Default 7.
    n_layers : int
        Total number of coupling layers (alternating).  Default 6.
    """

    def __init__(self, n_dim: int = 7, n_layers: int = 6) -> None:
        super().__init__()
        self.n_dim = n_dim
        self.n_layers = n_layers

        layers = []
        for i in range(n_layers):
            kind: Literal["momentum", "position"] = "momentum" if i % 2 == 0 else "position"
            layers.append(SympNetLayer(kind, n_dim))
        self.layers = nn.ModuleList(layers)

    def forward(self, q: torch.Tensor, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Full symplectic forward map  (q, p) → (q', p')."""
        for layer in self.layers:
            q, p = layer(q, p)
        return q, p

    def inverse(self, q: torch.Tensor, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact inverse map (§3.3): traverse layers in reverse order."""
        for layer in reversed(self.layers):
            q, p = layer.inverse(q, p)
        return q, p


# ---------------------------------------------------------------------------
# Convenience: concatenated map for Jacobian computation
# ---------------------------------------------------------------------------

def sympnet_map(model: SympNetBridge, z: torch.Tensor) -> torch.Tensor:
    """Concatenated phase-space map  z = (q, p) → z' = (q', p').

    This thin wrapper is useful for ``torch.autograd.functional.jacobian``.
    """
    n = model.n_dim
    q, p = z[..., :n], z[..., n:]
    q_out, p_out = model(q, p)
    return torch.cat([q_out, p_out], dim=-1)
