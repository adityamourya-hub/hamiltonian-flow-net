from typing import Literal, Tuple
import torch
import torch.nn as nn
from sympflow.core.generating_function import GeneratingFunction

class CouplingTransform(nn.Module):
    """One symplectic shear — either a momentum update p' = p + ∇_q S(q)
    or a position update q' = q + ∇_p S(p)."""

    def __init__(self, coupling_mode: Literal["momentum", "position"], n: int = 7) -> None:
        super().__init__()
        if coupling_mode not in ("momentum", "position"):
            raise ValueError(f"bad coupling_mode: {coupling_mode}")
        self.coupling_mode = coupling_mode
        self.potential = GeneratingFunction(n)

    def _gradient(self, inp: torch.Tensor) -> torch.Tensor:
        inp = inp.requires_grad_(True)
        s_val = self.potential(inp)
        grad = torch.autograd.grad(
            outputs=s_val,
            inputs=inp,
            grad_outputs=torch.ones_like(s_val),
            create_graph=True,
            retain_graph=True,
        )[0]
        return grad

    def forward(self, q: torch.Tensor, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.coupling_mode == "momentum":
            return q, p + self._gradient(q)
        else:
            return q + self._gradient(p), p

    def inverse(self, q: torch.Tensor, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.coupling_mode == "momentum":
            return q, p - self._gradient(q)
        else:
            return q - self._gradient(p), p
