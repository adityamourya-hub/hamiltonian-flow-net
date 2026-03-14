import torch

def symplectic_error(J: torch.Tensor, omega: torch.Tensor) -> float:
    """Computes max|J^T Ω J - Ω|."""
    E = J.T @ omega @ J - omega
    return E.abs().max().item()

def energy_drift(H_start: float, H_end: float) -> float:
    """Computes relative energy drift percentage."""
    return abs(H_end - H_start) / abs(H_start) * 100.0
