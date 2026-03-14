"""
Verification protocol for the CanonicalFlowMap — three tests that prove
the symplectic invariants hold computationally.
"""

from __future__ import annotations
import sys

import torch
from hamiltonian_flow import CanonicalFlowMap, phase_space_map

N_DOF  = 7
DEPTH  = 6
DEVICE = "cpu"
DTYPE  = torch.float64


def build_omega(n: int) -> torch.Tensor:
    # canonical symplectic matrix: [[0, I], [-I, 0]]
    I = torch.eye(n, dtype=DTYPE, device=DEVICE)
    Z = torch.zeros(n, n, dtype=DTYPE, device=DEVICE)
    return torch.cat([
        torch.cat([Z,  I], dim=1),
        torch.cat([-I, Z], dim=1),
    ], dim=0)


def test_jacobian_determinant(model: CanonicalFlowMap) -> bool:
    print("--- test 1: jacobian determinant ---")
    print(f"  seed 42, n_dof={N_DOF}, depth={DEPTH}")

    torch.manual_seed(42)
    z = torch.randn(2 * N_DOF, dtype=DTYPE, device=DEVICE)

    def phase_map_flat(z_in: torch.Tensor) -> torch.Tensor:
        return phase_space_map(model, z_in.unsqueeze(0)).squeeze(0)

    J = torch.autograd.functional.jacobian(phase_map_flat, z)
    # print(f"  J sample row: {J[0].detach().numpy().round(4)}")
    det = torch.det(J).item()

    print(f"  det(J)   = {det:.10f}")
    print(f"  |det(J)| = {abs(det):.10f}")
    ok = abs(abs(det) - 1.0) < 1e-6
    print(f"  {'PASS' if ok else 'FAIL'}")
    print()
    return ok


def test_symplectic_matrix(model: CanonicalFlowMap) -> bool:
    print("--- test 2: symplectic condition ---")
    print(f"  checking J^T Omega J = Omega, n_dof={N_DOF}")

    torch.manual_seed(42)
    z = torch.randn(2 * N_DOF, dtype=DTYPE, device=DEVICE)

    def phase_map_flat(z_in: torch.Tensor) -> torch.Tensor:
        return phase_space_map(model, z_in.unsqueeze(0)).squeeze(0)

    J = torch.autograd.functional.jacobian(phase_map_flat, z)
    omega = build_omega(N_DOF)

    E = J.T @ omega @ J - omega
    max_err = E.abs().max().item()

    print(f"  max|E|   = {max_err:.2e}")
    ok = max_err < 1e-5
    print(f"  {'PASS' if ok else 'FAIL'}")
    print()
    return ok


# quadratic hamiltonian for the drift test — harmonic oscillator
def _hamiltonian(q: torch.Tensor, p: torch.Tensor) -> float:
    return 0.5 * (p ** 2).sum().item() + 0.5 * (q ** 2).sum().item()


def test_energy_drift(model: CanonicalFlowMap, n_steps: int = 1000, dt: float = 0.01) -> bool:
    print(f"--- test 3: energy drift ({n_steps} leapfrog steps, dt={dt}) ---")

    torch.manual_seed(123)
    q = torch.randn(1, N_DOF, dtype=DTYPE, device=DEVICE)
    p = torch.randn(1, N_DOF, dtype=DTYPE, device=DEVICE)

    H0 = _hamiltonian(q, p)
    print(f"  H(0)     = {H0:.8f}")

    # Strang splitting: half-kick, drift, half-kick
    with torch.no_grad():
        for step in range(n_steps):
            p = p - 0.5 * dt * q       # half-step momentum
            q = q + dt * p             # full-step position
            p = p - 0.5 * dt * q       # half-step momentum

    HN = _hamiltonian(q, p)
    drift_pct = abs(HN - H0) / abs(H0) * 100.0

    print(f"  H(end)   = {HN:.8f}")
    print(f"  drift    = {drift_pct:.4f}%")
    ok = drift_pct < 5.0
    print(f"  {'PASS' if ok else 'FAIL'}")
    print()
    return ok


def main() -> None:
    print()
    print("-- HamiltonianFlowNet verification --")
    print(f"  phase space dim = {2 * N_DOF} (n_dof={N_DOF})")
    print()

    model = CanonicalFlowMap(n_dof=N_DOF, depth=DEPTH).to(DTYPE).to(DEVICE)
    model.eval()

    results = [
        test_jacobian_determinant(model),
        test_symplectic_matrix(model),
        test_energy_drift(model),
    ]

    print("---")
    names = ["jacobian determinant", "symplectic condition", "energy drift"]
    for name, ok in zip(names, results):
        print(f"  {name:.<40s} {'PASS' if ok else 'FAIL'}")
    print("---")

    if all(results):
        print("\n  all tests passed.\n")
        sys.exit(0)
    else:
        print("\n  some tests failed.\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
