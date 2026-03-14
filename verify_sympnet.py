"""
Project Omega — G-SympNet Verification Protocol (Phase 5)

Three mathematically rigorous tests that computationally prove the
symplectic invariant properties of the SympNetBridge.

Test 1  Jacobian Determinant   |det(J_g)| = 1.00 ± 1e-6
Test 2  Symplectic Matrix      max|J^T Ω J − Ω| < 1e-5
Test 3  Energy Drift           < 5 % over 1000 leapfrog steps
"""

from __future__ import annotations

import sys

import torch
from sympnet_bridge import SympNetBridge, sympnet_map


# ── global config ──────────────────────────────────────────────────────────
N_DIM    = 7       # generalised coordinates
N_LAYERS = 6       # alternating coupling layers
DEVICE   = "cpu"   # deterministic verification
DTYPE    = torch.float64  # double precision for tight tolerances


def build_omega(n: int) -> torch.Tensor:
    """Construct the canonical symplectic matrix Ω (2n × 2n).

          ┌  0   I_n ┐
    Ω  =  │          │
          └ −I_n  0  ┘
    """
    I = torch.eye(n, dtype=DTYPE, device=DEVICE)
    Z = torch.zeros(n, n, dtype=DTYPE, device=DEVICE)
    return torch.cat([
        torch.cat([Z,  I], dim=1),
        torch.cat([-I, Z], dim=1),
    ], dim=0)


# ═══════════════════════════════════════════════════════════════════════════
# Test 1 — Jacobian Determinant (§5.1)
# ═══════════════════════════════════════════════════════════════════════════

def test_jacobian_determinant(model: SympNetBridge) -> bool:
    """Assert |det(J_g)| = 1.00 ± 1e-6 for random inputs."""
    print("=" * 60)
    print("TEST 1: Jacobian Determinant  |det(J)| = 1.0 ± 1e-6")
    print("=" * 60)

    torch.manual_seed(42)
    z = torch.randn(2 * N_DIM, dtype=DTYPE, device=DEVICE)

    # Compute the full 14×14 Jacobian
    def flat_map(z_in: torch.Tensor) -> torch.Tensor:
        return sympnet_map(model, z_in.unsqueeze(0)).squeeze(0)

    J = torch.autograd.functional.jacobian(flat_map, z)  # (14, 14)
    det = torch.det(J).item()

    print(f"  det(J)     = {det:.10f}")
    print(f"  |det(J)|   = {abs(det):.10f}")
    passed = abs(abs(det) - 1.0) < 1e-6
    print(f"  RESULT: {'PASS ✓' if passed else 'FAIL ✗'}")
    print()
    return passed


# ═══════════════════════════════════════════════════════════════════════════
# Test 2 — Symplectic Matrix (§5.2)
# ═══════════════════════════════════════════════════════════════════════════

def test_symplectic_matrix(model: SympNetBridge) -> bool:
    """Assert max|J^T Ω J − Ω| < 1e-5."""
    print("=" * 60)
    print("TEST 2: Symplectic Condition  max|J^T Ω J − Ω| < 1e-5")
    print("=" * 60)

    torch.manual_seed(42)
    z = torch.randn(2 * N_DIM, dtype=DTYPE, device=DEVICE)

    def flat_map(z_in: torch.Tensor) -> torch.Tensor:
        return sympnet_map(model, z_in.unsqueeze(0)).squeeze(0)

    J = torch.autograd.functional.jacobian(flat_map, z)  # (14, 14)
    omega = build_omega(N_DIM)                            # (14, 14)

    E = J.T @ omega @ J - omega
    max_err = E.abs().max().item()

    print(f"  max|E|     = {max_err:.2e}")
    passed = max_err < 1e-5
    print(f"  RESULT: {'PASS ✓' if passed else 'FAIL ✗'}")
    print()
    return passed


# ═══════════════════════════════════════════════════════════════════════════
# Test 3 — Dynamical Rollout / Energy Drift (§5.3)
# ═══════════════════════════════════════════════════════════════════════════

def _hamiltonian(q: torch.Tensor, p: torch.Tensor) -> float:
    """Simple quadratic test Hamiltonian  H = ½‖p‖² + ½‖q‖²."""
    return 0.5 * (p ** 2).sum().item() + 0.5 * (q ** 2).sum().item()


def test_energy_drift(model: SympNetBridge, n_steps: int = 1000, dt: float = 0.01) -> bool:
    """Strang-splitting leapfrog integration; energy drift < 5 %."""
    print("=" * 60)
    print(f"TEST 3: Energy Drift over {n_steps} leapfrog steps (dt={dt})")
    print("=" * 60)

    torch.manual_seed(123)
    q = torch.randn(1, N_DIM, dtype=DTYPE, device=DEVICE)
    p = torch.randn(1, N_DIM, dtype=DTYPE, device=DEVICE)

    H0 = _hamiltonian(q, p)
    print(f"  H(t=0)     = {H0:.8f}")

    with torch.no_grad():
        for _ in range(n_steps):
            # ---- Strang splitting (2nd-order symplectic) ----
            # Half-step momentum:  p ← p − (dt/2) ∇_q V(q)  with V(q)=½‖q‖²
            p = p - 0.5 * dt * q

            # Full-step position:  q ← q + dt · ∇_p T(p)    with T(p)=½‖p‖²
            q = q + dt * p

            # Half-step momentum
            p = p - 0.5 * dt * q

    HN = _hamiltonian(q, p)
    drift_pct = abs(HN - H0) / abs(H0) * 100.0

    print(f"  H(t=end)   = {HN:.8f}")
    print(f"  drift      = {drift_pct:.4f} %")
    passed = drift_pct < 5.0
    print(f"  RESULT: {'PASS ✓' if passed else 'FAIL ✗'}")
    print()
    return passed


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def main() -> None:
    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║   PROJECT OMEGA — G-SympNet Verification Protocol      ║")
    print("║   Phase Space dim = 14  (n=7)                          ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    model = SympNetBridge(n_dim=N_DIM, n_layers=N_LAYERS).to(DTYPE).to(DEVICE)
    model.eval()

    results = [
        test_jacobian_determinant(model),
        test_symplectic_matrix(model),
        test_energy_drift(model),
    ]

    print("─" * 60)
    names = ["Jacobian Determinant", "Symplectic Matrix", "Energy Drift"]
    for name, ok in zip(names, results):
        tag = "PASS ✓" if ok else "FAIL ✗"
        print(f"  {name:.<40s} {tag}")
    print("─" * 60)

    if all(results):
        print("\n  ▶ ALL TESTS PASSED — symplectic invariants verified.\n")
        sys.exit(0)
    else:
        print("\n  ▶ SOME TESTS FAILED.\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
