# Project Omega — G-SympNet

**Gradient-based Symplectic Neural Network** for invariant field dynamics on a 14-dimensional phase space (n = 7).

Every forward map **g : Z → P** satisfies the canonical symplectic condition

```
J_gᵀ Ω J_g = Ω
```

by construction, guaranteeing **Liouville phase-space volume conservation** and preventing geometric hallucinations.

---

## Architecture

The network is a composition of alternating **symplectic affine coupling layers**, each derived from the gradient of a learned scalar potential S_θ : ℝⁿ → ℝ.

| Layer type | Update rule |
|---|---|
| Momentum | `p' = p + ∇_q S(q)` |
| Position | `q' = q + ∇_p S(p)` |

Each layer's Jacobian is a symplectic shear matrix (off-diagonal block = symmetric Hessian). The full network Jacobian is their product, hence exactly symplectic.

### Numerical stability (§3.2)
The scalar potential MLP includes a learned softplus floor:

```
S(x) = MLP(x) + softplus(α) · ‖x‖²
```

This prevents NaN gradients from zero-mass equivalencies in metric tensor fluctuations.

### Exact invertibility (§3.3)
The `.inverse()` method traverses layers in reverse order and **subtracts** gradients instead of adding them — giving exact time-reversal with zero approximation error.

---

## Files

| File | Description |
|---|---|
| [`sympnet_bridge.py`](sympnet_bridge.py) | Core module: `ScalarPotential`, `SympNetLayer`, `SympNetBridge` |
| [`verify_sympnet.py`](verify_sympnet.py) | MVT verification script (3 symplectic invariant tests) |
| [`requirements.txt`](requirements.txt) | Dependencies |

---

## Installation

```bash
pip install -r requirements.txt
```

Requires Python ≥ 3.9 and PyTorch ≥ 2.0.

---

## Usage

```python
from sympnet_bridge import SympNetBridge
import torch

model = SympNetBridge(n_dim=7, n_layers=6)

q = torch.randn(32, 7)
p = torch.randn(32, 7)

q_prime, p_prime = model(q, p)          # forward symplectic map
q_rec,   p_rec   = model.inverse(q_prime, p_prime)  # exact inverse
```

---

## Verification

Run the full Minimal Viable Test (MVT) protocol:

```bash
python verify_sympnet.py
```

### Results (float64, random seed 42)

| Test | Criterion | Measured | Status |
|---|---|---|---|
| Jacobian Determinant | `\|det(J)\| = 1.0 ± 1e-6` | 1.0000000000 | ✅ PASS |
| Symplectic Condition | `max\|J^T Ω J − Ω\| < 1e-5` | 1.71 × 10⁻¹³ | ✅ PASS |
| Energy Drift | `< 5%` over 1000 leapfrog steps | 0.0002% | ✅ PASS |

The symplectic condition error of **1.71 × 10⁻¹³** is at machine-epsilon level, confirming the construction is exact up to floating-point arithmetic.

---

## Mathematical Background

This implementation follows the **G-SympNet** construction (gradient-based symplectic network). The key insight is that any map of the form

```
p' = p + ∇_q S(q)        (momentum update)
q' = q + ∇_p S(p)        (position update)
```

has a Jacobian that is a **symplectic shear matrix** because the off-diagonal block `∇²S` is a symmetric Hessian. The composition of symplectic maps is symplectic, so arbitrarily deep networks preserve the symplectic structure exactly by construction — no penalty terms or regularizers needed.

This provides a principled alternative to soft-constrained physics-informed networks, which only approximately conserve phase-space volume.

---

## Integration

The `SympNetBridge` is designed to act as the **invariant bridging mechanism** in a larger differential-geometry framework:

- **Track A** — Topological projection: unsupervised latent embedding of metric fluctuations
- **Track B** — Analytical invariant engine: exact ground truths for `g_μν(q)` and `Γ(q, q̇)`
- **Bridge** — `SympNetBridge` forces chaotic latent dynamics into Hamiltonian-consistent geometries

---

## License

MIT
