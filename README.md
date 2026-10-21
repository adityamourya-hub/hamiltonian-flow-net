# HamiltonianFlowNet

HamiltonianFlowNet is a PyTorch model for learning **structure-preserving maps** in Hamiltonian systems.
Instead of predicting arbitrary next states, it applies symplectic (canonical) transforms so position-momentum geometry is maintained.

## What it does

- Learns maps on phase space using neural generating functions
- Builds the full map by stacking symplectic coupling layers
- Supports forward and inverse transforms
- Includes symplectic integrators and verification utilities

## Why preserving physical structure matters

In long simulations, many generic neural models drift: they can slowly add/remove energy and produce unrealistic trajectories.
Hamiltonian systems are special because their dynamics preserve phase-space structure. If the learned map respects that structure, long-horizon behavior is usually more stable and physically meaningful.

## Core approach (high level)

The model uses alternating coupling layers:

- **Momentum update:** keep `q` fixed, update `p` with a learned gradient
- **Position update:** keep `p` fixed, update `q` with a learned gradient

Each gradient comes from a scalar `GeneratingFunction` network. Composing many such layers gives `CanonicalFlowMap`.

## 14-dimensional phase-space setup

The default configuration in this repo is:

- `n_dof = 7`
- phase-space dimension `2 * n_dof = 14`
- state split: `q ∈ R^7`, `p ∈ R^7`

## Verification checks in this repository

The codebase verifies core properties through tests and utilities:

1. **Jacobian determinant near 1** (`sympflow/verify/canonical.py`)
2. **Symplectic condition** `JᵀΩJ = Ω` (`tests/test_symplectic_condition.py`)
3. **Invertibility check** via forward + inverse consistency (`tests/test_invertibility.py`)
4. **Energy drift check** on a harmonic oscillator with symplectic integration (`tests/test_energy_conservation.py` and `sympflow/verify/canonical.py`)

These checks confirm structural behavior of the implementation; they do **not** prove universal modeling accuracy for every physical system.

## Installation and basic usage

```bash
git clone https://github.com/adityamourya-hub/hamiltonian-flow-net.git
cd hamiltonian-flow-net
pip install -e .
pytest
```

```python
import torch
from sympflow.core.hamiltonian_flow import CanonicalFlowMap

model = CanonicalFlowMap(n_dof=7, depth=6)
q = torch.randn(32, 7)
p = torch.randn(32, 7)

q_new, p_new = model(q, p)
q_rec, p_rec = model.inverse(q_new, p_new)
```

## Project structure

```text
sympflow/
├── core/
│   ├── hamiltonian_flow.py      # CanonicalFlowMap
│   ├── coupling.py              # Symplectic coupling layer
│   └── generating_function.py   # Scalar generating function network
├── integrators/
│   ├── leapfrog.py
│   ├── strang.py
│   └── yoshida.py
├── verify/
│   └── canonical.py             # End-to-end verification script
├── utils/
│   ├── metrics.py
│   └── viz.py
└── adapters/
    └── gromacs.py              # Placeholder adapter

tests/
benchmarks/
```

## Applications

Potential use cases include:

- molecular dynamics
- orbital/celestial simulation
- accelerator and plasma modeling
- scientific ML where long-term stability matters

## Limitations

- This is a research-style implementation, not a full domain simulator.
- Structure preservation helps stability, but does not guarantee best predictive accuracy.
- Higher-order autograd through gradient-based layers can increase memory/compute cost.
- The GROMACS adapter is currently a placeholder.

## License

MIT License
