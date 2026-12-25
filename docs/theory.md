# Theory

Notation: `z = (q, p)` in R^(2n), `Omega = [[0, I], [-I, 0]]`. A map with Jacobian `J` is symplectic when `J' Omega J = Omega` at every point.

## Why the property matters

The time-t flow of any Hamiltonian system is symplectic. A numerical or learned map that is not can create or remove phase-space volume, which appears as artificial damping or growth over long rollouts. Symplectic one-step integrators such as leapfrog avoid this. For a sufficiently small fixed step their energy error stays bounded over very long times, because they follow a nearby Hamiltonian closely.

A learned symplectic map inherits volume preservation. It does not automatically inherit the energy bound, because the network does not come with a known Hamiltonian and is not a small-step perturbation of the identity.

## Consequences of the condition

- Taking determinants gives `det(J)^2 = 1`. The symplectic group is connected and contains the identity, so `det(J) = 1` and volume is preserved (Liouville's theorem).
- For n > 1 the converse fails: a volume-preserving map need not be symplectic. The determinant check in `run_verification` is therefore necessary but not sufficient. The matrix condition is the actual test.
- Products of symplectic matrices are symplectic, so a composition of symplectic maps is symplectic.

## Shears as canonical transformations

A type-2 generating function `F(q, P)` defines a canonical transformation by

    p = dF/dq,    Q = dF/dP

Both layers in `sympflow/core/coupling.py` are of this type.

| Layer | Generating function | Map |
|---|---|---|
| Momentum | `F = q . P - S(q)` | `Q = q`, `P = p + grad S(q)` |
| Position | `F = q . P + S(P)` | `P = p`, `Q = q + grad S(p)` |

The direct verification uses only the symmetry of the Hessian. For the momentum layer, with `H = grad^2 S(q)`:

    J = [[I, 0], [H, I]]

    J' Omega J = [[H - H', I], [-I, 0]] = Omega    if and only if H = H'

`H` is symmetric when S is twice continuously differentiable. Tanh satisfies this. With ReLU the gradient is discontinuous and the Hessian is undefined on the activation boundaries.

Replacing `grad S` with an arbitrary network `f(q)` gives the same block structure with `H` replaced by the Jacobian of `f`, which is not symmetric in general. The scalar potential is what makes the layer symplectic for n > 1.

## Inverse

Each layer leaves its input to `grad S` unchanged, so the same term can be recomputed and subtracted:

    p = p' - grad S(q'),    q = q'

The composed inverse applies this in reverse order. It is exact in exact arithmetic. In floating point, rounding accumulates with depth.

## The quadratic term

The potential includes `softplus(a) |x|^2`, which adds `2 softplus(a) I` to the Hessian. This is not a guarantee of convexity, because the Hessian of the network term can have negative eigenvalues of larger magnitude. Neither symplecticity nor invertibility needs convexity.

## Cost

A forward pass needs one gradient of S per layer. Training differentiates through that gradient. Reverse-mode differentiation computes the necessary Hessian-vector products without forming the n x n Hessian. The full Jacobian is formed only in the verification code.

## Integrators

For `H = T(p) + V(q)`, one leapfrog step is

    p <- p - (dt/2) grad V(q)
    q <- q + dt grad T(p)
    p <- p - (dt/2) grad V(q)

It is symplectic and second order. `step_yoshida_4th` composes three leapfrog steps with weights `x1, x0, x1`, where `x1 = 1 / (2 - 2^(1/3))` and `x0 = -2^(1/3) x1`, and is fourth order. The middle step runs backward in time. As implemented it makes six force evaluations, because adjacent half-steps are not merged.

## References

- V. I. Arnold, *Mathematical Methods of Classical Mechanics*.
- E. Hairer, C. Lubich, G. Wanner, *Geometric Numerical Integration*.
- H. Yoshida, "Construction of higher order symplectic integrators", Physics Letters A 150, 1990.
- P. Jin et al., "SympNets: Intrinsic structure-preserving symplectic networks for identifying Hamiltonian systems", Neural Networks 132, 2020.
