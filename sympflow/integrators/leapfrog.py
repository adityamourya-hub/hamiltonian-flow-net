import torch

def step_leapfrog(q, p, grad_V, grad_T, dt):
    """Standard 2nd-order Leapfrog step.
    q: positions
    p: momenta
    grad_V: function p = p - dt * grad_V(q)
    grad_T: function q = q + dt * grad_T(p)
    """
    # Half-step momentum
    p = p - 0.5 * dt * grad_V(q)
    # Full-step position
    q = q + dt * grad_T(p)
    # Half-step momentum
    p = p - 0.5 * dt * grad_V(q)
    return q, p
