from sympflow.integrators.leapfrog import step_leapfrog

def step_strang(q, p, grad_V, grad_T, dt):
    """Strang splitting is equivalent to Leapfrog for these Hamiltonian systems."""
    return step_leapfrog(q, p, grad_V, grad_T, dt)
