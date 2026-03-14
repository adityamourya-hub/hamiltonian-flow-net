from sympflow.integrators.leapfrog import step_leapfrog

def step_yoshida_4th(q, p, grad_V, grad_T, dt):
    """4th-order Yoshida integrator: composition of three Leapfrog steps."""
    # Coefficients
    x1 = 1.3512071919596576372  # 1 / (2 - 2^(1/3))
    x0 = -1.7024143839193152745 # -2^(1/3) / (2 - 2^(1/3))
    
    # Step 1
    q, p = step_leapfrog(q, p, grad_V, grad_T, x1 * dt)
    # Step 2
    q, p = step_leapfrog(q, p, grad_V, grad_T, x0 * dt)
    # Step 3
    q, p = step_leapfrog(q, p, grad_V, grad_T, x1 * dt)
    
    return q, p
