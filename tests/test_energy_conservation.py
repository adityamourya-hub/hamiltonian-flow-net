import torch
from sympflow.integrators.yoshida import step_yoshida_4th

def test_energy_conservation():
    n_dof = 7
    dtype = torch.float64
    
    q = torch.randn(1, n_dof, dtype=dtype)
    p = torch.randn(1, n_dof, dtype=dtype)
    
    def H_func(q, p):
        return 0.5 * (p**2).sum().item() + 0.5 * (q**2).sum().item()
        
    H0 = H_func(q, p)
    dt = 0.05  # Larger dt to test higher order stability
    
    # Using 4th order Yoshida
    with torch.no_grad():
        for _ in range(200):
            q, p = step_yoshida_4th(q, p, lambda x: x, lambda x: x, dt)
            
    HN = H_func(q, p)
    drift = abs(HN - H0) / abs(H0) * 100.0
    assert drift < 1.0  # Conservative bound for 4th order
