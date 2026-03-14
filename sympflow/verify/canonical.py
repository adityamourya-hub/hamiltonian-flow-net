import torch
from sympflow.core.hamiltonian_flow import CanonicalFlowMap, phase_space_map
from sympflow.utils.metrics import symplectic_error, energy_drift
from sympflow.integrators.strang import step_strang

def run_verification(n_dof=7, depth=6, device="cpu", dtype=torch.float64):
    print("-- HamiltonianFlowNet verification --")
    
    model = CanonicalFlowMap(n_dof=n_dof, depth=depth).to(dtype).to(device)
    model.eval()
    
    # Test 1: Jacobian Determinant
    torch.manual_seed(42)
    z = torch.randn(2 * n_dof, dtype=dtype, device=device)
    
    def phase_map_flat(z_in):
        return phase_space_map(model, z_in.unsqueeze(0)).squeeze(0)
        
    J = torch.autograd.functional.jacobian(phase_map_flat, z)
    det = torch.det(J).item()
    print(f"--- test 1: jacobian determinant ---")
    print(f"  det(J)   = {det:.10f}")
    ok1 = abs(abs(det) - 1.0) < 1e-6
    print(f"  {'PASS' if ok1 else 'FAIL'}")

    # Test 2: Symplectic Condition
    I = torch.eye(n_dof, dtype=dtype, device=device)
    Z = torch.zeros(n_dof, n_dof, dtype=dtype, device=device)
    omega = torch.cat([torch.cat([Z, I], dim=1), torch.cat([-I, Z], dim=1)], dim=0)
    
    error = symplectic_error(J, omega)
    print(f"--- test 2: symplectic condition ---")
    print(f"  max|E|   = {error:.2e}")
    ok2 = error < 1e-5
    print(f"  {'PASS' if ok2 else 'FAIL'}")

    # Test 3: Energy Drift
    q = torch.randn(1, n_dof, dtype=dtype, device=device)
    p = torch.randn(1, n_dof, dtype=dtype, device=device)
    
    def H_func(q, p):
        return 0.5 * (p**2).sum().item() + 0.5 * (q**2).sum().item()
        
    H0 = H_func(q, p)
    dt = 0.01
    
    with torch.no_grad():
        for step in range(1000):
            q, p = step_strang(q, p, lambda x: x, lambda x: x, dt)
            
    HN = H_func(q, p)
    drift = energy_drift(H0, HN)
    print(f"--- test 3: energy drift ---")
    print(f"  drift    = {drift:.4f}%")
    ok3 = drift < 5.0
    print(f"  {'PASS' if ok3 else 'FAIL'}")
    
    return ok1 and ok2 and ok3
