import torch
from sympflow.core.hamiltonian_flow import CanonicalFlowMap, phase_space_map
from sympflow.utils.metrics import symplectic_error

def test_symplectic_condition():
    n_dof = 7
    dtype = torch.float64
    model = CanonicalFlowMap(n_dof=n_dof).to(dtype)
    model.eval()
    
    z = torch.randn(2 * n_dof, dtype=dtype)
    def phase_map_flat(z_in):
        return phase_space_map(model, z_in.unsqueeze(0)).squeeze(0)
    
    J = torch.autograd.functional.jacobian(phase_map_flat, z)
    I = torch.eye(n_dof, dtype=dtype)
    Z = torch.zeros(n_dof, n_dof, dtype=dtype)
    omega = torch.cat([torch.cat([Z, I], dim=1), torch.cat([-I, Z], dim=1)], dim=0)
    
    error = symplectic_error(J, omega)
    assert error < 1e-5
