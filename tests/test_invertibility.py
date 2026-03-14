import torch
from sympflow.core.hamiltonian_flow import CanonicalFlowMap

def test_invertibility():
    n_dof = 7
    dtype = torch.float64
    model = CanonicalFlowMap(n_dof=n_dof).to(dtype)
    model.eval()
    
    q = torch.randn(10, n_dof, dtype=dtype)
    p = torch.randn(10, n_dof, dtype=dtype)
    
    q_new, p_new = model(q, p)
    q_rec, p_rec = model.inverse(q_new, p_new)
    
    assert torch.allclose(q, q_rec, atol=1e-12)
    assert torch.allclose(p, p_rec, atol=1e-12)
