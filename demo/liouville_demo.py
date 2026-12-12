#!/usr/bin/env python3
"""Show, with real numbers, what the repo's structure guarantees.

1. Liouville: push a disk of phase-space points through a CanonicalFlowMap (1 DOF, random
   weights, float64) again and again. The blob stretches and folds but its area stays put.
   For contrast, push the same disk through an ordinary residual MLP of similar size.
2. Symplectic condition: max |J^T Omega J - Omega| of a 7-DOF, depth-6 CanonicalFlowMap at
   200 random points, in float64 and float32.
3. Long-horizon energy: pendulum H = p^2/2 - cos q for 100k steps with explicit Euler vs the
   repo's step_leapfrog and step_yoshida_4th.

Nothing is trained: these properties hold by construction for ANY weights, which is the point.
Usage:  python3 demo/liouville_demo.py --out docs/demo
"""
import argparse
import math
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sympflow.core.hamiltonian_flow import CanonicalFlowMap, phase_space_map  # noqa: E402
from sympflow.integrators.leapfrog import step_leapfrog  # noqa: E402
from sympflow.integrators.yoshida import step_yoshida_4th  # noqa: E402
from sympflow.utils.metrics import symplectic_error  # noqa: E402


def shoelace(x, y):
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


class ResidualMLP(torch.nn.Module):
    """Unconstrained comparison map z -> z + f(z), similar parameter count."""

    def __init__(self):
        super().__init__()
        self.f = torch.nn.Sequential(torch.nn.Linear(2, 64), torch.nn.Tanh(), torch.nn.Linear(64, 64),
                                     torch.nn.Tanh(), torch.nn.Linear(64, 2))

    def forward(self, z):
        return z + 0.5 * self.f(z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "docs/demo"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(7)
    t0 = time.time()

    # ---------------------------------------------------------------- 1. Liouville
    flow = CanonicalFlowMap(n_dof=1, depth=2).double()   # applied k times = a 2k-layer canonical network
    with torch.no_grad():                # any weights work; these make the map bend instead of mostly stretch
        for layer in flow.layers:
            layer.potential.stability_floor.fill_(-3.0)
            layer.potential.net[-1].weight.mul_(2.5)
    mlp = ResidualMLP().double()
    R0 = 0.6
    A0 = math.pi * R0 * R0

    def apply(model, z, k, chunk=20_000):
        out = []
        for zc in torch.split(z, chunk):
            for _ in range(k):
                if isinstance(model, CanonicalFlowMap):
                    zc = phase_space_map(model, zc.detach().clone()).detach()
                else:
                    with torch.no_grad():
                        zc = model(zc)
            out.append(zc)
        return torch.cat(out)

    def boundary(model, k, max_seg=0.004, max_pts=300_000):
        """Image of the circle after k applications, refined until every segment < max_seg."""
        th = torch.linspace(0, 2 * math.pi, 2001, dtype=torch.float64)[:-1]
        while True:
            z = apply(model, torch.stack([R0 * torch.cos(th), R0 * torch.sin(th)], 1), k)
            seg = (torch.roll(z, -1, 0) - z).norm(dim=1)
            bad = torch.nonzero(seg > max_seg).squeeze(1)
            if len(bad) == 0 or len(th) > max_pts:
                return z.numpy(), len(th)
            th_next = torch.roll(th, -1); th_next[-1] += 2 * math.pi
            th = torch.sort(torch.cat([th, 0.5 * (th[bad] + th_next[bad])]))[0]

    th_in = torch.linspace(0, 2 * math.pi, 151, dtype=torch.float64)[:-1]
    rings = torch.cat([torch.stack([ri * torch.cos(th_in), ri * torch.sin(th_in)], 1)
                       for ri in torch.linspace(0, R0, 9, dtype=torch.float64)[1:]])
    N_ITERS = 4
    shapes_f, shapes_m, areas_f, areas_m, inner_f, inner_m, npts = [], [], [], [], [], [], []
    for k in range(N_ITERS + 1):
        bf, nf = boundary(flow, k)
        bm, nm = boundary(mlp, k)
        shapes_f.append(bf); shapes_m.append(bm); npts.append(nf)
        areas_f.append(shoelace(bf[:, 0], bf[:, 1])); areas_m.append(shoelace(bm[:, 0], bm[:, 1]))
        inner_f.append(apply(flow, rings, k).numpy()); inner_m.append(apply(mlp, rings, k).numpy())
    print(f"1) Liouville: area of a disk of radius {R0} (pi r^2 = {A0:.6f}) pushed through each map;")
    print("   boundary adaptively refined until every segment is < 4 mm")
    print(f"   {'iter':>4s} {'CanonicalFlowMap':>18s} {'boundary pts':>13s} {'residual MLP':>14s}")
    for k in range(N_ITERS + 1):
        print(f"   {k:4d} {areas_f[k]:18.6f} {npts[k]:13d} {areas_m[k]:14.6f}")
    print(f"   relative change after {N_ITERS} maps: flow {abs(areas_f[-1] / A0 - 1):.1e}, MLP {abs(areas_m[-1] / A0 - 1):.1e}")

    # GIF of the blob
    from PIL import Image
    frames = []
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.9), dpi=80)
    allpts = np.concatenate(shapes_f + shapes_m)
    lo, hi = allpts.min(0), allpts.max(0)
    c, half = (lo + hi) / 2, 0.55 * (hi - lo).max()
    lo, hi, pad = c - half, c + half, np.zeros(2)
    for k in range(N_ITERS + 1):
        for ax, shp, inn, ar, name, col in [(axs[0], shapes_f, inner_f, areas_f, "CanonicalFlowMap (this repo)", "#2b6cb0"),
                                            (axs[1], shapes_m, inner_m, areas_m, "ordinary residual MLP", "#c53030")]:
            ax.clear()
            ax.fill(shp[k][:, 0], shp[k][:, 1], color=col, alpha=0.25)
            ax.plot(shp[k][:, 0], shp[k][:, 1], color=col, lw=1)
            ax.plot(inn[k][:, 0], inn[k][:, 1], ".", color=col, ms=1.2)
            ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0]); ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
            ax.set_xlabel("q"); ax.set_ylabel("p"); ax.grid(alpha=0.3); ax.set_aspect("equal")
            ax.set_title(f"{name}\nmap applied {k}x   area = {ar[k]:.6f}  ({100 * (ar[k] / A0 - 1):+.4f} %)", fontsize=10, loc="left")
        fig.tight_layout(); fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
    frames = frames + [frames[-1]] * 2
    frames[0].save(os.path.join(a.out, "liouville.gif"), save_all=True, append_images=frames[1:], duration=900, loop=0)
    plt.close(fig)

    # ---------------------------------------------------------------- 2. symplectic condition
    print("2) symplectic condition max|J^T Omega J - Omega|, 7 DOF, depth 6, 200 random points")
    errs = {}
    for dtype in (torch.float64, torch.float32):
        torch.manual_seed(0)
        m = CanonicalFlowMap(n_dof=7, depth=6).to(dtype)
        n = 7
        I, Z = torch.eye(n, dtype=dtype), torch.zeros(n, n, dtype=dtype)
        omega = torch.cat([torch.cat([Z, I], 1), torch.cat([-I, Z], 1)], 0)
        e = []
        for _ in range(200):
            z = torch.randn(2 * n, dtype=dtype)
            J = torch.autograd.functional.jacobian(lambda zz: phase_space_map(m, zz.unsqueeze(0)).squeeze(0), z)
            e.append(symplectic_error(J, omega))
        errs[str(dtype).split(".")[-1]] = np.array(e)
        print(f"   {str(dtype):14s} median {np.median(e):.2e}   max {np.max(e):.2e}")

    # ---------------------------------------------------------------- 3. integrators
    print("3) pendulum H = p^2/2 - cos q, q0 = 1.5 rad, dt = 0.05, 100k steps")
    dt, N = 0.05, 100_000
    gV = lambda q: torch.sin(q)  # noqa: E731
    gT = lambda p: p  # noqa: E731
    H = lambda q, p: 0.5 * p * p - torch.cos(q)  # noqa: E731
    res = {}
    for name in ["explicit Euler", "step_leapfrog", "step_yoshida_4th"]:
        q, p = torch.tensor([1.5], dtype=torch.float64), torch.tensor([0.0], dtype=torch.float64)
        H0 = H(q, p).item()
        ts, errs_h = [], []
        for i in range(1, N + 1):
            if name == "explicit Euler":
                q, p = q + dt * gT(p), p - dt * gV(q)
            elif name == "step_leapfrog":
                q, p = step_leapfrog(q, p, gV, gT, dt)
            else:
                q, p = step_yoshida_4th(q, p, gV, gT, dt)
            if i % 200 == 0:
                ts.append(i * dt); errs_h.append(abs(H(q, p).item() - H0))
        res[name] = (np.array(ts), np.array(errs_h))
        print(f"   {name:18s} |H - H0| at t = {N * dt:.0f}: {errs_h[-1]:.3e}   (max over run {max(errs_h):.3e})")

    # ---------------------------------------------------------------- figure
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.4))
    axs[0].plot(range(N_ITERS + 1), np.array(areas_f) / A0, "o-", color="#2b6cb0", label="CanonicalFlowMap")
    axs[0].plot(range(N_ITERS + 1), np.array(areas_m) / A0, "s-", color="#c53030", label="residual MLP")
    axs[0].set_xlabel("times the map was applied"); axs[0].set_ylabel("area / initial area")
    axs[0].set_title("1. phase-space area (Liouville)", loc="left"); axs[0].grid(alpha=0.3); axs[0].legend()
    bins = np.logspace(-17, -4, 40)
    axs[1].hist(errs["float64"], bins=bins, color="#2b6cb0", alpha=0.8, label="float64")
    axs[1].hist(errs["float32"], bins=bins, color="#dd6b20", alpha=0.8, label="float32")
    axs[1].set_xscale("log"); axs[1].set_xlabel("max |JᵀΩJ − Ω|"); axs[1].set_ylabel("points (of 200)")
    axs[1].set_title("2. symplectic condition, 7 DOF, depth 6", loc="left"); axs[1].legend(); axs[1].grid(alpha=0.3)
    for name, col in [("explicit Euler", "#c53030"), ("step_leapfrog", "#2f855a"), ("step_yoshida_4th", "#2b6cb0")]:
        tt, ee = res[name]
        axs[2].semilogy(tt, np.maximum(ee, 1e-16), color=col, lw=1, label=name)
    axs[2].set_xlabel("time"); axs[2].set_ylabel("|H − H₀|"); axs[2].grid(alpha=0.3, which="both")
    axs[2].set_title("3. pendulum energy error, 100k steps", loc="left"); axs[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "structure_checks.png"), dpi=110)
    print(f"wrote liouville.gif, structure_checks.png -> {a.out}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
