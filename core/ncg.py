from __future__ import annotations
import numpy as np
from .nucleus import pairwise_dist, nucleon_types, NucleusConfig

def dirac_operator(x: np.ndarray, cfg: NucleusConfig, alpha: float=1.0, coulomb_weight: float=0.25, shell_weight: float=0.1) -> np.ndarray:
    d = pairwise_dist(x)
    A = cfg.A
    types = nucleon_types(cfg)
    W = np.exp(-(d / cfg.nuclear_range) ** 2)
    W[d > 1e8] = 0
    pp = np.logical_and(types[:, None] == "p", types[None, :] == "p")
    W = W - coulomb_weight * pp / (d + 1e-6)
    # Dirac-like signed adjacency plus degree diagonal
    deg = np.sum(np.abs(W), axis=1)
    D = alpha * W + np.diag(shell_weight * deg)
    return (D + D.T) / 2

def spectral_metrics(D: np.ndarray) -> dict:
    vals = np.linalg.eigvalsh(D)
    vals = np.sort(vals)
    spacing = np.diff(vals)
    gap = float(np.min(np.abs(spacing))) if len(spacing) else 0.0
    mean_spacing = float(np.mean(spacing)) if len(spacing) else 0.0
    unfolded = spacing / (np.mean(spacing) + 1e-9) if len(spacing) else spacing
    r = []
    for i in range(len(spacing)-1):
        a, b = abs(spacing[i]), abs(spacing[i+1])
        r.append(min(a,b)/(max(a,b)+1e-9))
    return {"eigenvalues": vals, "spacing": spacing, "unfolded_spacing": unfolded,
            "spectral_gap": gap, "mean_spacing": mean_spacing, "r_stat": float(np.mean(r)) if r else 0.0}

def random_gue_spectrum(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(n,n)) + 1j * rng.normal(size=(n,n))
    H = (M + M.conj().T) / (2*np.sqrt(n))
    return np.sort(np.linalg.eigvalsh(H).real)

def gue_comparison(vals: np.ndarray, n_samples: int = 80, seed: int = 0) -> dict:
    vals = np.sort(np.asarray(vals, dtype=float))
    sp = np.diff(vals)
    sp = sp / (np.mean(sp) + 1e-9) if len(sp) else sp
    hist, bins = np.histogram(sp, bins=24, range=(0,3), density=True)
    rng = np.random.default_rng(seed)
    g_hists, r_stats = [], []
    for k in range(n_samples):
        g = random_gue_spectrum(len(vals), int(rng.integers(0, 1_000_000)))
        gs = np.diff(g); gs = gs / (np.mean(gs) + 1e-9)
        gh, _ = np.histogram(gs, bins=bins, density=True)
        g_hists.append(gh)
        rr = [min(abs(gs[i]),abs(gs[i+1]))/(max(abs(gs[i]),abs(gs[i+1]))+1e-9) for i in range(len(gs)-1)]
        r_stats.append(float(np.mean(rr)) if rr else 0.0)
    gue_hist = np.mean(g_hists, axis=0)
    l2 = float(np.sqrt(np.mean((hist - gue_hist)**2)))
    centers = (bins[:-1] + bins[1:]) / 2
    return {"spacing_hist": hist, "gue_hist": gue_hist, "bins": centers, "gue_l2": l2, "gue_r_mean": float(np.mean(r_stats))}
