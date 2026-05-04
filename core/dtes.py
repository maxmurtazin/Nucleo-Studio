from __future__ import annotations
import numpy as np
from .nucleus import energy_components, NucleusConfig
from .ncg import dirac_operator, spectral_metrics

def pca2(x: np.ndarray) -> np.ndarray:
    xc = x - x.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(xc, full_matrices=False)
    return xc @ Vt[:2].T

def landscape_grid(x: np.ndarray, cfg: NucleusConfig, grid_n: int = 45):
    xy = pca2(x)
    pad = 0.8
    xs = np.linspace(xy[:,0].min()-pad, xy[:,0].max()+pad, grid_n)
    ys = np.linspace(xy[:,1].min()-pad, xy[:,1].max()+pad, grid_n)
    X, Y = np.meshgrid(xs, ys)
    E = np.zeros_like(X)
    # proxy landscape: sum of wells around nucleon projected positions + coulomb core
    for px, py in xy:
        r2 = (X-px)**2 + (Y-py)**2
        E += -np.exp(-r2/(cfg.nuclear_range**2)) + 0.15/(np.sqrt(r2)+0.15)
    E = (E - E.min()) / (E.max() - E.min() + 1e-9)
    return X, Y, E, xy

def dtes_state_metrics(x: np.ndarray, cfg: NucleusConfig) -> dict:
    D = dirac_operator(x, cfg)
    sm = spectral_metrics(D)
    ec = energy_components(x, cfg, spectral_gap=sm["spectral_gap"])
    return {"energy": ec["total"], "spectral_gap": sm["spectral_gap"], "r_stat": sm["r_stat"]}
