from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np

MAGIC = np.array([2, 8, 20, 28, 50, 82, 126], dtype=float)

@dataclass
class NucleusConfig:
    Z: int = 6
    N: int = 6
    seed: int = 7
    r0_fm: float = 1.20
    beta2: float = 0.0
    nuclear_strength: float = 5.0
    nuclear_range: float = 1.4
    hard_core: float = 0.45
    coulomb_strength: float = 1.44
    shell_lambda: float = 0.08
    pairing_delta: float = 0.7
    braid_lambda: float = 0.015
    ncg_lambda: float = 0.05

    @property
    def A(self) -> int:
        return int(self.Z + self.N)

    def to_dict(self):
        return asdict(self)

ISOTOPES = {
    "Hydrogen-2": (1, 1),
    "Helium-4": (2, 2),
    "Carbon-12": (6, 6),
    "Oxygen-16": (8, 8),
    "Calcium-40": (20, 20),
    "Iron-56": (26, 30),
    "Lead-208": (82, 126),
    "Uranium-238": (92, 146),
}

def nuclear_radius(cfg: NucleusConfig) -> float:
    return cfg.r0_fm * max(cfg.A, 1) ** (1/3)

def sample_positions(cfg: NucleusConfig) -> np.ndarray:
    rng = np.random.default_rng(cfg.seed)
    R = nuclear_radius(cfg)
    pts = []
    while len(pts) < cfg.A:
        p = rng.uniform(-R, R, 3)
        if np.linalg.norm(p) <= R:
            pts.append(p)
    pts = np.asarray(pts, dtype=float)
    if cfg.beta2 != 0:
        scale = np.array([1.0 - 0.35 * cfg.beta2, 1.0 - 0.35 * cfg.beta2, 1.0 + 0.70 * cfg.beta2])
        pts = pts * scale
    return pts

def nucleon_types(cfg: NucleusConfig) -> np.ndarray:
    return np.array(["p"] * cfg.Z + ["n"] * cfg.N)

def pairwise_dist(x: np.ndarray) -> np.ndarray:
    diff = x[:, None, :] - x[None, :, :]
    return np.linalg.norm(diff, axis=-1) + np.eye(len(x)) * 1e9

def shell_penalty(Z: int, N: int) -> float:
    dz = float(np.min(np.abs(MAGIC - Z)))
    dn = float(np.min(np.abs(MAGIC - N)))
    return dz + dn

def pairing_energy(Z: int, N: int, delta: float) -> float:
    if Z % 2 == 0 and N % 2 == 0:
        return -delta
    if Z % 2 == 1 and N % 2 == 1:
        return +delta
    return 0.0

def energy_components(x: np.ndarray, cfg: NucleusConfig, braid_complexity: float = 0.0, spectral_gap: float = 0.0) -> dict:
    d = pairwise_dist(x)
    mask = ~np.eye(cfg.A, dtype=bool)
    # attractive gaussian + repulsive hard core proxy
    e_attr = -cfg.nuclear_strength * np.sum(np.exp(-(d[mask] / cfg.nuclear_range) ** 2)) / 2
    e_rep = cfg.nuclear_strength * np.sum(np.exp(-(d[mask] / cfg.hard_core) ** 6)) / 2
    types = nucleon_types(cfg)
    pp = np.logical_and(types[:, None] == "p", types[None, :] == "p") & mask
    e_coul = cfg.coulomb_strength * np.sum(1.0 / d[pp]) / 2
    e_shell = cfg.shell_lambda * shell_penalty(cfg.Z, cfg.N)
    e_pair = pairing_energy(cfg.Z, cfg.N, cfg.pairing_delta)
    e_braid = cfg.braid_lambda * braid_complexity
    # prefer nonzero gap, but keep bounded
    e_ncg = cfg.ncg_lambda / (spectral_gap + 1e-3)
    total = e_attr + e_rep + e_coul + e_shell + e_pair + e_braid + e_ncg
    return {
        "total": float(total), "nuclear_attr": float(e_attr), "hard_core": float(e_rep),
        "coulomb": float(e_coul), "shell": float(e_shell), "pairing": float(e_pair),
        "braid": float(e_braid), "ncg_gap_penalty": float(e_ncg)
    }

def relax_positions(x: np.ndarray, cfg: NucleusConfig, steps: int = 80, lr: float = 0.012) -> tuple[np.ndarray, list[float], list[np.ndarray]]:
    rng = np.random.default_rng(cfg.seed + 1000)
    x = x.copy()
    hist, traj = [], [x.copy()]
    for _ in range(steps):
        d = pairwise_dist(x)
        diff = x[:, None, :] - x[None, :, :]
        # smooth pseudo-force: attraction around nuclear_range, repulsion at short distance
        attr = -0.08 * diff * np.exp(-(d[..., None] / cfg.nuclear_range) ** 2)
        rep = 0.12 * diff / (d[..., None] ** 3 + 1e-6) * np.exp(-(d[..., None] / 0.9) ** 2)
        f = np.sum(attr + rep, axis=1)
        types = nucleon_types(cfg)
        pp = np.logical_and(types[:, None] == "p", types[None, :] == "p")
        coul = np.sum(np.where(pp[..., None], diff / (d[..., None] ** 3 + 1e-6), 0.0), axis=1) * 0.02
        x += lr * (f + coul) + rng.normal(0, 0.005, x.shape)
        # weak confinement
        R = nuclear_radius(cfg) * (1.3 + abs(cfg.beta2))
        norms = np.linalg.norm(x, axis=1)
        too_far = norms > R
        x[too_far] *= (R / norms[too_far])[:, None]
        hist.append(energy_components(x, cfg)["total"])
        traj.append(x.copy())
    return x, hist, traj
