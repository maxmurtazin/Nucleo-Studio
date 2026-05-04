from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .nucleus import NucleusConfig, energy_components
from .ncg import dirac_operator, spectral_metrics

@dataclass
class SearchResult:
    best_positions: np.ndarray
    history: list[dict]
    best_score: float
    best_params: dict

def score_positions(x: np.ndarray, cfg: NucleusConfig, op_params: dict | None = None) -> tuple[float, dict]:
    op_params = op_params or {}
    D = dirac_operator(x, cfg, **op_params)
    sm = spectral_metrics(D)
    ec = energy_components(x, cfg, spectral_gap=sm["spectral_gap"])
    # target: low energy, stable nonzero gap, moderate r statistic near GUE ~0.6
    score = ec["total"] + 0.3 * abs(sm["r_stat"] - 0.6) + 0.1/(sm["spectral_gap"]+1e-3)
    metrics = {**ec, "spectral_gap": sm["spectral_gap"], "r_stat": sm["r_stat"], "score": float(score)}
    return float(score), metrics

def aco_position_search(x0: np.ndarray, cfg: NucleusConfig, ants: int=16, iters: int=40, step: float=0.18, seed: int=1) -> SearchResult:
    rng = np.random.default_rng(seed)
    best_x = x0.copy()
    best_score, best_metrics = score_positions(best_x, cfg)
    pheromone = np.ones(cfg.A)
    hist = []
    for it in range(iters):
        candidates = []
        for a in range(ants):
            x = best_x.copy()
            probs = pheromone / pheromone.sum()
            chosen = rng.choice(cfg.A, size=max(1, cfg.A//4), replace=False, p=probs)
            x[chosen] += rng.normal(0, step, size=(len(chosen), 3))
            sc, mt = score_positions(x, cfg)
            candidates.append((sc, x, mt, chosen))
        candidates.sort(key=lambda z: z[0])
        sc, x, mt, chosen = candidates[0]
        if sc < best_score:
            best_score, best_x, best_metrics = sc, x.copy(), mt
            pheromone[chosen] += 1.0
        pheromone *= 0.94
        pheromone += 0.02
        hist.append({"iter": it, "best_score": best_score, "iter_score": sc, **best_metrics})
    return SearchResult(best_x, hist, best_score, {"method": "ACO", "ants": ants, "iters": iters, "step": step})

def rl_random_policy_baseline(x0: np.ndarray, cfg: NucleusConfig, episodes: int=50, horizon: int=16, step: float=0.12, seed: int=2) -> SearchResult:
    rng = np.random.default_rng(seed)
    best_x = x0.copy(); best_score, best_metrics = score_positions(best_x, cfg)
    hist = []
    # tiny bandit-like baseline: learns one global step scale preference from rewards
    scales = np.array([0.04, 0.08, 0.12, 0.2, 0.35])
    values = np.zeros(len(scales)); counts = np.ones(len(scales))
    for ep in range(episodes):
        idx = int(np.argmax(values + rng.normal(0, 0.05, len(scales))))
        x = best_x.copy()
        start_score, _ = score_positions(x, cfg)
        for _ in range(horizon):
            j = rng.integers(0, cfg.A)
            trial = x.copy(); trial[j] += rng.normal(0, scales[idx], 3)
            sc, _ = score_positions(trial, cfg)
            cur, _ = score_positions(x, cfg)
            if sc < cur or rng.random() < 0.03:
                x = trial
        sc, mt = score_positions(x, cfg)
        reward = start_score - sc
        counts[idx] += 1; values[idx] += (reward - values[idx]) / counts[idx]
        if sc < best_score:
            best_score, best_x, best_metrics = sc, x.copy(), mt
        hist.append({"iter": ep, "best_score": best_score, "iter_score": sc, "policy_scale": float(scales[idx]), **best_metrics})
    return SearchResult(best_x, hist, best_score, {"method": "RL-bandit", "episodes": episodes, "horizon": horizon})

def operator_search(x: np.ndarray, cfg: NucleusConfig, trials: int=80, seed: int=3) -> dict:
    rng = np.random.default_rng(seed)
    best = None
    rows = []
    for t in range(trials):
        params = {
            "alpha": float(rng.uniform(0.4, 1.8)),
            "coulomb_weight": float(rng.uniform(0.05, 0.6)),
            "shell_weight": float(rng.uniform(0.0, 0.4)),
        }
        sc, mt = score_positions(x, cfg, params)
        row = {"trial": t, **params, **mt}
        rows.append(row)
        if best is None or sc < best["score"]:
            best = row
    return {"best": best, "history": rows}
