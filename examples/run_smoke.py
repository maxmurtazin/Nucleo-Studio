import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.nucleus import NucleusConfig, sample_positions, relax_positions
from core.ncg import dirac_operator, spectral_metrics, gue_comparison
from core.search import aco_position_search, operator_search

cfg = NucleusConfig(Z=6, N=6, seed=1)
x0 = sample_positions(cfg)
x, hist, traj = relax_positions(x0, cfg, steps=20)
res = aco_position_search(x, cfg, ants=4, iters=5)
D = dirac_operator(res.best_positions, cfg)
sm = spectral_metrics(D)
print('best_score', res.best_score)
print('spectral_gap', sm['spectral_gap'])
print('gue_l2', gue_comparison(sm['eigenvalues'], n_samples=5)['gue_l2'])
print('operator_best', operator_search(res.best_positions, cfg, trials=5)['best'])
