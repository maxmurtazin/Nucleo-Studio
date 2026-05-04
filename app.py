from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import streamlit as st

from core.nucleus import NucleusConfig, ISOTOPES, sample_positions, relax_positions, energy_components
from core.ncg import dirac_operator, spectral_metrics, gue_comparison
from core.braid import braid_word_from_trajectory, braid_invariants
from core.dtes import landscape_grid
from core.search import aco_position_search, rl_random_policy_baseline, operator_search
from core.viz import nucleus_figure, spectrum_figure, spacing_figure, landscape_figure, history_figure, heatmap_figure

st.set_page_config(page_title="DTES-Nucleus Studio V3", layout="wide")
st.title("DTES-Nucleus Studio V3")
st.caption("Topological spectral nuclear simulator: GUE statistics + DTES landscape + ACO/RL + operator search")

with st.sidebar:
    st.header("Nucleus")
    preset = st.selectbox("Isotope preset", list(ISOTOPES.keys()), index=list(ISOTOPES.keys()).index("Carbon-12"))
    Z0, N0 = ISOTOPES[preset]
    Z = st.slider("Z / protons", 1, 92, int(Z0))
    N = st.slider("N / neutrons", 0, 160, int(N0))
    seed = st.number_input("seed", 0, 999999, 7)
    beta2 = st.slider("quadrupole deformation β2", -0.6, 0.8, 0.0, 0.05)
    st.header("Loss weights")
    braid_l = st.slider("λ_braid", 0.0, 0.2, 0.015, 0.005)
    ncg_l = st.slider("λ_ncg", 0.0, 0.3, 0.05, 0.005)
    shell_l = st.slider("λ_shell", 0.0, 0.5, 0.08, 0.01)
    st.header("Simulation")
    relax_steps = st.slider("relax steps", 0, 250, 80, 5)
    search_mode = st.selectbox("Search mode", ["none", "ACO", "RL-bandit"])
    aco_iters = st.slider("search iterations", 5, 120, 40, 5)
    ants = st.slider("ACO ants", 4, 64, 16, 4)
    op_trials = st.slider("operator search trials", 10, 200, 80, 10)
    run_button = st.button("Run V3 pipeline", type="primary")

cfg = NucleusConfig(Z=Z, N=N, seed=int(seed), beta2=beta2, braid_lambda=braid_l, ncg_lambda=ncg_l, shell_lambda=shell_l)

if run_button or "v3_result" not in st.session_state:
    x0 = sample_positions(cfg)
    x_relaxed, e_hist, traj = relax_positions(x0, cfg, steps=relax_steps)
    search_rows = []
    x_best = x_relaxed
    search_meta = {"method": "none"}
    if search_mode == "ACO":
        res = aco_position_search(x_relaxed, cfg, ants=ants, iters=aco_iters, seed=int(seed)+11)
        x_best, search_rows, search_meta = res.best_positions, res.history, res.best_params
    elif search_mode == "RL-bandit":
        res = rl_random_policy_baseline(x_relaxed, cfg, episodes=aco_iters, horizon=16, seed=int(seed)+22)
        x_best, search_rows, search_meta = res.best_positions, res.history, res.best_params
    events = braid_word_from_trajectory(traj, max_events=120)
    inv = braid_invariants(events, cfg.A)
    D = dirac_operator(x_best, cfg)
    sm = spectral_metrics(D)
    comp = gue_comparison(sm["eigenvalues"], n_samples=70, seed=int(seed)+33) if cfg.A >= 4 else None
    ec = energy_components(x_best, cfg, braid_complexity=inv["length"], spectral_gap=sm["spectral_gap"])
    X, Y, E, xy = landscape_grid(x_best, cfg)
    op = operator_search(x_best, cfg, trials=op_trials, seed=int(seed)+44)
    st.session_state.v3_result = dict(cfg=cfg.to_dict(), x=x_best, e_hist=e_hist, traj_len=len(traj), events=events, inv=inv, D=D, sm=sm, comp=comp, ec=ec, X=X, Y=Y, E=E, xy=xy, search_rows=search_rows, search_meta=search_meta, op=op)

r = st.session_state.v3_result

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Energy", f"{r['ec']['total']:.3f}")
m2.metric("Spectral gap", f"{r['sm']['spectral_gap']:.4f}")
m3.metric("r-stat", f"{r['sm']['r_stat']:.3f}")
m4.metric("GUE L2", f"{r['comp']['gue_l2']:.3f}" if r['comp'] else "n/a")
m5.metric("Braid length", r['inv']['length'])

tab1, tab2, tab3, tab4, tab5 = st.tabs(["3D nucleus", "GUE spectral stats", "DTES landscape", "ACO/RL search", "Operator search / export"])

with tab1:
    c1, c2 = st.columns([1.25, 1])
    with c1:
        st.plotly_chart(nucleus_figure(r['x'], cfg), width="stretch")
    with c2:
        st.plotly_chart(heatmap_figure(r['D']), width="stretch")
        st.subheader("Braid word")
        word = " ".join(r['events'][:80]) or "no crossings detected"
        st.code(word)
        st.json(r['inv'])

with tab2:
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(spectrum_figure(r['sm']['eigenvalues']), width="stretch")
    with c2:
        if r['comp']:
            st.plotly_chart(spacing_figure(r['comp']), width="stretch")
        else:
            st.info("Need at least 4 nucleons for spacing comparison.")
    st.write("Interpretation: low GUE L2 means the Dirac-like operator spacing histogram is closer to a random-matrix proxy. This is exploratory, not nuclear evidence.")

with tab3:
    st.plotly_chart(landscape_figure(r['X'], r['Y'], r['E'], r['xy']), width="stretch")
    st.write("DTES landscape is a PCA projection of nucleon coordinates with synthetic wells/repulsion; it is designed for visual and algorithmic search, not a validated ab initio potential.")

with tab4:
    if r['search_rows']:
        st.plotly_chart(history_figure(r['search_rows']), width="stretch")
        st.dataframe(pd.DataFrame(r['search_rows']).tail(20), width="stretch")
    else:
        st.info("Select ACO or RL-bandit in the sidebar and run the pipeline.")
    st.json(r['search_meta'])

with tab5:
    st.subheader("Operator search")
    st.write("Random search over Dirac-like operator hyperparameters: alpha, Coulomb weight, shell diagonal weight.")
    st.json(r['op']['best'])
    st.dataframe(pd.DataFrame(r['op']['history']).sort_values('score').head(15), width="stretch")
    out = {
        "config": r['cfg'], "energy_components": r['ec'], "spectral_metrics": {k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in r['sm'].items()},
        "braid_events": r['events'], "braid_invariants": r['inv'], "operator_search_best": r['op']['best'], "search_meta": r['search_meta']
    }
    st.download_button("Download report JSON", data=json.dumps(out, indent=2), file_name="dtes_nucleus_v3_report.json")
    if r['search_rows']:
        csv = pd.DataFrame(r['search_rows']).to_csv(index=False)
        st.download_button("Download search history CSV", data=csv, file_name="dtes_nucleus_v3_search_history.csv")
