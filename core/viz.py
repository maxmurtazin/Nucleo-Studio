from __future__ import annotations
import numpy as np
import plotly.graph_objects as go
from .nucleus import NucleusConfig, pairwise_dist, nuclear_radius

def nucleus_figure(x: np.ndarray, cfg: NucleusConfig) -> go.Figure:
    x = np.asarray(x, dtype=float)

    if hasattr(cfg, "types"):
        types = np.asarray(cfg.types)
    elif isinstance(cfg, dict) and "types" in cfg:
        types = np.asarray(cfg["types"])
    else:
        Z = cfg.Z if hasattr(cfg, "Z") else cfg["Z"]
        N = cfg.N if hasattr(cfg, "N") else cfg["N"]
        types = np.asarray(["p"] * Z + ["n"] * N)

    if len(types) != len(x):
        Z = cfg.Z if hasattr(cfg, "Z") else cfg["Z"]
        N = cfg.N if hasattr(cfg, "N") else cfg["N"]
        types = np.asarray(["p"] * Z + ["n"] * N)

    assert x.shape[0] == len(types), "Mismatch between coordinates and types"

    Z = int(cfg.Z if hasattr(cfg, "Z") else cfg["Z"])
    N = int(cfg.N if hasattr(cfg, "N") else cfg["N"])
    if hasattr(cfg, "A"):
        A = int(cfg.A)
    elif isinstance(cfg, dict) and "A" in cfg:
        A = int(cfg["A"])
    else:
        A = Z + N

    fig = go.Figure()
    for typ, name, symbol in [("p", "protons", "circle"), ("n", "neutrons", "diamond")]:
        mask = types == typ
        pts = x[mask]
        if len(pts) == 0:
            continue
        fig.add_trace(go.Scatter3d(x=pts[:,0], y=pts[:,1], z=pts[:,2], mode="markers", name=name,
            marker=dict(size=8 if typ=="p" else 7, symbol=symbol, opacity=0.92)))
    d = pairwise_dist(x)
    edges_x=[]; edges_y=[]; edges_z=[]
    nuclear_range = cfg.nuclear_range if hasattr(cfg, "nuclear_range") else cfg["nuclear_range"]
    for i in range(A):
        for j in range(i+1, A):
            if d[i,j] < nuclear_range*1.15:
                edges_x += [x[i,0], x[j,0], None]; edges_y += [x[i,1], x[j,1], None]; edges_z += [x[i,2], x[j,2], None]
    fig.add_trace(go.Scatter3d(x=edges_x, y=edges_y, z=edges_z, mode="lines", name="short-range links", line=dict(width=2), opacity=0.3))
    fig.update_layout(height=560, margin=dict(l=0,r=0,t=30,b=0), scene=dict(aspectmode="data"), title=f"DTES Nucleus Z={Z}, N={N}, R≈{nuclear_radius(cfg):.2f} fm")
    return fig

def spectrum_figure(vals, spacing=None, gue=None):
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=vals, x=list(range(len(vals))), mode="markers+lines", name="eig(D)"))
    fig.update_layout(height=300, title="NCG Dirac-like spectrum", xaxis_title="index", yaxis_title="eigenvalue")
    return fig

def spacing_figure(comp: dict):
    fig = go.Figure()
    fig.add_trace(go.Bar(x=comp["bins"], y=comp["spacing_hist"], name="nucleus spacing", opacity=0.7))
    fig.add_trace(go.Scatter(x=comp["bins"], y=comp["gue_hist"], name="GUE proxy", mode="lines"))
    fig.update_layout(height=320, title=f"Level spacing vs GUE proxy | L2={comp['gue_l2']:.3f}", xaxis_title="unfolded spacing", yaxis_title="density")
    return fig

def landscape_figure(X, Y, E, xy):
    fig = go.Figure()
    fig.add_trace(go.Contour(x=X[0], y=Y[:,0], z=E, contours_coloring="heatmap", name="DTES energy"))
    fig.add_trace(go.Scatter(x=xy[:,0], y=xy[:,1], mode="markers", name="nucleon projection", marker=dict(size=8)))
    fig.update_layout(height=430, title="DTES energy landscape projection", xaxis_title="PCA-1", yaxis_title="PCA-2")
    return fig

def history_figure(rows):
    fig = go.Figure()
    if not rows: return fig
    xs = [r["iter"] for r in rows]
    fig.add_trace(go.Scatter(x=xs, y=[r.get("best_score") for r in rows], mode="lines", name="best_score"))
    fig.add_trace(go.Scatter(x=xs, y=[r.get("iter_score") for r in rows], mode="lines", name="iter_score"))
    fig.update_layout(height=300, title="ACO/RL search history", xaxis_title="iteration", yaxis_title="score")
    return fig

def heatmap_figure(D):
    fig = go.Figure(data=go.Heatmap(z=D))
    fig.update_layout(height=380, title="Interaction / Dirac-like operator heatmap")
    return fig
