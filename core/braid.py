from __future__ import annotations
import numpy as np

def braid_word_from_trajectory(traj: list[np.ndarray], max_events: int = 80) -> list[str]:
    events = []
    if len(traj) < 2:
        return events
    prev_order = np.argsort(traj[0][:,0])
    for t in range(1, len(traj)):
        order = np.argsort(traj[t][:,0])
        inv_prev = {int(v): i for i, v in enumerate(prev_order)}
        seq = [inv_prev[int(v)] for v in order]
        # adjacent inversion proxy
        for i in range(len(seq)-1):
            if seq[i] > seq[i+1]:
                direction = 1 if traj[t][order[i],1] >= traj[t][order[i+1],1] else -1
                events.append(f"σ{i+1}" + ("" if direction > 0 else "⁻¹"))
                if len(events) >= max_events:
                    return events
        prev_order = order
    return events

def braid_invariants(events: list[str], n: int) -> dict:
    counts = {}
    inv = 0
    for e in events:
        base = e.replace("⁻¹", "")
        sign = -1 if "⁻¹" in e else 1
        counts[base] = counts.get(base, 0) + sign
        inv += sign
    return {"length": len(events), "signed_crossings": inv, "unique_generators": len(counts), "generator_balance": counts}
