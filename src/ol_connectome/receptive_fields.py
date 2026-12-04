"""Structural receptive fields: projecting Tm1 inputs onto the retinotopic map (RQ3)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def axial_diff(a, b):
    """Difference between orientations (0–90°), treating 0° = 180°."""
    return np.abs((np.asarray(a) - np.asarray(b) + 90) % 180 - 90)


def axial_mean(theta):
    """Circular mean of axial data. Returns (mean angle in degrees, R in [0, 1])."""
    t = np.deg2rad(np.asarray(theta, float))
    t = t[np.isfinite(t)]
    if t.size == 0:
        return np.nan, np.nan
    z = np.exp(2j * t).mean()
    return (np.degrees(np.angle(z)) / 2) % 180, np.abs(z)


def nearest_axis(theta):
    if theta is None or not np.isfinite(theta):
        return None
    return min(C.HEX_AXES, key=lambda e: axial_diff(theta, C.HEX_AXES[e]))


def keep_top_k(M, k):
    """Keep, in each column (target neuron), only the k strongest inputs."""
    if k is None:
        return M
    M = M.tocsc(copy=True)
    M.sum_duplicates()
    col = np.repeat(np.arange(M.shape[1]), np.diff(M.indptr))
    order = np.lexsort((-M.data, col))
    rank = np.arange(len(order)) - M.indptr[col[order]]
    keep = np.zeros(len(M.data), bool)
    keep[order[rank < k]] = True
    M.data = np.where(keep, M.data, 0.0)
    M.eliminate_zeros()
    return M


def receptive_fields(M, XY, min_partners: int = C.MIN_TM1_PARTNERS) -> pd.DataFrame:
    """M: (n_Tm1 x n_targets) CSC, XY: (n_Tm1 x 2) coordinates.

    For every column: weighted centre, weighted covariance, principal axes and orientation.
    Fully vectorised with sparse products (no per-neuron loop)."""
    Mt = M.T.tocsr()
    x, y = XY[:, 0], XY[:, 1]
    one = np.ones(len(x))
    s, s2, n = Mt @ one, Mt.power(2) @ one, np.diff(M.indptr)
    with np.errstate(divide="ignore", invalid="ignore"):
        cx, cy = (Mt @ x) / s, (Mt @ y) / s
        vxx = np.clip((Mt @ (x * x)) / s - cx ** 2, 0, None)
        vyy = np.clip((Mt @ (y * y)) / s - cy ** 2, 0, None)
        vxy = (Mt @ (x * y)) / s - cx * cy
        half, rad = (vxx + vyy) / 2, np.sqrt(((vxx - vyy) / 2) ** 2 + vxy ** 2)
        l1, l2 = half + rad, np.clip(half - rad, 0, None)
        elong = (l1 - l2) / (l1 + l2)
        n_eff = s ** 2 / s2
    ori = (0.5 * np.degrees(np.arctan2(2 * vxy, vxx - vyy))) % 180
    sig1, sig2 = np.sqrt(l1), np.sqrt(l2)
    unstable = n < min_partners
    for a in (sig1, sig2, elong, ori):
        a[unstable] = np.nan
    return pd.DataFrame({"n_tm1": n, "tm1_synapses": s, "n_effective": n_eff, "cx": cx, "cy": cy,
                         "sigma_major": sig1, "sigma_minor": sig2, "elongation": elong, "orientation": ori})


def rf_table(W, nodes: pd.DataFrame, k=None) -> pd.DataFrame:
    """Receptive fields of every Dm3 and TmY neuron from the circuit matrix W."""
    from .graph import submatrix
    cls = nodes["cls"].to_numpy()
    idx_tm1 = np.flatnonzero((cls == C.INPUT_TYPE) & nodes["x"].notna().to_numpy())
    XY = nodes.loc[idx_tm1, ["x", "y"]].to_numpy(float)
    parts = []
    for idx in (np.flatnonzero(cls == C.DM3), np.flatnonzero(cls == C.TMY)):
        t = receptive_fields(keep_top_k(submatrix(W, idx_tm1, idx), k), XY)
        t.insert(0, "idx", idx)
        parts.append(t)
    t = pd.concat(parts, ignore_index=True)
    t["root_id"] = nodes["root_id"].to_numpy()[t["idx"]]
    t["type"] = nodes["type"].to_numpy()[t["idx"]]
    t["cls"] = cls[t["idx"]]
    t["axis"] = t["orientation"].map(nearest_axis)
    return t


def single_rf(con: pd.DataFrame, columns: pd.DataFrame, root_id: int, tm1_ids) -> dict | None:
    """Receptive field of one neuron from an edge list (used for single-neuron profiles)."""
    e = con[(con["post"] == root_id) & con["pre"].isin(tm1_ids) & con["pre"].isin(columns.index)]
    if e.empty:
        return None
    w = e["syn"].to_numpy(float)
    xy = columns.loc[e["pre"], ["x", "y"]].to_numpy(float)
    c = (w[:, None] * xy).sum(0) / w.sum()
    d = xy - c
    cov = (w[:, None, None] * np.einsum("ni,nj->nij", d, d)).sum(0) / w.sum()
    val, vec = np.linalg.eigh(cov)
    ori = np.degrees(np.arctan2(vec[1, 1], vec[0, 1])) % 180 if len(e) >= C.MIN_TM1_PARTNERS else np.nan
    return {"tm1": e["pre"].to_numpy(), "w": w, "xy": xy, "center": c,
            "sigma_major": np.sqrt(max(val[1], 0)), "sigma_minor": np.sqrt(max(val[0], 0)),
            "orientation": ori, "n_tm1": len(e), "n_effective": w.sum() ** 2 / (w ** 2).sum()}
