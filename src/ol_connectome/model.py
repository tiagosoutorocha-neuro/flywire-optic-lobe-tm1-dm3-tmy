"""Minimal connectome-constrained rectified-linear model with oriented bar stimuli (RQ4).

    r_Dm3 = ReLU( Σ s_Tm1 · w )
    r_TmY = ReLU( Σ s_Tm1 · w + g · Σ s_Dm3 · w · r_Dm3 )

w = fraction of the target neuron's total synaptic input; s = sign of the presynaptic neuron's
neurotransmitter under a given scenario (see ``config.SCENARIOS``).
"""
from __future__ import annotations

import numpy as np

from . import config as C


def bar_stimuli(XY, centers, orientations=C.ORIENTATIONS, length=C.BAR_LENGTH, width=C.BAR_WIDTH):
    """Dark bars (they activate Tm1, an OFF cell) centred on each cell, at each orientation.

    Returns S with shape (n_Tm1, n_cells * n_orientations), cell-major."""
    rad = np.deg2rad(orientations)
    u = np.stack([np.cos(rad), np.sin(rad)])
    v = np.stack([-np.sin(rad), np.cos(rad)])
    d = XY[:, None, :] - np.asarray(centers)[None, :, :]
    along, perp = d @ u, d @ v
    S = np.exp(-0.5 * (perp / (width / 2)) ** 2) * (np.abs(along) <= length / 2)
    return S.reshape(len(XY), -1)


def tuning_stats(resp, orientations=C.ORIENTATIONS):
    """Orientation selectivity index (OSI) and preferred orientation of each row of ``resp``."""
    rad = np.deg2rad(orientations)
    z = (resp * np.exp(2j * rad)).sum(axis=-1)
    total = resp.sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        osi = np.where(total > 0, np.abs(z) / total, np.nan)
        pref = np.where(total > 0, (np.degrees(np.angle(z)) / 2) % 180, np.nan)
    return osi, pref


def simulate_population(A_td, A_ty, A_dy, XY, centers, sign_tm1, sign_dm3, gain=C.DM3_GAIN,
                        orientations=C.ORIENTATIONS):
    """Responses of a set of TmY cells (columns of A_ty / A_dy) to bars centred on each of them.

    A_td: Tm1 x Dm3, A_ty: Tm1 x TmY(subset), A_dy: Dm3 x TmY(subset); all CSC, already normalised.
    Returns (n_cells x n_orientations) responses and the fraction of drive through Dm3."""
    from scipy import sparse
    n_cells, n_ori = len(centers), len(orientations)
    S = bar_stimuli(XY, centers, orientations)
    owner = np.repeat(np.arange(n_cells), n_ori)
    Atd = sparse.csc_array(A_td.multiply(sign_tm1[:, None]))
    Aty = sparse.csc_array(A_ty.multiply(sign_tm1[:, None]))
    Ady = sparse.csc_array(A_dy.multiply(sign_dm3[:, None]))
    D = np.maximum(Atd.T @ S, 0)                                  # every Dm3's response
    direct = (Aty.toarray()[:, owner] * S).sum(axis=0)
    indirect = (Ady.toarray()[:, owner] * D).sum(axis=0)
    resp = np.maximum(direct + gain * indirect, 0).reshape(n_cells, n_ori)
    frac_dm3 = np.abs(indirect).sum() / (np.abs(direct).sum() + np.abs(indirect).sum() + 1e-12)
    return resp, frac_dm3


def simulate_single(con, columns, root_id, center, nt_of, tm1_ids, scenarios=C.SCENARIOS,
                    orientations=C.ORIENTATIONS):
    """Tuning of one neuron from its edge list (single-neuron profiles).

    Each Dm3 input responds through its own Tm1 inputs (normalised by its Tm1 input only)."""
    rad = np.deg2rad(orientations)
    u, v = np.stack([np.cos(rad), np.sin(rad)]), np.stack([-np.sin(rad), np.cos(rad)])

    def stim(ids):
        d = columns.loc[ids, ["x", "y"]].to_numpy(float) - center
        return np.exp(-0.5 * ((d @ v) / (C.BAR_WIDTH / 2)) ** 2) * (np.abs(d @ u) <= C.BAR_LENGTH / 2)

    inputs = con[con["post"] == root_id]
    total = inputs["syn"].sum()
    tm1_in = inputs[inputs["pre"].isin(tm1_ids) & inputs["pre"].isin(columns.index)]
    dm3_in = inputs[inputs["pre_type"].str.startswith(C.DM3)]
    curves = {}
    for name, signs in scenarios.items():
        r = np.zeros(len(orientations))
        if len(tm1_in):
            s = np.array([signs.get(nt_of(i), 0) for i in tm1_in["pre"]])
            r += ((tm1_in["syn"].to_numpy() / total * s)[:, None] * stim(tm1_in["pre"])).sum(0)
        for d_id, w_d in zip(dm3_in["pre"], dm3_in["syn"]):
            e = con[(con["post"] == d_id) & con["pre"].isin(tm1_ids) & con["pre"].isin(columns.index)]
            if e.empty:
                continue
            s_t = np.array([signs.get(nt_of(i), 0) for i in e["pre"]])
            r_d = np.maximum(((e["syn"].to_numpy() / e["syn"].sum() * s_t)[:, None] * stim(e["pre"])).sum(0), 0)
            r += w_d / total * signs.get(nt_of(d_id), 0) * r_d
        curves[name] = np.maximum(r, 0)
    return curves
