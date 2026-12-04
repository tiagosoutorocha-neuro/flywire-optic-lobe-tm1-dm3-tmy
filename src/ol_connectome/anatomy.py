"""Real neuron morphology (FlyWire skeletons) and brain outline (flybrains FLYWIRE template).

Skeletons: ``sk_lod1_783_healed_ds2.parquet`` (Zenodo 10877326), coordinates in nm.
Only the rows of the requested neurons are read, so the 5.4 GB file is never loaded whole.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PolyCollection

from . import config as C
from .data import get_file

# View = (horizontal axis, vertical axis, flip vertical). FlyWire y grows ventrally.
VIEWS = {"frontal": ("x", "y", True), "dorsal": ("x", "z", False)}


def skeleton_file():
    return get_file("skeletons", required=False, allow_download=False)


def load_nodes(ids, columns=("node_id", "parent_id", "x", "y", "z"), path=None) -> pd.DataFrame:
    """Skeleton nodes (nm) of the requested neurons."""
    import pyarrow.parquet as pq
    path = path or skeleton_file()
    if path is None:
        raise FileNotFoundError("Skeleton file not found in data/ (see notebook 00).")
    names = pq.read_schema(path).names
    id_col = next((c for c in ("neuron", "root_id", "id") if c in names), None)
    ids = sorted(int(i) for i in ids)
    if id_col is not None:
        df = (pq.read_table(path, columns=[id_col, *columns], filters=[(id_col, "in", ids)])
                .to_pandas().rename(columns={id_col: "neuron"}))
    else:
        import navis
        nl = navis.read_parquet(path, subset=ids, progress=False)
        df = pd.concat([n.nodes.assign(neuron=int(n.id))[["neuron", *columns]] for n in nl])
    df["neuron"] = df["neuron"].astype("int64")
    for c in ("x", "y", "z"):
        if c in df:
            df[c] = df[c].astype("float32")
    return df


def arbor_centers(ids, batch=5000) -> pd.DataFrame:
    """Mean node position (nm) of each neuron: its position as a graph node on the brain."""
    ids = list(ids)
    parts = [load_nodes(ids[k:k + batch], columns=("x", "y", "z")).groupby("neuron")[["x", "y", "z"]].mean()
             for k in range(0, len(ids), batch)]
    return pd.concat(parts)


def project(obj, view):
    h, v, flip = VIEWS[view]
    X = np.asarray(obj[h], float) / 1000
    Y = np.asarray(obj[v], float) / 1000
    return X, (-Y if flip else Y)


def brain_mesh():
    import flybrains
    return flybrains.FLYWIRE.mesh


def draw_brain(ax, view, mesh=None, color="#f1f1f1"):
    """Brain silhouette: projection of every triangle of the FLYWIRE template mesh."""
    mesh = mesh or brain_mesh()
    V = {"x": mesh.vertices[:, 0], "y": mesh.vertices[:, 1], "z": mesh.vertices[:, 2]}
    X, Y = project(V, view)
    tri = np.stack([X[mesh.faces], Y[mesh.faces]], axis=-1)
    ax.add_collection(PolyCollection(tri, facecolor=color, edgecolor="none", zorder=0))
    ax.set_xlim(X.min() - 10, X.max() + 10)
    ax.set_ylim(Y.min() - 10, Y.max() + 10)


def segments(nodes, view):
    """Child -> parent segments of all skeletons, projected."""
    parent = nodes[["neuron", "node_id", "x", "y", "z"]].rename(
        columns={"node_id": "parent_id", "x": "px", "y": "py", "z": "pz"})
    s = nodes[nodes["parent_id"] >= 0].merge(parent, on=["neuron", "parent_id"], how="inner")
    X1, Y1 = project(s, view)
    X2, Y2 = project({"x": s["px"], "y": s["py"], "z": s["pz"]}, view)
    return np.stack([np.stack([X1, Y1], -1), np.stack([X2, Y2], -1)], axis=1), s["neuron"].to_numpy()


def draw_skeletons(ax, nodes, view, type_of, order=None, lw=0.6, alpha=0.9):
    seg, who = segments(nodes, view)
    types = type_of.reindex(who).to_numpy()
    for t in (order or [C.INPUT_TYPE, *C.KEY_TYPES]):
        m = types == t
        if m.any():
            ax.add_collection(LineCollection(seg[m], colors=C.TYPE_COLORS.get(t, C.GREY), linewidths=lw,
                                             alpha=alpha, zorder=2, capstyle="round"))
    return seg, who


def scale_bar(ax, um=50, pos=(0.05, 0.06)):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x, y = x0 + pos[0] * (x1 - x0), y0 + pos[1] * (y1 - y0)
    ax.plot([x, x + um], [y, y], color=C.TEXT, lw=2.5, solid_capstyle="butt")
    ax.text(x + um / 2, y + 0.015 * (y1 - y0), f"{um} µm", ha="center", va="bottom", fontsize=10)


def clean(ax):
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
