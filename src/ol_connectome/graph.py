"""Graph construction, topology metrics, network motifs and null models (RQ1, RQ2)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import norm as sparse_norm

from . import config as C


def build_W(con: pd.DataFrame, n: int, min_syn: int = C.MIN_SYN) -> sparse.csr_array:
    """Sparse N x N matrix. W[i, j] = number of synapses from i (PRE) to j (POST), pairs >= min_syn."""
    c = con[con["syn"] >= min_syn]
    return sparse.csr_array((c["syn"].to_numpy(np.float64), (c["i"].to_numpy(), c["j"].to_numpy())), shape=(n, n))


def submatrix(M, rows, cols):
    return M[rows, :][:, cols].tocsc()


def topology_metrics(W, cls: np.ndarray) -> dict:
    """Density, reciprocity, asymmetry and direction of synaptic flow."""
    n = W.shape[0]
    B = (W > 0).astype(np.int8)
    E = B.nnz
    coo = W.tocoo()
    pre_c, post_c, syn = cls[coo.row], cls[coo.col], coo.data
    total = syn.sum()
    ff = ((pre_c == C.INPUT_TYPE) & (post_c != C.INPUT_TYPE)) | ((pre_c == C.DM3) & (post_c == C.TMY))
    back = (pre_c != C.INPUT_TYPE) & (post_c == C.INPUT_TYPE)
    return {
        "edges": E,
        "density": E / (n * (n - 1)),
        "reciprocity": B.multiply(B.T).nnz / E if E else np.nan,
        "asymmetry": sparse_norm(W - W.T) / sparse_norm(W + W.T),
        "synapses": int(total),
        "feedforward_fraction": syn[ff].sum() / total,
        "back_to_Tm1_fraction": syn[back].sum() / total,
    }


def input_fraction_by_group(W, groups: np.ndarray, order: list[str]) -> pd.DataFrame:
    """Fraction of each POST group's input (columns) that comes from each PRE group (rows)."""
    coo = W.tocoo()
    df = pd.DataFrame({"pre": groups[coo.row], "post": groups[coo.col], "syn": coo.data})
    block = (df.pivot_table(index="pre", columns="post", values="syn", aggfunc="sum", fill_value=0)
               .reindex(index=order, columns=order, fill_value=0))
    return block / block.sum(axis=0).replace(0, np.nan)


# -----------------------------------------------------------------------------
# Motifs (RQ2)
# -----------------------------------------------------------------------------
class MotifCounter:
    """Counts 3-node motifs and reciprocal pairs with sparse matrix algebra (no Python loops)."""

    def __init__(self, n: int, idx_tm1, idx_dm3, idx_tmy):
        self.n, self.tm1, self.dm3, self.tmy = n, idx_tm1, idx_dm3, idx_tmy

    def __call__(self, pre, post) -> dict:
        B = sparse.csr_array((np.ones(len(pre)), (pre, post)), shape=(self.n, self.n))
        B.sum_duplicates()
        B.data[:] = 1.0
        Bt, B2 = B.T.tocsr(), B @ B
        sub = lambda a, b: B[a, :][:, b]
        Btd, Bdy, Bty = sub(self.tm1, self.dm3), sub(self.dm3, self.tmy), sub(self.tm1, self.tmy)
        Bdd, Byd, Byy = sub(self.dm3, self.dm3), sub(self.tmy, self.dm3), sub(self.tmy, self.tmy)
        return {
            "Reciprocal pair (A⇄B)":           B.multiply(Bt).nnz / 2,
            "Feedforward loop (A→B→C, A→C)":   B2.multiply(B).sum(),
            "3-cycle (A→B→C→A)":               B2.multiply(Bt).sum() / 3,
            "FFL Tm1→Dm3→TmY + Tm1→TmY":       (Btd @ Bdy).multiply(Bty).sum(),
            "Dm3 ⇄ Dm3":                       Bdd.multiply(Bdd.T).nnz / 2,
            "Dm3 ⇄ TmY":                       Bdy.multiply(Byd.T).nnz,
            "TmY ⇄ TmY":                       Byy.multiply(Byy.T).nnz / 2,
        }


def null_erdos_renyi(n: int, n_edges: int, rng):
    """Same number of nodes and edges, pairs drawn at random (no self-loops or duplicates)."""
    a, b = rng.integers(0, n, int(n_edges * 1.2)), rng.integers(0, n, int(n_edges * 1.2))
    ok = a != b
    pairs = rng.permutation(np.unique(a[ok] * n + b[ok]))[:n_edges]
    return pairs // n, pairs % n


class BlockNull:
    """Degree-preserving rewiring within (pre type, post type) blocks (Maslov–Sneppen variant).

    Targets are shuffled inside each block, so every neuron keeps its in- and out-degree in that
    block. Self-loops and duplicate edges created by the shuffle are dropped (``lost`` reports the
    fraction; it should stay well below 5 %)."""

    def __init__(self, pre, post, type_codes):
        self.pre, self.post, self.n_edges = pre, post, len(pre)
        block = type_codes[pre] * (type_codes.max() + 1) + type_codes[post]
        self.order = np.argsort(block, kind="stable")
        self.block_sorted, self.post_sorted = block[self.order], post[self.order]
        self.lost = []

    def sample(self, rng, n: int):
        perm = np.lexsort((rng.random(self.n_edges), self.block_sorted))
        new_post = np.empty(self.n_edges, np.int64)
        new_post[self.order] = self.post_sorted[perm]
        ok = self.pre != new_post
        pairs = np.unique(self.pre[ok] * n + new_post[ok])
        self.lost.append(1 - len(pairs) / self.n_edges)
        return pairs // n, pairs % n


def zscores(observed: dict, nulls: dict[str, list[dict]]) -> pd.DataFrame:
    rows = []
    for null_name, samples in nulls.items():
        df = pd.DataFrame(samples)
        k = len(df)
        for motif, value in observed.items():
            mu, sd = df[motif].mean(), df[motif].std(ddof=1)
            above = (np.sum(df[motif] >= value) + 1) / (k + 1)
            below = (np.sum(df[motif] <= value) + 1) / (k + 1)
            rows.append({"null": null_name, "motif": motif, "observed": value, "null_mean": mu, "null_sd": sd,
                         "z": (value - mu) / sd if sd > 0 else np.nan, "p_two_sided": min(1.0, 2 * min(above, below))})
    return pd.DataFrame(rows)
