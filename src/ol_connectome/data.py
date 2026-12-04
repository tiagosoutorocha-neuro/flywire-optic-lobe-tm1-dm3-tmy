"""Download and load the FlyWire FAFB v783 files used in this project.

The heavy step (reading millions of connection rows) runs once; its result is cached in
``data/processed/`` as Parquet, so every later notebook starts in seconds.
"""
from __future__ import annotations

import gzip
import hashlib
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


# -----------------------------------------------------------------------------
# Download helpers
# -----------------------------------------------------------------------------
def _is_valid(path: Path) -> bool:
    if path.suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
            pq.ParquetFile(path)
            return True
        except Exception:
            return False
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return bool(f.readline().strip())
    except (OSError, EOFError, UnicodeDecodeError):
        return False


def download(url: str, dest: Path) -> None:
    """Stream to ``<dest>.part`` in 1 MB blocks and rename only when complete."""
    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(part, "wb") as f:
        total = int(resp.headers.get("Content-Length") or 0)
        done, t0 = 0, time.time()
        while block := resp.read(1 << 20):
            f.write(block)
            done += len(block)
            of = f"/{total / 1e6:.0f}" if total else ""
            print(f"\r   {dest.name}: {done / 1e6:.0f}{of} MB ({done / 1e6 / max(time.time() - t0, 1e-6):.1f} MB/s)",
                  end="", flush=True)
    print()
    if total and done != total:
        part.unlink(missing_ok=True)
        raise IOError(f"incomplete download of {dest.name} ({done} of {total} bytes)")
    part.replace(dest)


def get_file(key: str, required: bool = True, allow_download: bool = True) -> Path | None:
    """Return the local path of a logical file (see ``config.FILES``), downloading it if needed.

    For each accepted name, in order of preference: use the local copy if present, otherwise try
    to download it. The 5.4 GB skeleton file is never downloaded implicitly (see notebook 00).
    """
    errors = []
    for name in C.FILES[key]:
        path = C.DATA_DIR / name
        if path.exists() and _is_valid(path):
            return path
        if not allow_download:
            continue
        for url in (C.MIRRORS.get(name), f"{C.URL_BASE}/{name}"):
            if not url:
                continue
            try:
                print(f"Downloading {name} from {url.split('/')[2]} ...")
                download(url, path)
                if _is_valid(path):
                    return path
                errors.append(f"{url}: invalid file")
            except (urllib.error.URLError, OSError) as e:
                errors.append(f"{url}: {e}")
                print(f"   failed ({e})")
    if required:
        raise FileNotFoundError(f"Could not obtain {C.FILES[key]}:\n" + "\n".join(errors) +
                                f"\nDownload it manually and place it in {C.DATA_DIR}")
    return None


def md5sum(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


# -----------------------------------------------------------------------------
# Small parsers
# -----------------------------------------------------------------------------
def _header(path: Path) -> list[str]:
    return list(pd.read_csv(path, nrows=0).columns)


def _pick(columns, candidates, what, required=True):
    for c in candidates:
        if c in columns:
            return c
    if required:
        raise KeyError(f"{what}: none of {candidates} found. Columns: {columns}")
    return None


def normalize_side(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().str[0].map({"r": "right", "l": "left"})


def normalize_nt(s: pd.Series) -> pd.Series:
    t = s.astype(str).str.upper()
    return pd.Series(np.select([t.str.startswith("ACH"), t.str.startswith("GABA"), t.str.startswith("GLU")],
                               ["ACh", "GABA", "Glu"], default="other"), index=s.index)


def hex_to_xy(p, q):
    """Hexagonal lattice indices (p, q) -> Cartesian coordinates (unit = column spacing).
    e_q = (√3/2, 1/2) at 30°, e_p = (-√3/2, 1/2) at 150° (OpticLobe.jl convention)."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    return (q - p) * np.sqrt(3) / 2, (p + q) / 2


# -----------------------------------------------------------------------------
# Loaders
# -----------------------------------------------------------------------------
def load_types(hemisphere: str | None = C.HEMISPHERE) -> pd.DataFrame:
    """All visual neurons with their cell type (``__perp`` written as ``⊥``)."""
    path = get_file("types")
    cols = _header(path)
    c_id, c_type = _pick(cols, ["root_id", "pt_root_id", "id"], "types"), _pick(cols, ["type", "cell_type"], "types")
    c_side = _pick(cols, ["side", "hemisphere"], "types", required=False)
    dt = {c_id: "int64", c_type: "string"} | ({c_side: "string"} if c_side else {})
    df = (pd.read_csv(path, usecols=list(dt), dtype=dt)
            .rename(columns={c_id: "root_id", c_type: "type", c_side: "side"})
            .drop_duplicates("root_id"))
    df["type"] = df["type"].astype(str).str.replace("__perp", "⊥", regex=False)
    df["side"] = normalize_side(df["side"]) if "side" in df else "unknown"
    if hemisphere:
        df = df[df["side"] == hemisphere]
    return df.reset_index(drop=True)


def load_columns(hemisphere: str | None = C.HEMISPHERE) -> pd.DataFrame:
    """Column assignment with hexagonal (p, q) and Cartesian (x, y) coordinates."""
    path = get_file("columns")
    cols = _header(path)
    c_id = _pick(cols, ["root_id", "pt_root_id", "id"], "columns")
    c_hemi = _pick(cols, ["hemisphere", "side"], "columns", required=False)
    c_p, c_q = _pick(cols, ["p"], "columns"), _pick(cols, ["q"], "columns")
    dt = {c_id: "int64", c_p: "float64", c_q: "float64"} | ({c_hemi: "string"} if c_hemi else {})
    df = pd.read_csv(path, usecols=list(dt), dtype=dt).rename(
        columns={c_id: "root_id", c_hemi: "hemisphere", c_p: "p", c_q: "q"})
    if "hemisphere" in df:
        df["hemisphere"] = normalize_side(df["hemisphere"])
        if hemisphere:
            df = df[df["hemisphere"] == hemisphere]
    df["x"], df["y"] = hex_to_xy(df["p"], df["q"])
    return df.drop_duplicates("root_id").reset_index(drop=True)


def load_neurotransmitters() -> pd.Series | None:
    """Predicted neurotransmitter per neuron (Eckstein et al., 2024): ACh, GABA, Glu or other."""
    path = get_file("neurons", required=False)
    if path is None:
        return None
    cols = _header(path)
    c_id = _pick(cols, ["root_id", "pt_root_id", "id"], "neurons")
    c_nt = _pick(cols, ["nt_type", "top_nt", "neurotransmitter", "predicted_nt"], "neurons", required=False)
    if c_nt is None:
        return None
    df = pd.read_csv(path, usecols=[c_id, c_nt], dtype={c_id: "int64", c_nt: "string"}).drop_duplicates(c_id)
    return pd.Series(normalize_nt(df[c_nt]).to_numpy(), index=df[c_id].to_numpy(), name="nt")


def read_connections(keep, chunksize: int = 2_000_000) -> pd.DataFrame:
    """Stream the connection file and keep rows for which ``keep(pre, post)`` is True.

    The Codex table has one row per (pre, post, neuropil); neuropils are summed so every
    directed pair appears once with its total number of synapses."""
    path = get_file("connections")
    cols = _header(path)
    c_pre = _pick(cols, ["pre_root_id", "pre_pt_root_id", "pre"], "connections")
    c_post = _pick(cols, ["post_root_id", "post_pt_root_id", "post"], "connections")
    c_syn = _pick(cols, ["syn_count", "weight", "count", "n_syn"], "connections")
    blocks, n_rows, t0 = [], 0, time.time()
    with pd.read_csv(path, usecols=[c_pre, c_post, c_syn],
                     dtype={c_pre: "int64", c_post: "int64", c_syn: "int32"}, chunksize=chunksize) as reader:
        for b in reader:
            n_rows += len(b)
            m = keep(b[c_pre], b[c_post])
            if m.any():
                blocks.append(b.loc[m])
    if not blocks:
        raise ValueError("No connections matched the filter.")
    con = (pd.concat(blocks, ignore_index=True)
             .rename(columns={c_pre: "pre", c_post: "post", c_syn: "syn"})
             .groupby(["pre", "post"], sort=False, as_index=False)["syn"].sum())
    con = con[con["pre"] != con["post"]].reset_index(drop=True)
    con["syn"] = con["syn"].astype("int32")
    print(f"Connections: {n_rows:,} rows read from {path.name} -> {len(con):,} directed pairs "
          f"({time.time() - t0:.0f} s)")
    return con


def connections_threshold_note() -> str:
    path = get_file("connections")
    if "no_threshold" in path.name:
        return "unthresholded file (all synapse counts available)"
    return ("thresholded file (pairs with < 5 synapses per neuropil were removed at the source; "
            "thresholds below 5 are not fully meaningful)")


# -----------------------------------------------------------------------------
# The Tm1 / Dm3 / TmY circuit
# -----------------------------------------------------------------------------
def load_circuit(refresh: bool = False):
    """Nodes (Tm1, Dm3*, TmY*) and all connections among them, cached as Parquet.

    Returns
    -------
    nodes : DataFrame indexed 0..N-1 (row = position in the connectivity matrix) with
            root_id, type, cls (Tm1/Dm3/TmY), nt, x, y (Tm1 only), group (key type or 'other')
    con   : DataFrame pre, post, syn, i, j (i/j = matrix positions)
    """
    f_nodes = C.PROCESSED_DIR / f"circuit_nodes_{C.HEMISPHERE}.parquet"
    f_con = C.PROCESSED_DIR / f"circuit_connections_{C.HEMISPHERE}.parquet"
    if f_nodes.exists() and f_con.exists() and not refresh:
        return pd.read_parquet(f_nodes), pd.read_parquet(f_con)

    types = load_types()
    t = types["type"]
    pop = types[t.eq(C.INPUT_TYPE) | t.str.startswith(C.TARGET_PREFIXES)].copy()
    ids = pop["root_id"].to_numpy()
    con = read_connections(lambda pre, post: pre.isin(ids) & post.isin(ids))

    nodes = pop[["root_id", "type"]].copy()
    nodes["cls"] = np.select([nodes["type"].eq(C.INPUT_TYPE)] +
                             [nodes["type"].str.startswith(p) for p in C.TARGET_PREFIXES],
                             [C.INPUT_TYPE, *C.TARGET_PREFIXES], default=C.INPUT_TYPE)
    nt = load_neurotransmitters()
    nodes["nt"] = (nodes["root_id"].map(nt).fillna("other") if nt is not None
                   else nodes["cls"].map(C.DEFAULT_NT))
    cols = load_columns()[["root_id", "p", "q", "x", "y"]]
    nodes = nodes.merge(cols, on="root_id", how="left", validate="one_to_one")
    order = {C.INPUT_TYPE: 0, C.DM3: 1, C.TMY: 2}
    nodes = nodes.sort_values(["cls", "type", "root_id"], key=lambda s: s.map(order) if s.name == "cls" else s)
    nodes = nodes.reset_index(drop=True)
    nodes["group"] = np.where(nodes["type"].isin([C.INPUT_TYPE, *C.KEY_TYPES]), nodes["type"],
                              nodes["cls"] + " (other)")

    index = pd.Index(nodes["root_id"])
    con["i"] = index.get_indexer(con["pre"]).astype("int32")
    con["j"] = index.get_indexer(con["post"]).astype("int32")
    nodes.to_parquet(f_nodes, index=False)
    con.to_parquet(f_con, index=False)
    return nodes, con


def group_order(nodes: pd.DataFrame) -> list[str]:
    wanted = [C.INPUT_TYPE, *C.KEY_TYPES, f"{C.DM3} (other)", f"{C.TMY} (other)"]
    present = set(nodes["group"])
    return [g for g in wanted if g in present]
