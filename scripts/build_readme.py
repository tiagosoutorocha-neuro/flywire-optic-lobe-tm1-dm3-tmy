"""Builds README.md as a short research article, with figures and numbers taken from results/.

Run after notebooks 00–07 (``scripts/run_all.ps1`` calls it at the end):

    .venv\\Scripts\\python.exe scripts\\build_readme.py

It copies the key figures (downscaled) to docs/figures/ — which IS tracked by git, unlike results/ —
and writes every number in the text from results/tables/, so the README always matches the data.
"""
from __future__ import annotations

import importlib.metadata as md
import platform
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ol_connectome import config as C

REPO = C.REPO_ROOT
GITHUB_USER = "tiagosoutorocha-neuro"
REPO_NAME = "flywire-optic-lobe-tm1-dm3-tmy"
GITHUB_URL = f"https://github.com/{GITHUB_USER}/{REPO_NAME}"
DOCS_FIG = REPO / "docs" / "figures"
DOCS_FIG.mkdir(parents=True, exist_ok=True)
MAX_WIDTH = 1800                                   # px, keeps the repository light

FIG = C.FIG_DIR
FIGURES = {   # key -> (source file, caption)
    "panel": (C.PANEL_DIR / "panel_1_problem.png", None),
    "flow": (FIG / "rq1_circuit_flow.png", None),
    "block": (FIG / "rq1_block_matrix.png", None),
    "sens": (FIG / "rq1_threshold_sensitivity.png", None),
    "motifs": (FIG / "rq2_motif_zscores.png", None),
    "spatial": (FIG / "rq2_spatial_motif.png", None),
    "anat1": (FIG / "anat1_whole_brain.png", None),
    "anat3": (FIG / "anat3_TmY4_microcircuit.png", None),
    "anat4": (FIG / "anat4_graph_on_brain.png", None),
    "roses": (FIG / "rq3_orientation_roses.png", None),
    "examples": (FIG / "rq3_receptive_field_examples.png", None),
    "topk": (FIG / "rq3_topk_accuracy.png", None),
    "tuning": (FIG / "rq4_tuning_curves.png", None),
    "osi": (FIG / "rq4_osi_by_scenario.png", None),
    "gallery": (FIG / "single_neurons" / "receptive_field_gallery.png", None),
    "unified": (FIG / "single_neurons" / "unified_network_panel.png", None),
}
fig_counter = {"n": 0}


def figure(key: str, caption: str) -> str:
    """Copy one figure to docs/figures and return its Markdown block (or nothing if missing)."""
    src = FIGURES[key][0]
    if not src.exists():
        print(f"  (figure missing, skipped: {src.name})")
        return ""
    dst = DOCS_FIG / src.name
    with Image.open(src) as im:
        if im.width > MAX_WIDTH:
            im = im.resize((MAX_WIDTH, round(im.height * MAX_WIDTH / im.width)), Image.LANCZOS)
        im.save(dst, optimize=True)
    fig_counter["n"] += 1
    return f"\n![Figure {fig_counter['n']}](docs/figures/{dst.name})\n\n*Figure {fig_counter['n']}. {caption}*\n"


def table(name: str, **kw):
    p = C.TABLE_DIR / f"{name}.csv"
    return pd.read_csv(p, **kw) if p.exists() else None


def md_table(df: pd.DataFrame, floatfmt: int = 2) -> str:
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "—" if not np.isfinite(v) else f"{v:.{floatfmt}f}"
        return str(v)
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [fmt(v) for v in row]) + " |")
    return "\n".join(lines)


def pval(p):
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def pct(x, d=0):
    return f"{100 * x:.{d}f}%"


# -----------------------------------------------------------------------------
# Numbers from the results
# -----------------------------------------------------------------------------
nodes = pd.read_parquet(C.PROCESSED_DIR / f"circuit_nodes_{C.HEMISPHERE}.parquet")
con = pd.read_parquet(C.PROCESSED_DIR / f"circuit_connections_{C.HEMISPHERE}.parquet")
counts = nodes["cls"].value_counts()
n_tm1, n_dm3, n_tmy = (int(counts.get(k, 0)) for k in (C.INPUT_TYPE, C.DM3, C.TMY))
n_tmy_types = nodes.loc[nodes["cls"] == C.TMY, "type"].nunique()

sens = table("rq1_threshold_sensitivity", index_col=0)
motifs = table("rq2_motifs")
align = table("rq2_spatial_alignment", index_col=0)
mix = table("rq2_dm3_input_mix", index_col=0)
rq3 = table("rq3_summary", index_col=0)
topk = table("rq3_topk_accuracy")
rq4 = table("rq4_scenarios")

s5 = sens.loc[C.MIN_SYN] if sens is not None and C.MIN_SYN in sens.index else None
zb = motifs[motifs["null"] == "Type blocks + degree"].set_index("motif") if motifs is not None else None
above = zb[(zb["z"] > 2) & (zb["p_two_sided"] < 0.05)].sort_values("z", ascending=False) if zb is not None else None
below = zb[(zb["z"] < -2) & (zb["p_two_sided"] < 0.05)] if zb is not None else None
ffl_z = float(zb.loc[zb.index.str.startswith("FFL"), "z"].iloc[0]) if zb is not None else np.nan
er = motifs[motifs["null"] == "Random (ER)"].set_index("motif") if motifs is not None else None
n_er_sig = int((er["z"].abs() > 2).sum()) if er is not None else 0

if rq3 is not None:
    rq3["type_match"] = rq3["type_match"].astype(str).str.lower().eq("true")
    matched = rq3.index[rq3["type_match"]].tolist()
    unmatched = rq3.index[~rq3["type_match"]].tolist()
top5 = topk[topk["k"] == "top 5"].set_index("type") if topk is not None else None
R_sig = bool(rq3 is not None and (rq3["p_R"] < 0.05).all())
compact_sig = bool(rq3 is not None and (rq3["p_compact"] < 0.05).all())
few_enough = bool(top5 is not None and top5["accuracy"].median() >= 0.7)
mostly_matched = bool(rq3 is not None and len(matched) >= 0.5 * len(rq3))

sign_matters = False
if rq4 is not None:
    osi = rq4.pivot_table(index="type", columns="scenario", values="median_OSI")
    max_shift = float(rq4["delta_pref"].max())
    gain = (osi["Glu inhibitory"] - osi["Unsigned"]) if {"Glu inhibitory", "Unsigned"} <= set(osi.columns) else None
    sign_matters = bool(gain is not None and gain.abs().max() >= 0.05)

# -----------------------------------------------------------------------------
# Article
# -----------------------------------------------------------------------------
P = []          # paragraphs
add = P.append

add(f"""# Does wiring predict function? Structural receptive fields and the limits of a connectome in the *Drosophila* Tm1 → Dm3 → TmY circuit

**Tiago Rocha** · Universidade Estadual da Paraíba (UEPB) · NeuroComp / NUTES
ORCID [0009-0003-0287-1336](https://orcid.org/0009-0003-0287-1336) · Code: [{GITHUB_USER}/{REPO_NAME}]({GITHUB_URL})

![Python](https://img.shields.io/badge/python-3.11%2B-blue) ![License](https://img.shields.io/badge/license-MIT-green) ![Data](https://img.shields.io/badge/data-FlyWire%20FAFB%20v783-orange)

> A reproducible computational study. Every number and figure in this document is generated from the code in
> this repository ([Supplementary S1](#s1-how-to-reproduce-this-study) explains how to rebuild it from scratch).
""")

# Abstract
abs_parts = [f"Connectomes map every synapse of a brain, but how much of a neuron's function can be read from its wiring "
             f"alone remains open. We modelled a visual circuit of the *Drosophila* optic lobe from the FlyWire "
             f"whole-brain connectome (FAFB v783): {n_tm1:,} Tm1 input neurons, {n_dm3:,} Dm3 interneurons and "
             f"{n_tmy:,} TmY neurons of {n_tmy_types} types in the right optic lobe."]
if s5 is not None:
    stable = (sens["asymmetry"].max() - sens["asymmetry"].min()) < 0.1
    abs_parts.append(f"As a directed graph weighted by synapse counts, the circuit is "
                     + ("strongly one-way" if s5["asymmetry"] > 0.7 else "partly directional") +
                     f" (asymmetry index {s5['asymmetry']:.2f}; {pct(s5['reciprocity'], 1)} reciprocated connections), with "
                     f"{pct(s5['feedforward_fraction'])} of synapses flowing Tm1 → Dm3 → TmY"
                     + (", independently of the synapse threshold." if stable else "; these values vary with the synapse threshold."))
if above is not None:
    abs_parts.append(f"Against a null model preserving cell types and degrees, {len(above)} of {len(zb)} motifs were "
                     f"over-represented" + (f", including the feedforward loop Tm1 → Dm3 → TmY with a direct Tm1 → TmY shortcut (z = {ffl_z:.1f})." if ffl_z > 2 else "."))
if rq3 is not None:
    abs_parts.append(f"Projecting each neuron's Tm1 inputs onto the hexagonal retinotopic lattice predicted the orientation "
                     f"axis of {len(matched)} of {len(rq3)} key cell types as anticipated by theory (Seung, 2024), with high "
                     f"within-type consistency (median R = {rq3['R'].median():.2f}).")
if rq4 is not None and gain is not None:
    abs_parts.append(f"In a connectome-constrained model, treating glutamate as inhibitory changed the median orientation "
                     f"selectivity index by {gain.min():+.2f} to {gain.max():+.2f}, while the preferred axis moved by at "
                     f"most {max_shift:.0f}°.")
if mostly_matched and sign_matters:
    abs_parts.append("Wiring predicts *what* orientation a neuron prefers, but not *how selective* it is.")
add("## Abstract\n\n" + " ".join(abs_parts))

add("""## 1. Introduction

The FlyWire consortium reconstructed the complete brain of an adult female *Drosophila melanogaster* from electron
microscopy, with about 140,000 neurons and their synapses (Dorkenwald et al., 2024; Schlegel et al., 2024). The visual
system accounts for most of these neurons and was typed exhaustively (Matsliah et al., 2024). Such wiring diagrams invite
a direct question: **how much of what a neuron computes can be inferred from its connections alone?**

The optic lobe is a favourable test case because it is organised in retinotopic columns. Each **Tm1** neuron occupies one
column, so the set of Tm1 cells that contact a downstream neuron defines a region of visual space. Seung (2024) used this
logic to predict that **Dm3** interneurons and their **TmY** targets pool Tm1 inputs along lines of the hexagonal lattice
and should therefore prefer oriented stimuli: Dm3p, Dm3q and Dm3v along the p, q and v axes, and TmY4, TmY9q and TmY9q⊥
along the h, q and q⊥ axes.

This study rebuilds that circuit as a graph, tests its organisation against null models, re-derives the predicted
orientation preferences with explicit statistical tests, and asks what the connectome cannot tell us, namely the sign
(excitatory or inhibitory) of each synapse.

### Research questions

| | Question |
|---|---|
| **RQ1** | How can the circuit be mapped as a directed graph and an asymmetric connectivity matrix, with the number of physical synaptic contacts as edge weight? |
| **RQ2** | Which network motifs occur more often than in randomised (null) networks? |
| **RQ3** | Can a neuron's preferred orientation be estimated only from the spatial distribution of its strongest inputs? |
| **RQ4** | How does knowing synapse counts, but not synaptic sign, limit functional inference? |
""" + figure("panel", "The central hypothesis. Each dot is one Tm1 neuron, i.e. one column of the eye. A Dm3 neuron that "
             "pools Tm1 cells aligned along a lattice axis would respond best to a line with that orientation."))

thr_note = ("the unthresholded connection table" if any("no_threshold" in p.name for p in C.DATA_DIR.glob("connections*"))
            else "the thresholded connection table (≥ 5 synapses per neuropil)")
add(f"""## 2. Methods

**Data.** FlyWire FAFB v783 public release: cell types of visual neurons and column assignments (Matsliah et al., 2024),
predicted neurotransmitters (Eckstein et al., 2024), {thr_note} (Princeton synapse detection) and neuron skeletons
(Zenodo 10877326). Analyses use the right optic lobe, where visual types are annotated.

**Graph (RQ1).** The connectivity matrix is **W**[i, j] = number of synapses from neuron *i* (presynaptic, row) to
*j* (postsynaptic, column), summed over neuropils. The main graph keeps pairs with ≥ {C.MIN_SYN} synapses. We report
density, reciprocity, the asymmetry index ‖W − Wᵀ‖ / ‖W + Wᵀ‖ (0 = symmetric, 1 = fully one-way), the fraction of
synapses following the Tm1 → Dm3 → TmY direction, and the sensitivity of all metrics to thresholds of
{min(C.THRESHOLDS)}–{max(C.THRESHOLDS)} synapses.

**Motifs (RQ2).** Reciprocal pairs, feedforward loops, 3-cycles and circuit-specific motifs were counted with sparse
matrix algebra and compared with {C.N_NULL} networks from each of two null models: an Erdős–Rényi graph with the same
numbers of nodes and edges, and a degree-preserving rewiring within (presynaptic type, postsynaptic type) blocks
(Maslov & Sneppen, 2002), which asks whether a motif exceeds what cell types and degrees already explain (Milo et al.,
2002). A spatial motif tested whether the Dm3 cells converging on a TmY are arranged parallel or orthogonal to that TmY's
receptive-field axis (statistic: mean cos 2Δ, tested against uniform Δ).

**Structural receptive fields (RQ3).** Tm1 lattice coordinates (p, q) were converted to Cartesian space (OpticLobe.jl
convention; lattice axes h = 0°, q = 30°, p⊥ = 60°, v = 90°, q⊥ = 120°, p = 150°). For each Dm3 and TmY neuron, Tm1
inputs (≥ {C.MIN_SYN_RF} synapses) were weighted by synapse count; the weighted covariance gives the principal axis
(orientation), the field size (σ) and the elongation. Orientation was also estimated from only the *k* strongest inputs
(k = 3, 5, 10). Within-type consistency (axial resultant length R) was tested against {C.N_PERM} random 60° rotations of
each cell's field (preserving its shape and the lattice symmetry); compactness against shuffled Tm1 positions; per-cell
uncertainty with a Poisson bootstrap of synapse counts ({C.N_BOOT} resamples).

**Signed model (RQ4).** A rectified-linear model, r_Dm3 = ReLU(Σ s·w·r_Tm1) and r_TmY = ReLU(Σ s·w·r_Tm1 + Σ s·w·r_Dm3),
with w = fraction of the target's synaptic input and s = sign of the presynaptic neurotransmitter, was driven by dark
oriented bars ({C.BAR_LENGTH:.0f} columns long, {len(C.ORIENTATIONS)} orientations) centred on each TmY receptive field.
Three scenarios were compared: unsigned (all positive), glutamate inhibitory and glutamate excitatory (ACh excitatory and
GABA inhibitory in both). Selectivity is the orientation selectivity index (OSI, vector strength of doubled angles).

**Anatomy.** Neuron morphologies come from FlyWire skeletons; the brain outline is the FLYWIRE template mesh
(`flybrains`). The FlyWire volume is mirror-inverted, so the fly's right side appears on the left of images.
""")

# Results
R = ["## 3. Results"]
R.append("### 3.1 RQ1 — A layered, one-way circuit")
if s5 is not None:
    R.append(f"At ≥ {C.MIN_SYN} synapses the circuit graph has {len(nodes):,} nodes and {int(s5['edges']):,} directed edges "
             f"(density {s5['density']:.1e}). It is strongly asymmetric (index {s5['asymmetry']:.2f}); only "
             f"{pct(s5['reciprocity'], 1)} of connections are reciprocated, {pct(s5['feedforward_fraction'])} of synapses "
             f"follow the Tm1 → Dm3 → TmY direction and {pct(s5['back_to_Tm1_fraction'], 2)} return to Tm1 (Fig. "
             f"{fig_counter['n'] + 1}–{fig_counter['n'] + 2}). These properties are stable across thresholds: the asymmetry "
             f"index ranges from {sens['asymmetry'].min():.2f} to {sens['asymmetry'].max():.2f} between "
             f"{sens.index.min()} and {sens.index.max()} synapses (Fig. {fig_counter['n'] + 3}).")
R.append(figure("flow", "Synaptic flow between classes. Arrow width ∝ √synapses; recurrent connections within a class are "
                "noted beside each node."))
R.append(figure("block", "Fraction of each group's synaptic input (columns) coming from each presynaptic group (rows)."))
R.append(figure("sens", "Topology metrics as a function of the synapse threshold (dashed line: threshold of the main graph)."))

R.append("### 3.2 RQ2 — Motifs beyond chance")
if zb is not None:
    up = ", ".join(f"{m} (z = {r['z']:.1f})" for m, r in above.iterrows()) or "none"
    txt = (f"Against the Erdős–Rényi null, {n_er_sig} of {len(er)} motifs deviated from chance (|z| > 2), as expected for a "
           f"network organised by cell type. The informative comparison is with the null that preserves types and degrees: "
           f"over-represented motifs were {up}")
    txt += (f"; under-represented: " + ", ".join(f"{m} (z = {r['z']:.1f})" for m, r in below.iterrows()) + ".") if len(below) else "."
    R.append(txt + f" (Fig. {fig_counter['n'] + 1}).")
if align is not None and len(align):
    R.append("Spatially, the Dm3 cells converging on each TmY were " + "; ".join(
        f"**{r['reading']}** to the TmY axis for {t} (mean cos 2Δ = {r['mean_cos2d']:.2f}, n = {int(r['n'])}, p = {r['p']:.2g})"
        for t, r in align.iterrows()) + f" (Fig. {fig_counter['n'] + 2}).")
if mix is not None and len(mix):
    R.append("Each TmY type draws its Dm3 input mainly from one subtype: " + "; ".join(
        f"{t} ← {row.idxmax()} ({row.max():.0%})" for t, row in mix.iterrows()) + ".")
R.append(figure("motifs", "Motif z-scores against the two null models (red: above chance, blue: below, |z| > 2)."))
R.append(figure("spatial", "Arrangement of converging Dm3 cells relative to each TmY's receptive-field axis "
                "(+1 parallel, −1 orthogonal; bars: 95% CI)."))

R.append("### 3.3 The circuit in the brain")
R.append("Real morphologies place the circuit in the optic lobe, with Dm3 arbors confined to the medulla and TmY neurons "
         "projecting onward (Fig. %d). A single TmY4 receives converging input from several Dm3 cells and from Tm1 cells "
         "directly, the feedforward loop of RQ2 made visible (Fig. %d); the same organisation is seen when the whole graph "
         "is drawn on the brain (Fig. %d)." % (fig_counter["n"] + 1, fig_counter["n"] + 2, fig_counter["n"] + 3))
R.append(figure("anat1", "Sample Tm1, Dm3 and TmY neurons (real FlyWire skeletons) in the whole brain, frontal view."))
R.append(figure("anat3", "Microcircuit of one TmY4 (large node): morphologies of its strongest Dm3 and Tm1 inputs with "
                "synapses drawn as a graph (arrow width ∝ synapses)."))
R.append(figure("anat4", "The connection graph drawn on the anatomy: each node is a neuron's arbor centre; the strongest "
                "connections are shown, coloured by presynaptic type."))

R.append("### 3.4 RQ3 — Input geometry predicts orientation")
if rq3 is not None:
    t3 = rq3[["n_cells", "tm1_per_cell", "mean_orientation", "observed_axis", "predicted_axis", "cell_accuracy", "R", "p_R"]].copy()
    t3["n_cells"] = t3["n_cells"].astype(int).astype(str)
    t3["mean_orientation"] = t3["mean_orientation"].map(lambda v: f"{v:.1f}")
    t3["cell_accuracy"] = t3["cell_accuracy"].map(lambda v: f"{v:.0%}")
    t3["p_R"] = t3["p_R"].map(lambda v: pval(v).replace("= ", ""))
    t3.columns = ["cells", "Tm1/cell", "mean θ (°)", "observed axis", "predicted axis", "cells on axis", "R", "p(R)"]
    txt = (f"The orientation axis estimated from Tm1 inputs matched the theoretical prediction for **{len(matched)} of "
           f"{len(rq3)} key types** ({', '.join(matched) or 'none'})")
    txt += f"; it differed for {', '.join(unmatched)}." if unmatched else "."
    txt += f" Within-type consistency ranged from R = {rq3['R'].min():.2f} to {rq3['R'].max():.2f}"
    txt += (f"; every R exceeded the 60°-rotation null (p {pval(rq3['p_R'].max())})" if R_sig else
            f"; R exceeded the 60°-rotation null for {int((rq3['p_R'] < 0.05).sum())} of {len(rq3)} types")
    txt += (", and receptive fields were more compact than with shuffled Tm1 positions" if compact_sig else
            f", and fields were more compact than with shuffled Tm1 positions in {int((rq3['p_compact'] < 0.05).sum())} "
            f"of {len(rq3)} types")
    txt += f" (Table 1; Fig. {fig_counter['n'] + 1}–{fig_counter['n'] + 2})."
    if top5 is not None:
        txt += ((" A few strong inputs suffice:" if few_enough else " Using fewer inputs reduces accuracy:") +
                f" with only the 5 strongest Tm1 inputs, {top5['accuracy'].min():.0%}–{top5['accuracy'].max():.0%} of "
                f"cells per type fall on the predicted axis (Fig. {fig_counter['n'] + 3}).")
    R.append(txt)
    R.append("\n*Table 1. Structural receptive fields of the key cell types (orientation = axial mean).*\n\n" + md_table(t3))
R.append(figure("roses", "Distribution of estimated orientations per cell type (dashed: axis predicted by Seung, 2024)."))
R.append(figure("examples", "Examples of structural receptive fields: Tm1 inputs (size ∝ synapses) and the 2σ ellipse."))
R.append(figure("topk", "Fraction of cells on the predicted axis using only the k strongest Tm1 inputs."))

R.append("### 3.5 RQ4 — Without synaptic sign, selectivity is undetermined")
if rq4 is not None:
    t4 = osi[[c for c in C.SCENARIOS if c in osi.columns]].copy()
    t4.index.name = "median OSI"
    txt = (f"In the connectome-constrained model, the preferred orientation of the TmY types shifted by at most "
           f"{max_shift:.0f}° across sign scenarios" + (", whereas selectivity changed" if sign_matters else
           ", and selectivity changed little") + f" (Table 2; Fig. {fig_counter['n'] + 1}–{fig_counter['n'] + 2})")
    txt += (f": making the Dm3 pathway inhibitory changed the median OSI by {gain.min():+.2f} to {gain.max():+.2f} "
            f"relative to the unsigned network." if gain is not None else ".")
    R.append(txt)
    R.append("\n*Table 2. Median orientation selectivity index (OSI) of TmY types under each sign scenario.*\n\n" + md_table(t4))
R.append(figure("tuning", "Mean normalised tuning curves of TmY types under three sign scenarios (dashed vertical line: "
                "predicted axis)."))
R.append(figure("osi", "Median orientation selectivity per TmY type and scenario."))

R.append("### 3.6 Single neurons")
R.append("At the level of individual cells, the same pattern holds: each selected neuron's Tm1 inputs form an elongated "
         "field on the lattice (Fig. %d), and its local network combines Tm1 input with Dm3 → TmY convergence (Fig. %d)."
         % (fig_counter["n"] + 1, fig_counter["n"] + 2))
R.append(figure("gallery", "Structural receptive fields of the most connected neuron of each key type (colour = synapses "
                "per Tm1; dashed = predicted axis)."))
R.append(figure("unified", "Local network and integrated analysis of the selected neurons: connectivity network, direct "
                "connections, synaptic volume, mean tuning, OSI per scenario and summary table."))
add("\n\n".join(r for r in R if r))

disc = ["## 4. Discussion"]
d1 = "**What structure reveals.** The Tm1 → Dm3 → TmY circuit is a layered, essentially one-way network."
if above is not None and len(above):
    d1 += " Its wiring goes beyond what cell-type identity and connection counts alone would produce" + (
        ": the feedforward loop in which Tm1 reaches TmY both directly and through Dm3 is over-represented."
        if ffl_z > 2 else ".")
if rq3 is not None:
    d1 += (f" The geometry of Tm1 inputs predicts the orientation axis of downstream neurons in {len(matched)} of "
           f"{len(rq3)} types" + (", consistent with Seung's (2024) predictions" if mostly_matched else
                                   ", only partly consistent with Seung's (2024) predictions") +
           (", and a handful of the strongest inputs is enough." if few_enough else "."))
disc.append(d1)
if sign_matters:
    disc.append("**What structure does not reveal.** Synapse counts fix *where* a neuron looks, but the same graph produces "
                "more or less selective neurons depending on whether glutamatergic Dm3 synapses excite or inhibit. "
                "Orientation *preference* is therefore a structural property, while orientation *selectivity* requires "
                "physiological information absent from the connectome — consistent with the view that connectomes "
                "constrain, but do not fully determine, circuit function (Lappalainen et al., 2024).")
else:
    disc.append("**What structure does not reveal.** In this model the assumed synaptic sign changed selectivity only "
                "slightly, but the connectome still lacks synaptic strength, electrical synapses and dynamics, so functional "
                "predictions remain to be tested physiologically (Lappalainen et al., 2024).")
disc.append("""**Limitations.** Synapse count is only a proxy for synaptic strength; electrical synapses are invisible to
electron microscopy; neurotransmitter identity is predicted from images and its sign depends on the receptor; the model is
static (no temporal dynamics, adaptation or neuromodulation); and the data come from a single brain.

**Future work.** Compare the predicted orientation preferences with calcium-imaging recordings of Dm3 and TmY cells; add
temporal dynamics; and extend the analysis to other visual pathways.""")
add("\n\n".join(disc))

concl = "## 5. Conclusion\n\nFrom the connectome alone, the Tm1 → Dm3 → TmY circuit can be shown to be layered and directional"
concl += (", and enriched in a feedforward-loop motif" if ffl_z > 2 else "")
concl += (". The spatial layout of each neuron's inputs predicts its preferred orientation." if mostly_matched else
          ". The spatial layout of inputs predicts orientation preference only for some cell types.")
concl += (" What the wiring diagram cannot provide is the sign of its synapses, and with it the strength of orientation "
          "selectivity." if sign_matters else " Physiological data remain necessary to confirm these predictions.")
add(concl)

add("""## References

- Dorkenwald, S. et al. (2024). Neuronal wiring diagram of an adult brain. *Nature* 634, 124–138. https://doi.org/10.1038/s41586-024-07558-y
- Eckstein, N. et al. (2024). Neurotransmitter classification from electron microscopy images at synaptic sites in *Drosophila melanogaster*. *Cell* 187, 2574–2594. https://doi.org/10.1016/j.cell.2024.03.016
- Lappalainen, J. K. et al. (2024). Connectome-constrained networks predict neural activity across the fly visual system. *Nature* 634, 1132–1140. https://doi.org/10.1038/s41586-024-07939-3
- Maslov, S. & Sneppen, K. (2002). Specificity and stability in topology of protein networks. *Science* 296, 910–913. https://doi.org/10.1126/science.1065103
- Matsliah, A. et al. (2024). Neuronal parts list and wiring diagram for a visual system. *Nature* 634, 166–180. https://doi.org/10.1038/s41586-024-07981-1
- Milo, R. et al. (2002). Network motifs: simple building blocks of complex networks. *Science* 298, 824–827. https://doi.org/10.1126/science.298.5594.824
- Schlegel, P. et al. (2024). Whole-brain annotation and multi-connectome cell typing of *Drosophila*. *Nature* 634, 139–152. https://doi.org/10.1038/s41586-024-07686-5
- Seung, H. S. (2024). Predicting visual function by interpreting a neuronal wiring diagram. *Nature* 634, 113–123. https://doi.org/10.1038/s41586-024-07953-5
- OpticLobe.jl (H. S. Seung) — hexagonal-lattice conventions and data URLs: https://github.com/hsseung/OpticLobe.jl
- FlyWire Codex — https://codex.flywire.ai · Skeletons (Zenodo 10877326) — https://zenodo.org/records/10877326
""")

# -----------------------------------------------------------------------------
# Supplementary material
# -----------------------------------------------------------------------------
versions = []
for pkg in ("numpy", "pandas", "scipy", "matplotlib", "networkx", "pyarrow", "navis", "flybrains"):
    try:
        versions.append(f"| {pkg} | {md.version(pkg)} |")
    except md.PackageNotFoundError:
        versions.append(f"| {pkg} | not installed |")

add(f"""---

# Supplementary material

## S1. How to reproduce this study

Everything below runs on a standard laptop. Times are approximate and depend on the connection speed.

### Step 1 — Get the code

```bash
git clone {GITHUB_URL}.git
cd {REPO_NAME}
```

### Step 2 — Create the environment (Python 3.11+)

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\\setup_env.ps1
```

Linux / macOS:

```bash
bash scripts/setup_env.sh python3.11
```

This creates `.venv/`, installs `requirements.txt` and this project's package (`src/ol_connectome`), and registers the
Jupyter kernel **"Python (ol-connectome)"**. Select that kernel in VS Code or JupyterLab.

### Step 3 — Get the data

Run `notebooks/00_setup_and_data.ipynb`. It downloads the public FlyWire files (~270 MB) into `data/` and caches the
circuit in `data/processed/`. For the anatomy figures (notebooks 05 and 06), also download the **5.4 GB** skeleton file
with a browser and save it in `data/`:

```
{C.MIRRORS['sk_lod1_783_healed_ds2.parquet']}
```

Expected MD5: `{C.SKELETON_MD5}` (check with `Get-FileHash <file> -Algorithm MD5` on Windows or `md5sum <file>`).

### Step 4 — Run the analysis

Run the notebooks in order, or everything at once:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\\run_all.ps1
```

| Notebook | Produces | Approx. time |
|---|---|---|
| `00_setup_and_data` | data download, cached circuit | 2–10 min (download) |
| `01_graph_and_matrix` | RQ1 · Figs. on flow, block matrix, thresholds | < 1 min |
| `02_network_motifs` | RQ2 · motif z-scores ({C.N_NULL} × 2 null networks), spatial motif | 1–5 min |
| `03_structural_receptive_fields` | RQ3 · roses, examples, top-k, Table 1 | 1–3 min |
| `04_signed_model` | RQ4 · tuning curves, OSI, Table 2 | < 1 min |
| `05_neuroanatomy` | morphology and graph on the brain (needs skeletons) | 3–10 min |
| `06_single_neuron_profiles` | per-neuron profiles, local network, unified panel | 1–3 min |
| `07_presentation_panels` | 16:9 slide panels and `results/results_summary.md` | < 1 min |

### Step 5 — Rebuild this document

```powershell
.venv\\Scripts\\python.exe scripts\\build_readme.py
```

This copies the figures to `docs/figures/` and rewrites `README.md` with the numbers from `results/tables/`.
`run_all.ps1` already runs it as its last step.

### Where each result comes from

| Result | File |
|---|---|
| RQ1 metrics and thresholds | `results/tables/rq1_threshold_sensitivity.csv` |
| Motif z-scores | `results/tables/rq2_motifs.csv` |
| Spatial motif | `results/tables/rq2_spatial_alignment.csv` |
| Table 1 | `results/tables/rq3_summary.csv` |
| Receptive field of every cell | `results/tables/rq3_receptive_fields_per_cell.csv` |
| Table 2 | `results/tables/rq4_scenarios.csv` |
| All figures (PNG 300 dpi + SVG) | `results/figures/` |

### Changing the analysis

All parameters (synapse thresholds, number of null networks and permutations, sign scenarios, bar size, colours) are in
`src/ol_connectome/config.py`. Change a value there and rerun the notebooks; the fixed random seed (`SEED = {C.SEED}`) makes every random
step reproducible.

## S2. Repository structure

```
├── notebooks/            00–07, one stage per notebook
├── src/ol_connectome/    shared code: config, data, graph, receptive_fields, model, anatomy, plotting
├── scripts/              setup_env.ps1 / .sh, run_all.ps1, build_readme.py
├── docs/figures/         figures shown in this README (tracked by git)
├── data/                 raw and cached data (not tracked)
├── results/              all figures, tables and panels (not tracked)
├── requirements.txt
└── pyproject.toml
```

## S3. Software used for this version

Python {platform.python_version()} on {platform.system()}.

| Package | Version |
|---|---|
""" + "\n".join(versions) + """

## S4. Troubleshooting

| Problem | Fix |
|---|---|
| `ExecutionPolicy` error when activating `.venv` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| A download fails (HTTP 403/404) | download the file with a browser from the link printed by notebook 00 and put it in `data/` |
| Notebook 05 says the skeleton file is missing | see Step 3; the file must be in `data/` with its original name |
| Kernel "Python (ol-connectome)" not listed | rerun `scripts/setup_env.ps1`, then reload VS Code |

## License

Code: MIT (see `LICENSE`). FlyWire data are subject to their own terms; please cite the original data papers.
""")

readme = "\n\n".join(P)
(REPO / "README.md").write_text(readme, encoding="utf-8")
print(f"README.md written ({len(readme.split()):,} words, {fig_counter['n']} figures in docs/figures/)")
